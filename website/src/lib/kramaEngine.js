export const MODEL_URL =
  'https://huggingface.co/Nukthean/krama-asr-khmer-onnx/resolve/main/encoder.int8.onnx';
export const CACHE_NAME = 'krama-encoder-int8-v3';

export function resolveAssetUrl(relativePath, baseUrl = './') {
  const cleanRel = relativePath.replace(/^\/+/, '');
  const cleanBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  return `${cleanBase}${cleanRel}`;
}

export async function isModelCached(cachesApi = globalThis.caches) {
  if (!cachesApi) return false;
  try {
    const cache = await cachesApi.open(CACHE_NAME);
    return (await cache.match(MODEL_URL)) !== undefined;
  } catch {
    return false;
  }
}

export function createKramaEngine(deps = {}) {
  const fetchImpl = deps.fetchImpl ?? ((...args) => globalThis.fetch(...args));
  const cachesApi = 'cachesApi' in deps ? deps.cachesApi : globalThis.caches;
  const WorkerCtor = deps.WorkerCtor ?? globalThis.Worker;
  const baseUrl =
    deps.baseUrl ??
    (typeof import.meta !== 'undefined' && import.meta.env?.BASE_URL) ??
    './';

  let worker = null;
  let ready = false;
  let cached = false;
  let loadPromise = null;
  let activeTask = null;

  async function fetchModelBuffer(onProgress) {
    if (cachesApi) {
      try {
        if (typeof cachesApi.keys === 'function') {
          const keys = await cachesApi.keys();
          await Promise.all(
            keys
              .filter((k) => k.startsWith('krama-encoder-int8-') && k !== CACHE_NAME)
              .map((k) => cachesApi.delete(k)),
          );
        }
        const cache = await cachesApi.open(CACHE_NAME);
        const hit = await cache.match(MODEL_URL);
        if (hit) {
          cached = true;
          onProgress?.({ phase: 'initializing', percent: 100, receivedBytes: 0, totalBytes: 0, cached: true });
          return await hit.arrayBuffer();
        }
      } catch {
        // fall through to network
      }
    }

    const resp = await fetchImpl(MODEL_URL);
    if (!resp.ok) {
      throw new Error(`Download failed: HTTP ${resp.status}`);
    }

    const totalBytes = Number(resp.headers.get('Content-Length')) || 0;
    const reader = resp.body.getReader();
    const chunks = [];
    let receivedBytes = 0;
    let lastEmit = 0;

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      receivedBytes += value.length;
      const now = Date.now();
      if (now - lastEmit >= 100 || receivedBytes === totalBytes) {
        lastEmit = now;
        const percent = totalBytes ? Math.min(100, (receivedBytes / totalBytes) * 100) : 0;
        onProgress?.({ phase: 'downloading', percent, receivedBytes, totalBytes, cached: false });
      }
    }

    const out = new Uint8Array(receivedBytes);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.length;
    }

    if (cachesApi) {
      try {
        const cache = await cachesApi.open(CACHE_NAME);
        const ResponseCtor = globalThis.Response;
        const cacheValue = ResponseCtor
          ? new ResponseCtor(out, { headers: { 'Content-Type': 'application/octet-stream' } })
          : { arrayBuffer: async () => out.buffer.slice(0) };
        await cache.put(MODEL_URL, cacheValue);
        cached = true;
      } catch {
        cached = false;
      }
    }

    onProgress?.({ phase: 'initializing', percent: 100, receivedBytes, totalBytes, cached });
    return out.buffer;
  }

  function loadModel(onProgress) {
    if (ready) return Promise.resolve({ cached });
    if (loadPromise) return loadPromise;

    loadPromise = (async () => {
      try {
        const buf = await fetchModelBuffer(onProgress);
        if (!WorkerCtor) {
          throw new Error('Web Workers are not supported in this environment.');
        }

        const workerUrl = resolveAssetUrl('ort-worker.js', baseUrl);
        worker = new WorkerCtor(workerUrl);

        await new Promise((resolve, reject) => {
          let settled = false;
          worker.onmessage = (ev) => {
            const msg = ev.data;
            if (msg.type === 'ready' && !settled) {
              settled = true;
              ready = true;
              resolve({ cached });
            } else if (msg.type === 'result' && activeTask) {
              const task = activeTask;
              activeTask = null;
              task.resolve(msg);
            } else if (msg.type === 'error') {
              const err = new Error(msg.message || 'Worker error');
              if (!settled) {
                settled = true;
                reject(err);
              } else if (activeTask) {
                const task = activeTask;
                activeTask = null;
                task.reject(err);
              }
            }
          };

          worker.onerror = (ev) => {
            const err = new Error(ev?.message || 'Worker crashed');
            if (!settled) {
              settled = true;
              reject(err);
            } else if (activeTask) {
              const task = activeTask;
              activeTask = null;
              task.reject(err);
            }
          };

          worker.postMessage({ type: 'init', modelBuffer: buf }, [buf]);
        });

        return { cached };
      } catch (err) {
        if (worker) {
          try {
            worker.terminate();
          } catch {
            // ignore
          }
          worker = null;
        }
        ready = false;
        loadPromise = null;
        throw err;
      }
    })();

    return loadPromise;
  }

  function transcribe(wav16k) {
    if (!ready || !worker) {
      return Promise.reject(new Error('Model not loaded yet.'));
    }
    if (activeTask) {
      return Promise.reject(new Error('Another transcription is already in progress.'));
    }
    return new Promise((resolve, reject) => {
      activeTask = { resolve, reject };
      const copy = new Float32Array(wav16k);
      worker.postMessage({ type: 'transcribe', wav: copy }, [copy.buffer]);
    });
  }

  function dispose() {
    if (activeTask) {
      activeTask.reject(new Error('Engine disposed'));
      activeTask = null;
    }
    if (worker) {
      try {
        worker.terminate();
      } catch {
        // ignore
      }
      worker = null;
    }
    ready = false;
    loadPromise = null;
  }

  return {
    loadModel,
    transcribe,
    isReady: () => ready,
    isCached: () => cached,
    dispose,
  };
}
