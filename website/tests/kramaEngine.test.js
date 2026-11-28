import { describe, expect, it, vi } from 'vitest';
import {
  CACHE_NAME,
  MODEL_URL,
  createKramaEngine,
  resolveAssetUrl,
} from '../src/lib/kramaEngine.js';

function makeMockWorkerClass(behavior = 'success') {
  return class MockWorker {
    constructor(url) {
      this.url = url;
      this.onmessage = null;
      this.onerror = null;
    }
    postMessage(msg) {
      queueMicrotask(() => {
        if (msg.type === 'init') {
          this.onmessage?.({ data: { type: 'ready' } });
        } else if (msg.type === 'transcribe') {
          if (behavior === 'error') {
            this.onmessage?.({ data: { type: 'error', message: 'boom' } });
          } else if (behavior === 'crash') {
            this.onerror?.({ message: 'wasm crashed' });
          } else {
            this.onmessage?.({
              data: {
                type: 'result',
                text: 'សួស្តី',
                took_s: 0.25,
                audio_s: 1.5,
                rtf: 0.17,
              },
            });
          }
        }
      });
    }
    terminate() {}
  };
}

describe('kramaEngine', () => {
  it('resolves asset URLs cleanly for subpaths and relative bases', () => {
    expect(resolveAssetUrl('ort-worker.js', '/krama-asr-khmer/')).toBe(
      '/krama-asr-khmer/ort-worker.js',
    );
    expect(resolveAssetUrl('/samples/a.wav', './')).toBe('./samples/a.wav');
  });

  it('loads cached model from Cache API without fetching network', async () => {
    const cachedBytes = new Uint8Array([1, 2, 3, 4]).buffer;
    const fetchSpy = vi.fn();
    const cachesApi = {
      open: vi.fn().mockResolvedValue({
        match: vi.fn().mockResolvedValue({
          arrayBuffer: () => Promise.resolve(cachedBytes),
        }),
      }),
    };

    const engine = createKramaEngine({
      fetchImpl: fetchSpy,
      cachesApi,
      WorkerCtor: makeMockWorkerClass('success'),
      baseUrl: '/krama-asr-khmer/',
    });

    const info = await engine.loadModel();
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(info.cached).toBe(true);
    expect(engine.isReady()).toBe(true);
    expect(engine.isCached()).toBe(true);
  });

  it('falls back to in-memory buffer transfer when Cache API throws QuotaExceededError', async () => {
    const payload = new Uint8Array([9, 8, 7, 6]);
    const fetchSpy = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => String(payload.length) },
      body: {
        getReader: () => {
          let readOnce = false;
          return {
            read: async () => {
              if (readOnce) return { done: true, value: undefined };
              readOnce = true;
              return { done: false, value: payload };
            },
          };
        },
      },
    });

    const cachesApi = {
      open: vi.fn().mockResolvedValue({
        match: vi.fn().mockResolvedValue(undefined),
        put: vi.fn().mockRejectedValue(new Error('QuotaExceededError')),
      }),
    };

    const progress = [];
    const engine = createKramaEngine({
      fetchImpl: fetchSpy,
      cachesApi,
      WorkerCtor: makeMockWorkerClass('success'),
      baseUrl: './',
    });

    const info = await engine.loadModel((p) => progress.push(p));
    expect(fetchSpy).toHaveBeenCalledWith(MODEL_URL);
    expect(cachesApi.open).toHaveBeenCalledWith(CACHE_NAME);
    expect(info.cached).toBe(false);
    expect(engine.isReady()).toBe(true);
    expect(progress.some((p) => p.phase === 'downloading')).toBe(true);
  });

  it('rejects cleanly on worker error and remains ready for subsequent calls', async () => {
    const cachedBytes = new Uint8Array([1, 2, 3]).buffer;
    const cachesApi = {
      open: vi.fn().mockResolvedValue({
        match: vi.fn().mockResolvedValue({
          arrayBuffer: () => Promise.resolve(cachedBytes),
        }),
      }),
    };

    const engineErr = createKramaEngine({
      cachesApi,
      WorkerCtor: makeMockWorkerClass('error'),
      baseUrl: './',
    });
    await engineErr.loadModel();
    await expect(engineErr.transcribe(new Float32Array(1600))).rejects.toThrow('boom');
    expect(engineErr.isReady()).toBe(true);

    const engineCrash = createKramaEngine({
      cachesApi,
      WorkerCtor: makeMockWorkerClass('crash'),
      baseUrl: './',
    });
    await engineCrash.loadModel();
    await expect(engineCrash.transcribe(new Float32Array(1600))).rejects.toThrow('wasm crashed');
  });
});
