/* Krama ASR — static in-browser demo (no server, audio never leaves the device).
 *
 * Downloads the INT8 ONNX encoder (~350 MB, one-time, cached in the browser),
 * runs onnxruntime-web in a worker, and transcribes mic/uploaded audio to
 * Khmer text with greedy CTC over the 4,096 v11 Khmer vocabulary (with native ។ ៗ ? !).
 */

const MODEL_URL =
  "https://huggingface.co/Nukthean/krama-asr-khmer-onnx/resolve/main/encoder.int8.onnx";
const CACHE_NAME = "krama-encoder-int8-v3";
const OLD_CACHES = ["krama-encoder-int8-v1", "krama-encoder-int8-v2"];

const $ = (id) => document.getElementById(id);
const micBtn = $("mic"), stateEl = $("state"), meterEl = $("meter"),
      timerEl = $("timer"), loadBtn = $("load"), loadBoxEl = $("loadbox"),
      barEl = $("bar"), barTxt = $("bar-text"), pillEl = $("p-model"),
      fileInput = $("fileInput"), playerEl = $("player"), audioEl = $("audio"),
      textEl = $("text"), statEl = $("stat"), copyBtn = $("copy"),
      rerunBtn = $("rerun");

let worker = null, modelReady = false, downloading = false, modelCached = false;
let lastWav16k = null, lastBlob = null, lastName = "take.wav";

/* ---------- model download (streamed, cached via Cache API) ---------- */

async function isCached() {
  if (!("caches" in self)) return false;
  try {
    const cache = await caches.open(CACHE_NAME);
    return (await cache.match(MODEL_URL)) !== undefined;
  } catch (_) { return false; }
}

async function fetchModelBuffer() {
  if ("caches" in self) { for (const oc of OLD_CACHES) { try { await caches.delete(oc); } catch (_) {} } }
  if ("caches" in self) {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(MODEL_URL);
      if (hit) {
        modelCached = true;
        barTxt.textContent = "Loading cached model…";
        $("bar-fill").style.width = "100%";
        const buf = await hit.arrayBuffer();
        barTxt.textContent = "Building session…";
        return buf;
      }
    } catch (_) { /* fall through to network */ }
  }

  const resp = await fetch(MODEL_URL);
  if (!resp.ok) throw new Error(`Download failed: HTTP ${resp.status}`);

  const total = Number(resp.headers.get("Content-Length")) || 0;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0, lastPaint = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastPaint > 120) {
      lastPaint = now;
      const mb = received / 1048576;
      if (total) {
        const pct = ((received / total) * 100).toFixed(1);
        $("bar-fill").style.width = pct + "%";
        barTxt.textContent = `${pct}% — ${mb.toFixed(0)} / ${(total / 1048576).toFixed(0)} MB`;
      } else {
        barTxt.textContent = `${mb.toFixed(0)} MB downloaded…`;
      }
    }
  }
  $("bar-fill").style.width = "100%";

  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }

  // Store the assembled buffer in Cache API before transferring it to the worker.
  if ("caches" in self) {
    barTxt.textContent = "Caching model in browser…";
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        MODEL_URL,
        new Response(out, { headers: { "Content-Type": "application/octet-stream" } })
      );
      modelCached = true;
    } catch (e) {
      console.warn("Cache API write skipped:", e);
    }
  }

  barTxt.textContent = "Building session…";
  return out.buffer;
}

async function loadModel() {
  if (modelReady || downloading) return;
  downloading = true;
  loadBtn.disabled = true;
  loadBtn.textContent = "Loading…";
  stateEl.textContent = "Downloading model (one-time, cached afterwards)…";
  try {
    const buf = await fetchModelBuffer();
    worker = new Worker("ort-worker.js");
    worker.onmessage = onWorkerMessage;
    worker.onerror = (e) => {
      stateEl.textContent = "Worker error: " + (e.message || "unknown");
      barTxt.textContent = "Failed to initialize session.";
      loadBtn.disabled = false;
      loadBtn.textContent = "Load model";
      downloading = false;
    };
    worker.postMessage({ type: "init", modelBuffer: buf }, [buf]);
  } catch (err) {
    stateEl.textContent = "Could not load model: " + (err.message || err);
    barTxt.textContent = "Model load failed.";
    loadBtn.disabled = false;
    loadBtn.textContent = "Load model";
    downloading = false;
  }
}

function onWorkerMessage(ev) {
  const m = ev.data;
  if (m.type === "ready") {
    modelReady = true;
    downloading = false;
    loadBoxEl.classList.add("done");
    loadBtn.textContent = "Model loaded ✓ (runs offline after first visit)";
    barTxt.textContent = modelCached
      ? "Ready — cached in your browser (runs 100% locally)."
      : "Ready — running locally in your browser (cache unavailable in this window).";
    pillEl.textContent = "model: ready (in-browser)";
    pillEl.className = "pill on";
    stateEl.textContent = "Model ready. Click the mic and speak Khmer — or upload a file.";
  } else if (m.type === "result") {
    textEl.textContent = m.text || "(empty)";
    statEl.textContent =
      `${m.took_s}s for ${m.audio_s}s audio · RTF ${m.rtf} · ` +
      `mel ${m.mel_ms}ms + encoder ${m.enc_ms}ms · WASM in your browser`;
    stateEl.textContent = `Done in ${m.took_s}s for ${m.audio_s}s audio. Speak again or upload another file.`;
    micBtn.disabled = false;
  } else if (m.type === "error") {
    stateEl.textContent = "Inference error: " + m.message;
    if (!modelReady) {
      barTxt.textContent = "Failed to initialize session.";
      loadBtn.disabled = false;
      loadBtn.textContent = "Load model";
      downloading = false;
    }
    micBtn.disabled = false;
  }
}

/* ---------- audio in: mic + upload ---------- */

function pcmToWavBlob(pcm, sr) {
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  ws(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); ws(8, "WAVE");
  ws(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  ws(36, "data"); v.setUint32(40, pcm.length * 2, true);
  let pos = 44;
  for (let i = 0; i < pcm.length; i++, pos += 2) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    v.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([v], { type: "audio/wav" });
}

function resampleTo16k(mono, sr) {
  if (sr === 16000) return Promise.resolve(mono);
  const newLen = Math.max(1, Math.round((mono.length * 16000) / sr));
  const oc = new OfflineAudioContext(1, newLen, 16000);
  const srcBuf = oc.createBuffer(1, mono.length, sr);
  srcBuf.copyToChannel(mono, 0);
  const src = oc.createBufferSource();
  src.buffer = srcBuf;
  src.connect(oc.destination);
  src.start();
  return oc.startRendering().then((r) => r.getChannelData(0));
}

async function decodeBlob(blob) {
  const ab = await blob.arrayBuffer();
  const ac = new AudioContext();
  const buf = await ac.decodeAudioData(ab);
  await ac.close();
  const ch = buf.numberOfChannels, len = buf.length;
  const mono = new Float32Array(len);
  for (let c = 0; c < ch; c++) {
    const d = buf.getChannelData(c);
    for (let i = 0; i < len; i++) mono[i] += d[i] / ch;
  }
  return { mono, sr: buf.sampleRate, dur: len / buf.sampleRate };
}

function runTranscribe(wav16k) {
  lastWav16k = wav16k;
  const dur = wav16k.length / 16000;
  if (dur < 0.2) { stateEl.textContent = "Recording too short."; return; }
  if (dur > 120) { stateEl.textContent = "Please keep audio under 2 minutes."; return; }
  micBtn.disabled = true;
  textEl.textContent = "";
  statEl.textContent = "";
  stateEl.textContent = `Transcribing ${dur.toFixed(1)}s of audio in your browser…`;
  const copy = new Float32Array(wav16k);
  worker.postMessage({ type: "transcribe", wav: copy }, [copy.buffer]);
}

/* mic capture (same approach as the local demo server) */
let stream = null, ctx = null, node = null, chunks = [], recording = false, t0 = 0, timerId = null;

async function startRec() {
  if (!modelReady) { stateEl.textContent = "Load the model first."; return; }
  stream = await navigator.mediaDevices.getUserMedia({
    // No WebRTC echoCancellation/noiseSuppression/autoGain: they apply
    // nonlinear spectral processing the ASR model never saw in training
    // (it was trained with MUSAN/RIR noise augmentation on raw audio).
    audio: {
      channelCount: 1,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  });
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  const src = ctx.createMediaStreamSource(stream);
  node = ctx.createScriptProcessor(4096, 1, 1);
  chunks = [];
  node.onaudioprocess = (e) => {
    if (!recording) return;
    const ch = e.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(ch));
    let sum = 0;
    for (let i = 0; i < ch.length; i++) sum += ch[i] * ch[i];
    meterEl.style.width = Math.min(100, Math.sqrt(sum / ch.length) * 500) + "%";
  };
  src.connect(node);
  node.connect(ctx.destination);
  recording = true;
  t0 = performance.now();
  micBtn.classList.add("recording");
  micBtn.textContent = "■";
  stateEl.textContent = "Listening… click ■ or press Space when done.";
  timerId = setInterval(() => {
    timerEl.textContent = ((performance.now() - t0) / 1000).toFixed(1) + "s";
  }, 100);
}

async function stopRec() {
  recording = false;
  clearInterval(timerId);
  timerEl.textContent = "";
  micBtn.classList.remove("recording");
  micBtn.textContent = "●";
  meterEl.style.width = "0%";
  const sr = ctx ? ctx.sampleRate : 16000;
  try { node && node.disconnect(); } catch (_) {}
  try { stream && stream.getTracks().forEach((t) => t.stop()); } catch (_) {}
  try { ctx && await ctx.close(); } catch (_) {}
  if (!chunks.length) { stateEl.textContent = "No audio captured."; return; }

  let n = 0;
  for (const c of chunks) n += c.length;
  const pcm = new Float32Array(n);
  let off = 0;
  for (const c of chunks) { pcm.set(c, off); off += c.length; }

  lastBlob = pcmToWavBlob(pcm, sr);
  lastName = "take.wav";
  const url = URL.createObjectURL(lastBlob);
  audioEl.src = url;
  playerEl.classList.add("on");

  const wav16k = await resampleTo16k(pcm, sr);
  runTranscribe(wav16k);
}

micBtn.addEventListener("click", () => (recording ? stopRec() : startRec()));
window.addEventListener("keydown", (ev) => {
  if (ev.code === "Space" &&
      document.activeElement.tagName !== "TEXTAREA" &&
      document.activeElement.tagName !== "INPUT") {
    ev.preventDefault();
    if (modelReady) recording ? stopRec() : startRec();
  }
});

async function handleAudioFile(f) {
  if (!modelReady) { stateEl.textContent = "Load the model first."; return; }
  if (!f) return;
  lastBlob = f;
  lastName = f.name;
  const url = URL.createObjectURL(f);
  audioEl.src = url;
  playerEl.classList.add("on");
  stateEl.textContent = "Decoding " + f.name + "…";
  try {
    const { mono, sr } = await decodeBlob(f);
    const wav16k = await resampleTo16k(mono, sr);
    runTranscribe(wav16k);
  } catch (err) {
    stateEl.textContent = "Could not decode audio: " + (err.message || err);
  }
}

/* ---- drag & drop: the whole page is a drop target ---- */

const dropOverlay = $("dropOverlay");
let dragDepth = 0;

window.addEventListener("dragenter", (ev) => {
  ev.preventDefault();
  if (!ev.dataTransfer || !Array.from(ev.dataTransfer.types).includes("Files")) return;
  dragDepth++;
  dropOverlay.classList.add("on");
});
window.addEventListener("dragover", (ev) => ev.preventDefault());
window.addEventListener("dragleave", (ev) => {
  ev.preventDefault();
  if (--dragDepth <= 0) { dragDepth = 0; dropOverlay.classList.remove("on"); }
});
window.addEventListener("drop", async (ev) => {
  ev.preventDefault();
  dragDepth = 0;
  dropOverlay.classList.remove("on");
  const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
  if (!f) return;
  if (modelReady && !(f.type.startsWith("audio/") || /\.(wav|mp3|flac|ogg|m4a|aac|opus|webm)$/i.test(f.name))) {
    stateEl.textContent = "That doesn't look like an audio file: " + f.name;
    return;
  }
  await handleAudioFile(f);
});

fileInput.addEventListener("change", async () => {
  const f = fileInput.files && fileInput.files[0];
  fileInput.value = "";
  await handleAudioFile(f);
});

rerunBtn.addEventListener("click", async () => {
  if (!lastWav16k || !modelReady) return;
  runTranscribe(lastWav16k);
});

copyBtn.addEventListener("click", async () => {
  const t = textEl.textContent;
  if (!t) return;
  await navigator.clipboard.writeText(t);
  const old = copyBtn.textContent;
  copyBtn.textContent = "Copied!";
  setTimeout(() => (copyBtn.textContent = old), 1000);
});

loadBtn.addEventListener("click", loadModel);

/* if already cached, skip the scary warning */
isCached().then((hit) => {
  if (hit) {
    loadBtn.textContent = "Load model (cached — instant)";
    barTxt.textContent = "Model already cached in your browser.";
  }
});
