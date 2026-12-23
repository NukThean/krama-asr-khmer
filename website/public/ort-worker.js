/* Krama ASR v3 — in-browser inference worker.
 *
 * Hosts onnxruntime-web (WASM) and runs the INT8 encoder for
 * Nukthean/krama-asr-khmer-onnx entirely client-side.
 *
 * Pipeline (exact port of krama_onnx.py, greedy path):
 *   wav 16k mono -> quiet-valley chunking (25s) -> log-mel [1,T,128]
 *   -> INT8 encoder (MatMulInteger/DynamicQuantizeLinear in WASM)
 *   -> greedy CTC collapse -> 4,096 v11 Khmer vocabulary (with native ។ ៗ ? !) -> text
 */

/* eslint-disable no-restricted-globals */

const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.js";
const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";

const FRAME = 320;   // log-mel frame length (20 ms)
const HOP = 160;     // 10 ms hop
const FFT = 512;
const N_BINS = 257;  // FFT/2+1
const N_MELS = 128;
const PAD_LEFT = FRAME / 2;
const MEL_FLOOR = 0.001;
const SR = 16000;
const CHUNK_SECONDS = 25.0;

let session = null;
let tokens = null;       // 4,096 v11 token strings
let blankId = 0;
let specialSet = new Set([0, 1, 2, 4095]);
let windowBuf = null;    // Float32Array(320)
let melBuf = null;       // Float32Array(257*128), row-major [k][m]
let fftTables = null;

/* ---------- FFT (iterative radix-2, matches np.fft.rfft for n=512) ---------- */

function makeFftTables(n) {
  const levels = Math.round(Math.log2(n));
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i, r = 0;
    for (let b = 0; b < levels; b++) { r = (r << 1) | (x & 1); x >>= 1; }
    rev[i] = r;
  }
  const cosT = new Float64Array(n / 2);
  const sinT = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cosT[i] = Math.cos((-2 * Math.PI * i) / n);
    sinT[i] = Math.sin((-2 * Math.PI * i) / n);
  }
  return { rev, cosT, sinT };
}

function fftInplace(re, im, t) {
  const n = re.length;
  const { rev, cosT, sinT } = t;
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0; j < half; j++) {
        const k = j * step;
        const c = cosT[k], s = sinT[k];
        const a = i + j, b = a + half;
        const tre = re[b] * c - im[b] * s;
        const tim = re[b] * s + im[b] * c;
        re[b] = re[a] - tre; im[b] = im[a] - tim;
        re[a] += tre; im[a] += tim;
      }
    }
  }
}

/* ---------- log-mel (port of compute_logmel in krama_onnx.py) ---------- */

function computeLogmel(wav) {
  const n = wav.length;
  const paddedLen = n + PAD_LEFT;
  if (paddedLen < FRAME + 1) return null;

  const T = Math.floor((paddedLen - (FRAME + 1)) / HOP) + 1;
  const feats = new Float32Array(T * N_MELS);
  const mask = new Uint8Array(T); // 1 = valid frame

  const re = new Float64Array(FFT);
  const im = new Float64Array(FFT);
  const spec = new Float64Array(N_BINS);

  for (let t = 0; t < T; t++) {
    const off = t * HOP;
    for (let i = 0; i < FRAME; i++) {
      const idx = off + i;
      const w = windowBuf[i];
      if (idx < PAD_LEFT) { re[i] = 0; }
      else { re[i] = (idx - PAD_LEFT < n ? wav[idx - PAD_LEFT] : 0) * w; }
      im[i] = 0;
    }
    for (let i = FRAME; i < FFT; i++) { re[i] = 0; im[i] = 0; }

    fftInplace(re, im, fftTables);
    for (let k = 0; k < N_BINS; k++) spec[k] = Math.hypot(re[k], im[k]);

    const base = t * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      let s = 0;
      for (let k = 0; k < N_BINS; k++) s += spec[k] * melBuf[k * N_MELS + m];
      feats[base + m] = Math.log(s + MEL_FLOOR);
    }
  }

  const limit = n + PAD_LEFT;
  for (let t = 0; t < T; t++) {
    if (t * HOP + FRAME < limit) mask[t] = 1;
    else feats.fill(0, t * N_MELS, (t + 1) * N_MELS);
  }
  return { feats, mask, T };
}

/* ---------- quiet-valley chunking (port of _split_long_audio) ---------- */

function splitLongAudio(wav) {
  const maxS = Math.max(SR, Math.floor(CHUNK_SECONDS * SR));
  if (wav.length <= maxS) return [wav];
  const minCut = Math.floor(maxS * 0.72);
  const win = Math.max(1, Math.floor(SR / 10));
  const step = Math.max(1, win >> 1);
  const parts = [];
  let start = 0;
  while (wav.length - start > maxS) {
    const lo = start + minCut;
    const hi = start + maxS - win;
    let cut;
    if (hi <= lo) {
      cut = start + maxS;
    } else {
      let bestE = Infinity, bestA = lo;
      for (let a = lo; a <= hi; a += step) {
        let e = 0;
        for (let i = 0; i < win; i++) { const v = wav[a + i]; e += v * v; }
        if (e < bestE) { bestE = e; bestA = a; }
      }
      cut = bestA + (win >> 1);
    }
    parts.push(wav.subarray(start, cut));
    start = cut;
  }
  if (start < wav.length) {
    const tail = wav.subarray(start);
    if (tail.length > SR / 20 || parts.length === 0) {
      parts.push(tail);
    } else {
      const prev = parts.pop();
      const merged = new Float32Array(prev.length + tail.length);
      merged.set(prev, 0);
      merged.set(tail, prev.length);
      parts.push(merged);
    }
  }
  return parts;
}

/* ---------- greedy CTC (port of _greedy_ctc_decode) ---------- */

function greedyCtc(logits, T, V, encMask) {
  let tLen = 0;
  for (let t = 0; t < T; t++) tLen += encMask[t];
  if (tLen <= 0) return [];
  const ids = [];
  let prev = -1;
  for (let t = 0; t < tLen; t++) {
    const base = t * V;
    let bestI = logits[base], best = 0;
    for (let v = 1; v < V; v++) {
      const x = logits[base + v];
      if (x > bestI) { bestI = x; best = v; }
    }
    if (best !== prev && best !== blankId && !specialSet.has(best)) ids.push(best);
    prev = best;
  }
  return ids;
}

function decodeTokens(ids) {
  let out = "";
  const n = tokens.length;
  for (const i of ids) if (i >= 0 && i < n && !specialSet.has(i)) out += tokens[i];
  return out;
}

/* ---------- messages ---------- */

async function init(modelBuffer) {
  try {
    importScripts(ORT_CDN);
    ort.env.wasm.wasmPaths = ORT_WASM_PATHS;
    ort.env.logLevel = "warning";

    const bin = await (await fetch("logmel_params.bin")).arrayBuffer();
    const f32 = new Float32Array(bin);
    windowBuf = f32.subarray(0, FRAME);
    melBuf = f32.subarray(FRAME, FRAME + N_BINS * N_MELS);
    fftTables = makeFftTables(FFT);

    const cfg = await (await fetch("config.json")).json();
    const vocab = await (await fetch("vocab.json")).json();
    tokens = vocab.tokens;

    const st = cfg.special_tokens || {};
    blankId = Number.isInteger(st.blank_id) ? st.blank_id : 0;
    if (Array.isArray(st.special_ids)) {
      specialSet = new Set(st.special_ids);
    } else if (tokens.length === 4096) {
      specialSet = new Set([0, 1, 2, 4095]);
    } else {
      specialSet = new Set([0, 1, 2, 3, 4]);
    }

    session = await ort.InferenceSession.create(modelBuffer, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    postMessage({ type: "ready", inputNames: session.inputNames, outputNames: session.outputNames });
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.message ? err.message : err) });
  }
}

async function transcribe(wav) {
  const tTotal0 = performance.now();
  let melMs = 0, encMs = 0;
  let text = "";
  const parts = splitLongAudio(wav);
  for (const part of parts) {
    const t0 = performance.now();
    const lm = computeLogmel(part);
    melMs += performance.now() - t0;
    if (!lm) continue;

    const feats = new ort.Tensor("float32", lm.feats, [1, lm.T, N_MELS]);
    const fmask = new ort.Tensor("bool", lm.mask, [1, lm.T]);
    const t1 = performance.now();
    const out = await session.run({ input_features: feats, feature_mask: fmask });
    encMs += performance.now() - t1;

    const logits = out.logits.data;
    const V = out.logits.dims[2];
    const encMask = out.encoder_mask.data;
    text += decodeTokens(greedyCtc(logits, out.logits.dims[1], V, encMask));
  }
  const took = (performance.now() - tTotal0) / 1000;
  const dur = wav.length / SR;
  postMessage({
    type: "result",
    text,
    took_s: Math.round(took * 100) / 100,
    audio_s: Math.round(dur * 100) / 100,
    rtf: Math.round((took / Math.max(1e-6, dur)) * 100) / 100,
    mel_ms: Math.round(melMs),
    enc_ms: Math.round(encMs),
  });
}

onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "init") init(msg.modelBuffer);
  else if (msg.type === "transcribe") {
    if (!session) { postMessage({ type: "error", message: "Model not loaded yet." }); return; }
    transcribe(new Float32Array(msg.wav)).catch((e) =>
      postMessage({ type: "error", message: String(e && e.message ? e.message : e) })
    );
  }
};
