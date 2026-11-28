const SUPPORTED_EXT_RE = /\.(wav|mp3|flac|ogg|m4a|aac|opus|webm)$/i;

export function downmixToMono(channels) {
  if (!channels || channels.length === 0) return new Float32Array(0);
  const chCount = channels.length;
  const len = channels[0].length;
  const mono = new Float32Array(len);
  for (let c = 0; c < chCount; c++) {
    const ch = channels[c];
    for (let i = 0; i < len; i++) {
      mono[i] += ch[i] / chCount;
    }
  }
  return mono;
}

export function computeRmsLevel(samples) {
  if (!samples || samples.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    sum += v * v;
  }
  const rms = Math.sqrt(sum / samples.length);
  if (!Number.isFinite(rms)) return 0;
  return Math.max(0, Math.min(1, rms * 4));
}

export function pcmToWavBlob(pcm, sampleRate = 16000) {
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      v.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  v.setUint32(4, 36 + pcm.length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  writeStr(36, 'data');
  v.setUint32(40, pcm.length * 2, true);

  let pos = 44;
  for (let i = 0; i < pcm.length; i++, pos += 2) {
    const clamped = Math.max(-1, Math.min(1, pcm[i]));
    v.setInt16(pos, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
  }
  return new Blob([v], { type: 'audio/wav' });
}

export function validateAudioDuration(durationSec) {
  if (!Number.isFinite(durationSec) || durationSec < 0.2) {
    return { ok: false, errorKey: 'tooShort' };
  }
  if (durationSec > 120) {
    return { ok: false, errorKey: 'tooLong' };
  }
  return { ok: true };
}

export function isSupportedAudioFile(file) {
  if (!file) return false;
  if (typeof file.type === 'string' && file.type.startsWith('audio/')) {
    return true;
  }
  return typeof file.name === 'string' && SUPPORTED_EXT_RE.test(file.name);
}

export async function decodeAudioBlob(blob) {
  const ab = await blob.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ac = new AudioCtx();
  try {
    const decoded = await ac.decodeAudioData(ab);
    const channels = [];
    for (let c = 0; c < decoded.numberOfChannels; c++) {
      channels.push(decoded.getChannelData(c));
    }
    const mono = downmixToMono(channels);
    return {
      mono,
      sr: decoded.sampleRate,
      dur: decoded.length / decoded.sampleRate,
    };
  } finally {
    try {
      await ac.close();
    } catch {
      // ignore close errors
    }
  }
}

export async function resampleTo16k(mono, sr) {
  if (sr === 16000) return mono;
  const newLen = Math.max(1, Math.round((mono.length * 16000) / sr));
  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const oc = new OfflineCtx(1, newLen, 16000);
  const srcBuf = oc.createBuffer(1, mono.length, sr);
  srcBuf.copyToChannel(mono, 0);
  const src = oc.createBufferSource();
  src.buffer = srcBuf;
  src.connect(oc.destination);
  src.start();
  const rendered = await oc.startRendering();
  return rendered.getChannelData(0);
}
