import { describe, expect, it } from 'vitest';
import {
  computeRmsLevel,
  downmixToMono,
  isSupportedAudioFile,
  pcmToWavBlob,
  validateAudioDuration,
} from '../src/lib/audio.js';

describe('audio utilities', () => {
  it('downmixes multi-channel buffers to mono', () => {
    const ch0 = new Float32Array([0.2, 0.6, -0.4]);
    const ch1 = new Float32Array([0.4, 0.2, 0.4]);
    const mono = downmixToMono([ch0, ch1]);
    expect(mono).toBeInstanceOf(Float32Array);
    expect(mono[0]).toBeCloseTo(0.3, 5);
    expect(mono[1]).toBeCloseTo(0.4, 5);
    expect(mono[2]).toBeCloseTo(0.0, 5);
  });

  it('computes clamped RMS level safely for silence, clipping, and empty buffers', () => {
    expect(computeRmsLevel(new Float32Array(0))).toBe(0);
    expect(computeRmsLevel(new Float32Array([0, 0, 0]))).toBe(0);
    const loud = computeRmsLevel(new Float32Array([-2, 2, -2, 2]));
    expect(Number.isNaN(loud)).toBe(false);
    expect(loud).toBeLessThanOrEqual(1);
    expect(loud).toBeGreaterThan(0.5);
  });

  it('encodes 16-bit PCM WAV blob with clamping and RIFF/WAVE header', async () => {
    const pcm = new Float32Array([-2.0, 0.0, 2.0]);
    const blob = pcmToWavBlob(pcm, 16000);
    expect(blob.size).toBe(44 + pcm.length * 2);
    const bytes = new Uint8Array(await blob.arrayBuffer());
    expect(String.fromCharCode(...bytes.slice(0, 4))).toBe('RIFF');
    expect(String.fromCharCode(...bytes.slice(8, 12))).toBe('WAVE');
    const view = new DataView(bytes.buffer);
    expect(view.getInt16(44, true)).toBe(-32768);
    expect(view.getInt16(46, true)).toBe(0);
    expect(view.getInt16(48, true)).toBe(32767);
  });

  it('validates audio duration bounds (0.2s to 120s)', () => {
    expect(validateAudioDuration(0.1)).toEqual({ ok: false, errorKey: 'tooShort' });
    expect(validateAudioDuration(121)).toEqual({ ok: false, errorKey: 'tooLong' });
    expect(validateAudioDuration(3.5)).toEqual({ ok: true });
  });

  it('accepts supported audio files and rejects non-audio files', () => {
    expect(isSupportedAudioFile({ name: 'clip.wav', type: '' })).toBe(true);
    expect(isSupportedAudioFile({ name: 'clip.mp3', type: 'audio/mpeg' })).toBe(true);
    expect(isSupportedAudioFile({ name: 'clip.m4a', type: '' })).toBe(true);
    expect(isSupportedAudioFile({ name: 'clip.ogg', type: '' })).toBe(true);
    expect(isSupportedAudioFile({ name: 'clip.flac', type: '' })).toBe(true);
    expect(isSupportedAudioFile({ name: 'notes.txt', type: 'text/plain' })).toBe(false);
    expect(isSupportedAudioFile({ name: 'image.png', type: 'image/png' })).toBe(false);
  });
});
