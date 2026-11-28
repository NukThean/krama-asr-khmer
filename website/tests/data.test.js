import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { SAMPLES } from '../src/data/samples.js';
import { BENCHMARKS } from '../src/data/benchmarks.js';
import { SNIPPETS } from '../src/data/snippets.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const publicDir = path.resolve(__dirname, '../public');

describe('website structured data', () => {
  it('provides 6 valid public sample clips (including hard clips) with existing WAV files', () => {
    expect(SAMPLES).toHaveLength(6);
    const hardClips = SAMPLES.filter((s) => s.cer > 0);
    expect(hardClips.length).toBeGreaterThanOrEqual(2);

    for (const sample of SAMPLES) {
      expect(sample.audioPath.startsWith('/')).toBe(false);
      expect(sample.splitKey).not.toContain('slang');
      expect(sample.transcript).toMatch(/[\u1780-\u17FF]/);
      if (sample.cer > 0) {
        expect(typeof sample.reference).toBe('string');
        expect(sample.reference).toMatch(/[\u1780-\u17FF]/);
        expect(sample.reference).not.toBe(sample.transcript);
      }
      const fullPath = path.join(publicDir, sample.audioPath);
      expect(fs.existsSync(fullPath), `${sample.audioPath} should exist`).toBe(true);
      expect(fs.statSync(fullPath).size).toBeGreaterThan(1000);
    }

    const logoPath = path.join(publicDir, 'krama-logo.svg');
    expect(fs.existsSync(logoPath), 'krama-logo.svg should exist').toBe(true);
    expect(fs.statSync(logoPath).size).toBeGreaterThan(100);
  });

  it('contains exact benchmark records for the 5-domain CPU benchmark', () => {
    expect(BENCHMARKS.clean5Domain).toHaveLength(6);
    const macro = BENCHMARKS.clean5Domain.find((r) => r.isSummary);
    expect(macro).toBeDefined();
    expect(macro.beam5Cer).toBe(3.33);
    expect(macro.greedyCer).toBe(3.55);
  });

  it('includes non-empty quickstart code snippets', () => {
    expect(SNIPPETS.onnx).toContain('krama_onnx');
    expect(SNIPPETS.pytorch).toContain('krama_asr');
    expect(SNIPPETS.bibtex).toContain('nukthean2026kramaasrkhmer');
  });
});
