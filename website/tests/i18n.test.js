import { describe, expect, it } from 'vitest';
import en from '../src/i18n/en.js';
import km from '../src/i18n/km.js';

function flattenKeys(obj, prefix = '') {
  const out = {};
  for (const [k, v] of Object.entries(obj)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === 'object' && !Array.isArray(v)) {
      Object.assign(out, flattenKeys(v, key));
    } else {
      out[key] = v;
    }
  }
  return out;
}

describe('i18n dictionaries', () => {
  const flatEn = flattenKeys(en);
  const flatKm = flattenKeys(km);

  it('has identical key sets between English and Khmer', () => {
    expect(Object.keys(flatEn).sort()).toEqual(Object.keys(flatKm).sort());
  });

  it('has only non-empty string values in both languages', () => {
    for (const [key, val] of Object.entries(flatEn)) {
      expect(typeof val, `en.${key}`).toBe('string');
      expect(val.trim().length, `en.${key}`).toBeGreaterThan(0);
    }
    for (const [key, val] of Object.entries(flatKm)) {
      expect(typeof val, `km.${key}`).toBe('string');
      expect(val.trim().length, `km.${key}`).toBeGreaterThan(0);
    }
  });

  it('contains Khmer Unicode script in km.js', () => {
    const joined = Object.values(flatKm).join(' ');
    expect(joined).toMatch(/[\u1780-\u17FF]/);
  });
});
