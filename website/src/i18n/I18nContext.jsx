import { createContext, useContext, useEffect, useMemo, useState } from 'react';
import en from './en.js';
import km from './km.js';

const STORAGE_KEY = 'krama-lang';
const DICTS = { en, km };

const I18nContext = createContext(null);

function resolvePath(dict, path) {
  const parts = path.split('.');
  let cur = dict;
  for (const part of parts) {
    if (cur && typeof cur === 'object' && part in cur) {
      cur = cur[part];
    } else {
      return path;
    }
  }
  return typeof cur === 'string' ? cur : path;
}

export function I18nProvider({ children }) {
  const [lang, setLang] = useState(() => {
    try {
      const saved = window.localStorage.getItem(STORAGE_KEY);
      return saved === 'km' || saved === 'en' ? saved : 'en';
    } catch {
      return 'en';
    }
  });

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, lang);
    } catch {
      // ignore storage failures in private windows
    }
    if (typeof document !== 'undefined') {
      document.documentElement.lang = lang;
    }
  }, [lang]);

  const value = useMemo(() => {
    const dict = DICTS[lang] || en;
    return {
      lang,
      setLang,
      toggleLang: () => setLang((prev) => (prev === 'en' ? 'km' : 'en')),
      t: (path, vars) => {
        let str = resolvePath(dict, path);
        if (vars) {
          for (const [k, v] of Object.entries(vars)) {
            str = str.replaceAll(`{${k}}`, String(v));
          }
        }
        return str;
      },
    };
  }, [lang]);

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n() {
  const ctx = useContext(I18nContext);
  if (!ctx) {
    throw new Error('useI18n must be used within an I18nProvider');
  }
  return ctx;
}
