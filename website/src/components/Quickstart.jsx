import { useState } from 'react';
import { Check, Copy, Terminal } from 'lucide-react';
import { SNIPPETS } from '../data/snippets.js';
import { useI18n } from '../i18n/I18nContext.jsx';

export default function Quickstart() {
  const { t } = useI18n();
  const [tab, setTab] = useState('onnx');
  const [copied, setCopied] = useState(false);

  const tabs = [
    { id: 'onnx', label: t('quickstart.tabOnnx') },
    { id: 'pytorch', label: t('quickstart.tabPytorch') },
    { id: 'bibtex', label: t('quickstart.tabBibtex') },
  ];

  const code = SNIPPETS[tab];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    } catch {
      // ignore
    }
  };

  return (
    <section id="quickstart" className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-20">
      <div className="max-w-2xl">
        <span className="font-mono text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-indigo-400">
          {t('quickstart.eyebrow')}
        </span>
        <h2 className="mt-2 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl dark:text-white">
          {t('quickstart.title')}
        </h2>
        <p className="mt-3 text-sm text-slate-600 sm:text-base dark:text-slate-300">
          {t('quickstart.subtitle')}
        </p>
      </div>

      <div className="mt-8 overflow-hidden rounded-2xl border border-slate-800 bg-[#0B1020] shadow-xl dark:border-slate-700">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-4 py-3 sm:px-6">
          <div className="flex flex-wrap items-center gap-1.5" role="tablist">
            <Terminal className="mr-2 hidden h-4 w-4 text-indigo-400 sm:block" />
            {tabs.map((item) => (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={tab === item.id}
                onClick={() => setTab(item.id)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  tab === item.id
                    ? 'bg-indigo-600 text-white'
                    : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-200 transition hover:bg-slate-700"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            <span>{copied ? t('quickstart.copiedBtn') : t('quickstart.copyBtn')}</span>
          </button>
        </div>

        <pre className="overflow-x-auto p-5 font-mono text-xs leading-relaxed text-slate-200 sm:p-6 sm:text-[13px]">
          <code>{code}</code>
        </pre>
      </div>
    </section>
  );
}
