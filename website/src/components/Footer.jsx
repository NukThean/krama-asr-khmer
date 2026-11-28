import { ExternalLink, Info } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext.jsx';

export default function Footer() {
  const { t } = useI18n();

  const links = [
    { label: t('footer.linkGithub'), href: 'https://github.com/NukThean/krama-asr-khmer' },
    { label: t('footer.linkHfPytorch'), href: 'https://huggingface.co/Nukthean/krama-asr-khmer' },
    { label: t('footer.linkHfOnnx'), href: 'https://huggingface.co/Nukthean/krama-asr-khmer-onnx' },
    { label: t('footer.linkHfSpace'), href: 'https://huggingface.co/spaces/Nukthean/krama-asr-khmer-demo' },
    {
      label: t('footer.linkCommunity'),
      href: 'https://huggingface.co/spaces/Nukthean/krama-asr-khmer-demo/discussions',
    },
    { label: t('footer.linkTelegram'), href: 'https://t.me/cheanukthean' },
  ];

  return (
    <footer className="border-t border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-950">
      <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
        <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
          <div className="rounded-2xl border border-slate-200 bg-[#FAF9F6] p-6 lg:col-span-7 dark:border-slate-800 dark:bg-slate-900/80">
            <div className="flex items-center gap-2 text-slate-900 dark:text-white">
              <Info className="h-4 w-4 text-indigo-700 dark:text-indigo-400" />
              <h3 className="text-sm font-bold">{t('footer.scopeTitle')}</h3>
            </div>
            <ul className="mt-3 space-y-2 text-xs text-slate-600 sm:text-sm dark:text-slate-300">
              <li>• {t('footer.scopeItem1')}</li>
              <li>• {t('footer.scopeItem2')}</li>
              <li>• {t('footer.scopeItem3')}</li>
            </ul>
          </div>

          <div className="flex flex-col justify-between lg:col-span-5">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">
                {t('footer.linksTitle')}
              </h3>
              <div className="mt-3 flex flex-col gap-2">
                {links.map((link) => (
                  <a
                    key={link.href}
                    href={link.href}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 transition hover:text-indigo-700 dark:text-slate-300 dark:hover:text-indigo-400"
                  >
                    <span>{link.label}</span>
                    <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                ))}
              </div>
            </div>

            <div className="mt-6 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-4 dark:border-slate-800">
              <span className="rounded-md bg-indigo-50 px-2.5 py-1 font-mono text-xs font-semibold text-indigo-800 dark:bg-indigo-950/80 dark:text-indigo-300">
                {t('footer.licenseBadge')}
              </span>
              <span className="text-xs text-slate-500 dark:text-slate-400">
                {t('footer.builtNote')}
              </span>
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
}
