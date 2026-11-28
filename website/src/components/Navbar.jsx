import { useState } from 'react';
import { Github, Menu, Moon, Sparkles, Sun, X } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext.jsx';
import { useTheme } from '../theme/ThemeContext.jsx';

function KramaMark() {
  return (
    <span
      aria-hidden="true"
      className="font-khmer relative flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-slate-900 text-xl font-bold leading-none text-[#FAF9F6] shadow-xs dark:bg-slate-800 dark:ring-1 dark:ring-slate-700"
    >
      ក
      <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-red-600" />
    </span>
  );
}

export default function Navbar() {
  const { lang, setLang, t } = useI18n();
  const { theme, toggleTheme } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);

  const navLinks = [
    { href: '#demos', label: t('nav.demos') },
    { href: '#studio', label: t('nav.studio') },
    { href: '#benchmarks', label: t('nav.benchmarks') },
    { href: '#quickstart', label: t('nav.quickstart') },
  ];

  return (
    <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-[#FAF9F6]/85 backdrop-blur-md dark:border-slate-800/80 dark:bg-[#070B14]/85">
      <div className="krama-stripe h-1 w-full opacity-85" />
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <a href="#" className="flex items-center gap-2.5 text-slate-900 dark:text-white">
          <KramaMark />
          <div className="flex items-baseline gap-1.5">
            <span className="text-lg font-bold tracking-tight">{t('brand.name')}</span>
            <span className="rounded-md bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-800 dark:bg-indigo-950/80 dark:text-indigo-300">
              {t('brand.subtitle')}
            </span>
          </div>
        </a>

        <nav className="hidden items-center gap-6 md:flex">
          {navLinks.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="text-sm font-medium text-slate-600 transition-colors hover:text-indigo-700 dark:text-slate-300 dark:hover:text-indigo-400"
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? t('nav.themeToLight') : t('nav.themeToDark')}
            title={theme === 'dark' ? t('nav.themeToLight') : t('nav.themeToDark')}
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-700 shadow-xs transition hover:border-indigo-300 hover:text-indigo-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-indigo-500 dark:hover:text-indigo-300"
          >
            {theme === 'dark' ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4" />}
          </button>

          <div
            role="group"
            aria-label="Language switcher"
            className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 shadow-xs dark:border-slate-700 dark:bg-slate-900"
          >
            <button
              type="button"
              onClick={() => setLang('en')}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold transition-colors ${
                lang === 'en'
                  ? 'bg-slate-900 text-white dark:bg-indigo-600'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white'
              }`}
            >
              EN
            </button>
            <button
              type="button"
              onClick={() => setLang('km')}
              className={`font-khmer rounded-md px-2.5 py-1 text-xs font-semibold transition-colors ${
                lang === 'km'
                  ? 'bg-indigo-700 text-white dark:bg-indigo-600'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white'
              }`}
            >
              ខ្មែរ
            </button>
          </div>

          <a
            href="https://huggingface.co/Nukthean/krama-asr-khmer"
            target="_blank"
            rel="noreferrer"
            className="hidden items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-xs transition hover:border-indigo-300 hover:text-indigo-700 sm:inline-flex dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-indigo-500 dark:hover:text-indigo-300"
          >
            <Sparkles className="h-3.5 w-3.5 text-amber-500" />
            <span>{t('nav.huggingface')}</span>
          </a>

          <a
            href="https://github.com/NukThean/krama-asr-khmer"
            target="_blank"
            rel="noreferrer"
            className="hidden items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-900 sm:inline-flex dark:bg-slate-800 dark:ring-1 dark:ring-slate-700 dark:hover:bg-indigo-700"
          >
            <Github className="h-3.5 w-3.5" />
            <span>{t('nav.github')}</span>
          </a>

          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            aria-label={mobileOpen ? t('nav.menuClose') : t('nav.menuOpen')}
            className="inline-flex items-center justify-center rounded-lg border border-slate-200 bg-white p-2 text-slate-700 md:hidden dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <div className="border-t border-slate-200 bg-white px-4 py-3 md:hidden dark:border-slate-800 dark:bg-slate-950">
          <div className="flex flex-col gap-2">
            {navLinks.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className="rounded-lg px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100 dark:text-slate-200 dark:hover:bg-slate-900"
              >
                {item.label}
              </a>
            ))}
            <div className="mt-1 flex gap-2 border-t border-slate-100 pt-2 dark:border-slate-800">
              <a
                href="https://huggingface.co/Nukthean/krama-asr-khmer"
                target="_blank"
                rel="noreferrer"
                className="flex-1 rounded-lg border border-slate-200 px-3 py-2 text-center text-xs font-semibold text-slate-700 dark:border-slate-700 dark:text-slate-200"
              >
                {t('nav.huggingface')}
              </a>
              <a
                href="https://github.com/NukThean/krama-asr-khmer"
                target="_blank"
                rel="noreferrer"
                className="flex-1 rounded-lg bg-slate-900 px-3 py-2 text-center text-xs font-semibold text-white dark:bg-indigo-600"
              >
                {t('nav.github')}
              </a>
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
