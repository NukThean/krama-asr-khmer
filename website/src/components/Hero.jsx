import { useEffect, useRef } from 'react';
import { ArrowRight, Github, Headphones, Mic } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext.jsx';
import { useTheme } from '../theme/ThemeContext.jsx';

function AcousticCanvas({ theme }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext('2d');
    if (!ctx) return undefined;

    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    let rafId = 0;
    let phase = 0;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const drawFrame = () => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);

      const isDark = theme === 'dark';
      const waves = [
        {
          amp: 24,
          freq: 0.008,
          speed: 0.022,
          color: isDark ? 'rgba(129, 140, 248, 0.22)' : 'rgba(79, 70, 229, 0.16)',
          yOff: 0.45,
        },
        {
          amp: 18,
          freq: 0.012,
          speed: -0.018,
          color: isDark ? 'rgba(248, 113, 113, 0.16)' : 'rgba(185, 28, 28, 0.11)',
          yOff: 0.56,
        },
        {
          amp: 12,
          freq: 0.018,
          speed: 0.014,
          color: isDark ? 'rgba(148, 163, 184, 0.14)' : 'rgba(15, 23, 42, 0.08)',
          yOff: 0.64,
        },
      ];

      for (const wave of waves) {
        ctx.beginPath();
        for (let x = 0; x <= w; x += 6) {
          const y =
            h * wave.yOff +
            Math.sin(x * wave.freq + phase * (wave.speed * 45)) * wave.amp *
              Math.sin((x / Math.max(1, w)) * Math.PI);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = wave.color;
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      if (!reducedMotion) {
        phase += 0.018;
        rafId = requestAnimationFrame(drawFrame);
      }
    };

    resize();
    drawFrame();
    window.addEventListener('resize', resize);
    return () => {
      window.removeEventListener('resize', resize);
      cancelAnimationFrame(rafId);
    };
  }, [theme]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 h-full w-full"
    />
  );
}

export default function Hero() {
  const { t, lang } = useI18n();
  const { theme } = useTheme();

  const kpis = [
    {
      value: t('hero.kpi1Value'),
      label: t('hero.kpi1Label'),
      accent: 'text-indigo-700 dark:text-indigo-400',
    },
    {
      value: t('hero.kpi2Value'),
      label: t('hero.kpi2Label'),
      accent: 'text-slate-900 dark:text-white',
    },
    {
      value: t('hero.kpi3Value'),
      label: t('hero.kpi3Label'),
      accent: 'text-red-700 dark:text-red-400',
    },
  ];

  return (
    <section className="krama-grid-bg relative overflow-hidden border-b border-slate-200/80 dark:border-slate-800/80">
      <AcousticCanvas theme={theme} />
      <div className="relative mx-auto max-w-6xl px-4 pb-16 pt-14 sm:px-6 sm:pb-24 sm:pt-20">
        <div className="mx-auto max-w-3xl text-center">
          <span className="inline-flex items-center gap-2 rounded-full border border-indigo-200 bg-white/90 px-3.5 py-1 text-xs font-semibold text-indigo-800 shadow-xs dark:border-indigo-500/30 dark:bg-slate-900/90 dark:text-indigo-300">
            <span className="h-2 w-2 rounded-full bg-red-600 dark:bg-red-500" />
            {t('hero.eyebrow')}
          </span>

          <h1
            className={`mt-6 text-4xl font-extrabold tracking-tight text-slate-900 sm:text-5xl lg:text-6xl dark:text-white ${
              lang === 'km' ? 'font-khmer leading-[1.35]!' : 'leading-[1.1]'
            }`}
          >
            {t('hero.titleLine1')}{' '}
            <span className="bg-gradient-to-r from-indigo-800 via-indigo-600 to-red-700 bg-clip-text text-transparent dark:from-indigo-400 dark:via-indigo-300 dark:to-red-400">
              {t('hero.titleLine2')}
            </span>
          </h1>

          <p className="mx-auto mt-6 max-w-2xl text-base text-slate-600 sm:text-lg dark:text-slate-300">
            {t('hero.description')}
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <a
              href="#studio"
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-700 px-5 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-800 dark:bg-indigo-600 dark:hover:bg-indigo-500"
            >
              <Mic className="h-4 w-4" />
              <span>{t('hero.ctaPrimary')}</span>
              <ArrowRight className="h-4 w-4" />
            </a>

            <a
              href="#demos"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-5 py-3 text-sm font-semibold text-slate-800 shadow-xs transition hover:border-indigo-300 hover:text-indigo-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:border-indigo-500 dark:hover:text-indigo-300"
            >
              <Headphones className="h-4 w-4 text-red-600 dark:text-red-400" />
              <span>{t('hero.ctaSecondary')}</span>
            </a>

            <a
              href="https://github.com/NukThean/krama-asr-khmer"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-xl border border-transparent px-4 py-3 text-sm font-semibold text-slate-600 transition hover:text-slate-900 dark:text-slate-300 dark:hover:text-white"
            >
              <Github className="h-4 w-4" />
              <span>{t('hero.ctaGithub')}</span>
            </a>
          </div>
        </div>

        <div className="mx-auto mt-12 grid max-w-4xl grid-cols-1 gap-4 sm:grid-cols-3">
          {kpis.map((kpi) => (
            <div
              key={kpi.label}
              className="rounded-2xl border border-slate-200/90 bg-white/90 p-5 text-center shadow-xs backdrop-blur-xs dark:border-slate-800 dark:bg-slate-900/85"
            >
              <div className={`font-mono text-2xl font-bold tracking-tight sm:text-3xl ${kpi.accent}`}>
                {kpi.value}
              </div>
              <div className="mt-1 text-xs font-medium text-slate-600 sm:text-sm dark:text-slate-400">
                {kpi.label}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
