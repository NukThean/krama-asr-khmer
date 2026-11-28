import { useEffect, useRef, useState } from 'react';
import { Check, Copy, Cpu, Pause, Play, Sparkles } from 'lucide-react';
import { SAMPLES } from '../data/samples.js';
import { useI18n } from '../i18n/I18nContext.jsx';
import { resolveAssetUrl } from '../lib/kramaEngine.js';

function SampleCard({
  sample,
  isPlaying,
  progress,
  onTogglePlay,
  onSeek,
  modelReady,
  isRunningLive,
  liveResult,
  onRunSample,
}) {
  const { lang, t } = useI18n();
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(sample.transcript);
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    } catch {
      // ignore clipboard errors
    }
  };

  const bars = sample.waveform;
  const activeBars = Math.round(progress * bars.length);

  return (
    <article className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-5 shadow-xs transition hover:border-indigo-200 hover:shadow-md sm:p-6 dark:border-slate-800 dark:bg-slate-900/90 dark:hover:border-indigo-500/40">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100">
            {lang === 'km' ? sample.titleKm : sample.titleEn}
          </h3>
          <span
            className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2.5 py-1 font-mono text-[11px] font-semibold ${
              sample.cer > 0
                ? 'bg-amber-50 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300'
                : 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
            }`}
          >
            {sample.cer > 0
              ? t('samples.cerFormat', { cer: sample.cer.toFixed(2) })
              : t('samples.cerBadge')}
          </span>
        </div>

        {/* Custom Waveform Audio Player */}
        <div className="mt-4 flex items-center gap-3 rounded-xl border border-slate-200 bg-slate-50/80 p-3 dark:border-slate-800 dark:bg-slate-950/60">
          <button
            type="button"
            onClick={() => onTogglePlay(sample)}
            aria-label={isPlaying ? t('samples.pause') : t('samples.play')}
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-indigo-700 text-white shadow-xs transition hover:bg-indigo-800 dark:bg-indigo-600 dark:hover:bg-indigo-500"
          >
            {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
          </button>

          <div
            role="slider"
            tabIndex={0}
            aria-label={lang === 'km' ? sample.titleKm : sample.titleEn}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(progress * 100)}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
              onSeek(sample, ratio);
            }}
            onKeyDown={(e) => {
              if (e.key === 'ArrowRight') onSeek(sample, Math.min(1, progress + 0.1));
              if (e.key === 'ArrowLeft') onSeek(sample, Math.max(0, progress - 0.1));
            }}
            className="flex h-10 flex-1 cursor-pointer items-center gap-1 px-1"
          >
            {bars.map((h, idx) => (
              <span
                key={idx}
                style={{ height: `${Math.max(18, h)}%` }}
                className={`flex-1 rounded-full transition-colors ${
                  idx < activeBars
                    ? 'bg-indigo-600 dark:bg-indigo-400'
                    : 'bg-slate-300 dark:bg-slate-700'
                }`}
              />
            ))}
          </div>

          <span className="shrink-0 font-mono text-xs font-medium text-slate-500 dark:text-slate-400">
            {sample.durationSec.toFixed(2)}s
          </span>
        </div>

        {/* Khmer Transcript */}
        <div className="mt-4 rounded-xl border border-slate-100 bg-[#FAF9F6] p-4 dark:border-slate-800 dark:bg-[#0B1020]">
          {sample.reference && (
            <div className="mb-1 text-[11px] font-semibold text-indigo-700 dark:text-indigo-400">
              {t('samples.modelOutputLabel')}
            </div>
          )}
          <p className="font-khmer select-all text-lg font-medium text-slate-900 sm:text-xl dark:text-slate-100">
            {sample.transcript}
          </p>
          {sample.reference && (
            <div className="mt-2.5 border-t border-slate-200/80 pt-2.5 dark:border-slate-800">
              <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">
                {t('samples.referenceLabel')}
              </div>
              <p className="font-khmer mt-0.5 select-all text-sm text-slate-700 dark:text-slate-300">
                {sample.reference}
              </p>
            </div>
          )}
          <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
            <span className="font-semibold text-slate-600 dark:text-slate-300">
              {t('samples.showMeaning')}:
            </span>{' '}
            {sample.translationEn}
          </p>
        </div>

        {liveResult && (
          <div className="mt-3 rounded-xl border border-indigo-200 bg-indigo-50/70 p-3.5 dark:border-indigo-500/30 dark:bg-indigo-950/50">
            <div className="flex items-center justify-between text-[11px] font-semibold text-indigo-800 dark:text-indigo-300">
              <span className="inline-flex items-center gap-1">
                <Sparkles className="h-3 w-3" />
                {t('samples.liveResultLabel')}
              </span>
              <span className="font-mono">
                {liveResult.took_s}s (RTF {liveResult.rtf})
              </span>
            </div>
            <p className="font-khmer mt-1.5 text-base font-medium text-slate-900 dark:text-white">
              {liveResult.text || '—'}
            </p>
          </div>
        )}
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 dark:border-slate-800">
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 transition hover:border-slate-300 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:bg-slate-700"
        >
          {copied ? (
            <Check className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
          ) : (
            <Copy className="h-3.5 w-3.5" />
          )}
          <span>{copied ? t('samples.copiedBtn') : t('samples.copyBtn')}</span>
        </button>

        {modelReady && (
          <button
            type="button"
            disabled={isRunningLive}
            onClick={() => onRunSample(sample)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-800 disabled:opacity-60 dark:bg-indigo-600 dark:hover:bg-indigo-500"
          >
            <Cpu className="h-3.5 w-3.5" />
            <span>{isRunningLive ? t('samples.runningLiveBtn') : t('samples.runLiveBtn')}</span>
          </button>
        )}
      </div>
    </article>
  );
}

export default function SampleShowcase({ modelReady, runningSampleId, liveResults, onRunSample }) {
  const { t } = useI18n();
  const audioRef = useRef(null);
  const [activeId, setActiveId] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [progressMap, setProgressMap] = useState({});

  useEffect(() => {
    const audio = new Audio();
    audioRef.current = audio;

    const onTimeUpdate = () => {
      if (!audio.duration || !audio.datasetSampleId) return;
      const ratio = audio.currentTime / audio.duration;
      setProgressMap((prev) => ({ ...prev, [audio.datasetSampleId]: ratio }));
    };

    const onEnded = () => {
      setPlaying(false);
      if (audio.datasetSampleId) {
        setProgressMap((prev) => ({ ...prev, [audio.datasetSampleId]: 0 }));
      }
    };

    audio.addEventListener('timeupdate', onTimeUpdate);
    audio.addEventListener('ended', onEnded);

    return () => {
      audio.pause();
      audio.removeEventListener('timeupdate', onTimeUpdate);
      audio.removeEventListener('ended', onEnded);
    };
  }, []);

  const handleTogglePlay = async (sample) => {
    const audio = audioRef.current;
    if (!audio) return;

    const url = resolveAssetUrl(sample.audioPath, import.meta.env.BASE_URL);
    if (activeId === sample.id) {
      if (playing) {
        audio.pause();
        setPlaying(false);
      } else {
        await audio.play();
        setPlaying(true);
      }
      return;
    }

    audio.pause();
    audio.src = url;
    audio.datasetSampleId = sample.id;
    audio.currentTime = 0;
    setActiveId(sample.id);
    setProgressMap((prev) => ({ ...prev, [sample.id]: 0 }));
    await audio.play();
    setPlaying(true);
  };

  const handleSeek = (sample, ratio) => {
    const audio = audioRef.current;
    if (!audio) return;
    if (activeId === sample.id && audio.duration) {
      audio.currentTime = ratio * audio.duration;
      setProgressMap((prev) => ({ ...prev, [sample.id]: ratio }));
    }
  };

  return (
    <section id="demos" className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-20">
      <div className="max-w-2xl">
        <span className="font-mono text-xs font-semibold uppercase tracking-wider text-indigo-700 dark:text-indigo-400">
          {t('samples.eyebrow')}
        </span>
        <h2 className="mt-2 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl dark:text-white">
          {t('samples.title')}
        </h2>
        <p className="mt-3 text-sm text-slate-600 sm:text-base dark:text-slate-300">
          {t('samples.subtitle')}
        </p>
      </div>

      <div className="mt-8 grid grid-cols-1 gap-5 md:grid-cols-2">
        {SAMPLES.map((sample) => (
          <SampleCard
            key={sample.id}
            sample={sample}
            isPlaying={activeId === sample.id && playing}
            progress={progressMap[sample.id] || 0}
            onTogglePlay={handleTogglePlay}
            onSeek={handleSeek}
            modelReady={modelReady}
            isRunningLive={runningSampleId === sample.id}
            liveResult={liveResults[sample.id]}
            onRunSample={onRunSample}
          />
        ))}
      </div>
    </section>
  );
}
