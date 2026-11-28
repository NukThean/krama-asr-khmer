import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  Copy,
  Download,
  Lock,
  Mic,
  RefreshCw,
  Square,
  Upload,
} from 'lucide-react';
import { useI18n } from '../i18n/I18nContext.jsx';
import {
  computeRmsLevel,
  decodeAudioBlob,
  isSupportedAudioFile,
  pcmToWavBlob,
  resampleTo16k,
  validateAudioDuration,
} from '../lib/audio.js';

export default function LiveStudio({
  modelStatus,
  modelCached,
  progress,
  loadError,
  onLoadModel,
  engineRef,
}) {
  const { t } = useI18n();
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [rmsLevel, setRmsLevel] = useState(0);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [audioUrl, setAudioUrl] = useState('');
  const [outputText, setOutputText] = useState('');
  const [stats, setStats] = useState(null);
  const [studioError, setStudioError] = useState('');
  const [dragOver, setDragOver] = useState(false);
  const [copied, setCopied] = useState(false);

  const fileInputRef = useRef(null);
  const lastWav16kRef = useRef(null);
  const audioUrlRef = useRef('');
  const recRefs = useRef({ stream: null, ctx: null, node: null, chunks: [], timerId: null, t0: 0 });
  const isReady = modelStatus === 'ready';

  useEffect(() => {
    return () => {
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
      const r = recRefs.current;
      clearInterval(r.timerId);
      try {
        r.node?.disconnect();
        r.stream?.getTracks().forEach((tr) => tr.stop());
        r.ctx?.close();
      } catch {
        // ignore cleanup errors
      }
    };
  }, []);

  const setPlaybackBlob = (blob) => {
    if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
    const nextUrl = URL.createObjectURL(blob);
    audioUrlRef.current = nextUrl;
    setAudioUrl(nextUrl);
  };

  const runTranscription = async (wav16k) => {
    lastWav16kRef.current = wav16k;
    const dur = wav16k.length / 16000;
    const validation = validateAudioDuration(dur);
    if (!validation.ok) {
      setStudioError(
        validation.errorKey === 'tooShort' ? t('studio.errTooShort') : t('studio.errTooLong'),
      );
      return;
    }

    setStudioError('');
    setTranscribing(true);
    try {
      const res = await engineRef.current.transcribe(wav16k);
      setOutputText(res.text || '');
      setStats({ took: res.took_s, audio: res.audio_s, rtf: res.rtf });
    } catch (err) {
      setStudioError(err?.message || t('studio.errInferenceFailed'));
    } finally {
      setTranscribing(false);
    }
  };

  const startRecording = async () => {
    if (!isReady) {
      setStudioError(t('studio.errLoadFirst'));
      return;
    }
    setStudioError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const src = ctx.createMediaStreamSource(stream);
      const node = ctx.createScriptProcessor(4096, 1, 1);
      const chunks = [];

      node.onaudioprocess = (ev) => {
        const ch = ev.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(ch));
        setRmsLevel(computeRmsLevel(ch));
      };

      src.connect(node);
      node.connect(ctx.destination);

      const t0 = performance.now();
      const timerId = setInterval(() => {
        setElapsedSec((performance.now() - t0) / 1000);
      }, 100);

      recRefs.current = { stream, ctx, node, chunks, timerId, t0 };
      setElapsedSec(0);
      setRecording(true);
    } catch {
      setStudioError(t('studio.errMicDenied'));
    }
  };

  const stopRecording = async () => {
    const r = recRefs.current;
    setRecording(false);
    setRmsLevel(0);
    clearInterval(r.timerId);
    const sr = r.ctx ? r.ctx.sampleRate : 16000;

    try {
      r.node?.disconnect();
    } catch {
      // ignore
    }
    try {
      r.stream?.getTracks().forEach((tr) => tr.stop());
    } catch {
      // ignore
    }
    try {
      await r.ctx?.close();
    } catch {
      // ignore
    }

    if (!r.chunks.length) {
      setStudioError(t('studio.errNoAudioCaptured'));
      return;
    }

    let totalLen = 0;
    for (const c of r.chunks) totalLen += c.length;
    const pcm = new Float32Array(totalLen);
    let offset = 0;
    for (const c of r.chunks) {
      pcm.set(c, offset);
      offset += c.length;
    }

    const wavBlob = pcmToWavBlob(pcm, sr);
    setPlaybackBlob(wavBlob);
    const wav16k = await resampleTo16k(pcm, sr);
    await runTranscription(wav16k);
  };

  useEffect(() => {
    const onKeyDown = (ev) => {
      const tag = document.activeElement?.tagName;
      if (
        ev.code === 'Space' &&
        tag !== 'INPUT' &&
        tag !== 'TEXTAREA' &&
        tag !== 'BUTTON' &&
        tag !== 'A' &&
        isReady &&
        !transcribing
      ) {
        ev.preventDefault();
        if (recording) stopRecording();
        else startRecording();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  const handleFile = async (file) => {
    if (!file) return;
    if (!isReady) {
      setStudioError(t('studio.errLoadFirst'));
      return;
    }
    if (!isSupportedAudioFile(file)) {
      setStudioError(t('studio.errUnsupportedFile'));
      return;
    }
    setStudioError('');
    setPlaybackBlob(file);
    try {
      const { mono, sr, dur } = await decodeAudioBlob(file);
      const validation = validateAudioDuration(dur);
      if (!validation.ok) {
        setStudioError(
          validation.errorKey === 'tooShort' ? t('studio.errTooShort') : t('studio.errTooLong'),
        );
        return;
      }
      const wav16k = await resampleTo16k(mono, sr);
      await runTranscription(wav16k);
    } catch {
      setStudioError(t('studio.errDecodeFailed'));
    }
  };

  const handleCopy = async () => {
    if (!outputText) return;
    try {
      await navigator.clipboard.writeText(outputText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1200);
    } catch {
      // ignore
    }
  };

  const statusText = (() => {
    if (modelStatus === 'downloading') return t('studio.statusDownloading');
    if (modelStatus === 'initializing') return t('studio.statusInitializing');
    if (modelStatus === 'ready') return t('studio.statusReady');
    if (modelStatus === 'error') return loadError || t('studio.statusError');
    return modelCached ? t('studio.statusCached') : t('studio.statusIdle');
  })();

  const loadButtonText = (() => {
    if (modelStatus === 'downloading' || modelStatus === 'initializing') {
      return t('studio.loadingBtn');
    }
    if (modelStatus === 'ready') return t('studio.loadedBtn');
    if (modelStatus === 'error') return t('studio.retryBtn');
    return modelCached ? t('studio.loadCachedBtn') : t('studio.loadBtn');
  })();

  const downloadedMb = (progress.receivedBytes / 1048576).toFixed(0);
  const totalMb = progress.totalBytes ? (progress.totalBytes / 1048576).toFixed(0) : '350';

  return (
    <section id="studio" className="mx-auto max-w-6xl px-4 py-8 sm:px-6 sm:py-12">
      <div className="overflow-hidden rounded-3xl border border-slate-800 bg-[#0B1020] text-slate-100 shadow-2xl dark:border-indigo-500/30 dark:shadow-[0_0_50px_-12px_rgba(79,70,229,0.28)]">
        {/* Top Header */}
        <div className="border-b border-slate-800/90 px-6 py-6 sm:px-8 sm:py-7">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="max-w-2xl">
              <span className="font-mono text-xs font-semibold uppercase tracking-wider text-indigo-400">
                {t('studio.eyebrow')}
              </span>
              <h2 className="mt-2 text-2xl font-bold tracking-tight text-white sm:text-3xl">
                {t('studio.title')}
              </h2>
              <p className="mt-2 text-sm text-slate-300">{t('studio.subtitle')}</p>
            </div>

            <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-1.5 text-xs font-semibold text-emerald-300">
              <Lock className="h-3.5 w-3.5" />
              <span>{t('studio.privacyBadge')}</span>
            </div>
          </div>

          {/* Model Loader Bar */}
          <div className="mt-6 rounded-2xl border border-slate-800 bg-[#131A2E] p-4 sm:p-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${
                    modelStatus === 'ready'
                      ? 'bg-emerald-400 shadow-[0_0_10px_#34d399]'
                      : modelStatus === 'error'
                        ? 'bg-red-400'
                        : modelStatus === 'downloading' || modelStatus === 'initializing'
                          ? 'animate-pulse bg-amber-400'
                          : 'bg-slate-500'
                  }`}
                />
                <div>
                  <div className="text-sm font-semibold text-white">{statusText}</div>
                  {modelStatus === 'downloading' && (
                    <div className="font-mono text-xs text-slate-400">
                      {progress.percent.toFixed(1)}% · {downloadedMb} / {totalMb} MB
                    </div>
                  )}
                  {modelStatus === 'idle' && !modelCached && (
                    <div className="mt-0.5 text-xs text-slate-400">{t('studio.mobileTip')}</div>
                  )}
                </div>
              </div>

              <button
                type="button"
                disabled={
                  modelStatus === 'downloading' ||
                  modelStatus === 'initializing' ||
                  modelStatus === 'ready'
                }
                onClick={onLoadModel}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition sm:text-sm ${
                  modelStatus === 'ready'
                    ? 'border border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
                    : 'bg-indigo-600 text-white hover:bg-indigo-500 disabled:opacity-60'
                }`}
              >
                {modelStatus === 'ready' ? (
                  <Check className="h-4 w-4" />
                ) : (
                  <Download className="h-4 w-4" />
                )}
                <span>{loadButtonText}</span>
              </button>
            </div>

            {(modelStatus === 'downloading' || modelStatus === 'initializing') && (
              <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-800">
                <div
                  style={{ width: `${Math.max(4, progress.percent)}%` }}
                  className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-red-500 transition-all duration-150"
                />
              </div>
            )}
          </div>
        </div>

        {/* Studio Controls + Output */}
        <div className="grid grid-cols-1 gap-6 p-6 sm:p-8 lg:grid-cols-12">
          {/* Left: Mic & File Upload */}
          <div className="flex flex-col gap-5 lg:col-span-5">
            {/* Mic Box */}
            <div className="rounded-2xl border border-slate-800 bg-[#131A2E] p-5">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white">{t('studio.micTitle')}</h3>
                {recording && (
                  <span className="font-mono text-xs font-semibold text-red-400">
                    ● {elapsedSec.toFixed(1)}s
                  </span>
                )}
              </div>
              <p className="mt-1 text-xs text-slate-400">
                {recording ? t('studio.micRecordingHint') : t('studio.micIdleHint')}
              </p>

              {/* Level Bars */}
              <div className="mt-4 flex h-10 items-center gap-1 rounded-xl bg-slate-900/90 px-3">
                {Array.from({ length: 24 }).map((_, idx) => {
                  const threshold = (idx + 1) / 24;
                  const active = recording && rmsLevel >= threshold * 0.7;
                  return (
                    <span
                      key={idx}
                      style={{
                        height: active ? `${Math.min(100, 30 + rmsLevel * 70)}%` : '22%',
                      }}
                      className={`flex-1 rounded-full transition-all duration-75 ${
                        active ? 'bg-red-500' : 'bg-slate-700'
                      }`}
                    />
                  );
                })}
              </div>

              <button
                type="button"
                disabled={!isReady || transcribing}
                onClick={recording ? stopRecording : startRecording}
                className={`mt-4 flex w-full items-center justify-center gap-2 rounded-xl px-4 py-3 text-sm font-semibold transition ${
                  recording
                    ? 'bg-red-600 text-white hover:bg-red-500'
                    : 'bg-white text-slate-900 hover:bg-slate-100 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500'
                }`}
              >
                {recording ? <Square className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                <span>{recording ? t('studio.stopBtn') : t('studio.recordBtn')}</span>
              </button>
            </div>

            {/* File Drop Box */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const file = e.dataTransfer?.files?.[0];
                if (file) handleFile(file);
              }}
              className={`rounded-2xl border-2 border-dashed p-5 text-center transition ${
                dragOver
                  ? 'border-indigo-400 bg-indigo-500/15'
                  : 'border-slate-700 bg-[#131A2E]/70 hover:border-slate-600'
              }`}
            >
              <Upload className="mx-auto h-6 w-6 text-indigo-400" />
              <div className="mt-2 text-sm font-semibold text-white">
                {dragOver ? t('studio.dropActive') : t('studio.uploadTitle')}
              </div>
              <p className="mt-1 text-xs text-slate-400">{t('studio.uploadSubtitle')}</p>

              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.aac,.opus,.webm"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  if (file) handleFile(file);
                }}
              />
              <button
                type="button"
                disabled={!isReady || transcribing || recording}
                onClick={() => fileInputRef.current?.click()}
                className="mt-4 inline-flex items-center gap-2 rounded-xl border border-slate-600 bg-slate-800 px-4 py-2 text-xs font-semibold text-white transition hover:border-indigo-400 hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {t('studio.uploadBtn')}
              </button>
            </div>
          </div>

          {/* Right: Output Card */}
          <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-[#131A2E] p-5 sm:p-6 lg:col-span-7">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-200">{t('studio.outputTitle')}</h3>
                {transcribing && (
                  <span className="font-mono text-xs text-amber-300">
                    {t('studio.transcribingStatus')}
                  </span>
                )}
              </div>

              {studioError && (
                <div className="mt-4 flex items-start gap-2 rounded-xl border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-200">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
                  <span>{studioError}</span>
                </div>
              )}

              {audioUrl && (
                <div className="mt-4">
                  <audio controls src={audioUrl} className="w-full" />
                </div>
              )}

              <div className="mt-4 min-h-[160px] rounded-xl border border-slate-800 bg-[#0B1020] p-4 sm:p-5">
                {outputText ? (
                  <p className="font-khmer select-all text-xl font-medium text-white sm:text-2xl">
                    {outputText}
                  </p>
                ) : (
                  <p className="text-sm text-slate-400">{t('studio.outputPlaceholder')}</p>
                )}
              </div>
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 pt-4">
              <div className="font-mono text-xs text-slate-400">
                {stats ? t('studio.statsFormat', stats) : ''}
              </div>

              <div className="flex items-center gap-2">
                {lastWav16kRef.current && (
                  <button
                    type="button"
                    disabled={!isReady || transcribing}
                    onClick={() => runTranscription(lastWav16kRef.current)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    <span>{t('studio.rerunBtn')}</span>
                  </button>
                )}
                <button
                  type="button"
                  disabled={!outputText}
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-40"
                >
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  <span>{copied ? t('studio.copiedBtn') : t('studio.copyBtn')}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
