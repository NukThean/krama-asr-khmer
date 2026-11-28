import { useEffect, useRef, useState } from 'react';
import Benchmarks from './components/Benchmarks.jsx';
import Footer from './components/Footer.jsx';
import Hero from './components/Hero.jsx';
import LiveStudio from './components/LiveStudio.jsx';
import Navbar from './components/Navbar.jsx';
import Quickstart from './components/Quickstart.jsx';
import SampleShowcase from './components/SampleShowcase.jsx';
import { I18nProvider } from './i18n/I18nContext.jsx';
import { ThemeProvider } from './theme/ThemeContext.jsx';
import { decodeAudioBlob, resampleTo16k } from './lib/audio.js';
import { createKramaEngine, isModelCached, resolveAssetUrl } from './lib/kramaEngine.js';

function KramaWebsite() {
  const engineRef = useRef(null);
  if (!engineRef.current) {
    engineRef.current = createKramaEngine();
  }

  const [modelStatus, setModelStatus] = useState('idle');
  const [modelCached, setModelCached] = useState(false);
  const [progress, setProgress] = useState({ percent: 0, receivedBytes: 0, totalBytes: 0 });
  const [loadError, setLoadError] = useState('');
  const [runningSampleId, setRunningSampleId] = useState(null);
  const [liveResults, setLiveResults] = useState({});

  useEffect(() => {
    isModelCached().then((hit) => setModelCached(hit));
    return () => {
      engineRef.current?.dispose();
    };
  }, []);

  const handleLoadModel = async () => {
    setLoadError('');
    setModelStatus('downloading');
    try {
      const info = await engineRef.current.loadModel((p) => {
        setModelStatus(p.phase === 'initializing' ? 'initializing' : 'downloading');
        setProgress({
          percent: p.percent || 0,
          receivedBytes: p.receivedBytes || 0,
          totalBytes: p.totalBytes || 0,
        });
      });
      setModelCached(Boolean(info?.cached));
      setModelStatus('ready');
    } catch (err) {
      setLoadError(err?.message || 'Failed to load model');
      setModelStatus('error');
    }
  };

  const handleRunSample = async (sample) => {
    if (modelStatus !== 'ready' || runningSampleId) return;
    setRunningSampleId(sample.id);
    try {
      const url = resolveAssetUrl(sample.audioPath, import.meta.env.BASE_URL);
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const { mono, sr } = await decodeAudioBlob(blob);
      const wav16k = await resampleTo16k(mono, sr);
      const result = await engineRef.current.transcribe(wav16k);
      setLiveResults((prev) => ({ ...prev, [sample.id]: result }));
    } catch (err) {
      setLiveResults((prev) => ({
        ...prev,
        [sample.id]: { text: `Error: ${err?.message || 'failed'}`, took_s: 0, rtf: 0 },
      }));
    } finally {
      setRunningSampleId(null);
    }
  };

  return (
    <div className="min-h-screen bg-[#FAF9F6] text-slate-900 transition-colors dark:bg-[#070B14] dark:text-slate-100">
      <Navbar />
      <main>
        <Hero />
        <SampleShowcase
          modelReady={modelStatus === 'ready'}
          runningSampleId={runningSampleId}
          liveResults={liveResults}
          onRunSample={handleRunSample}
        />
        <LiveStudio
          modelStatus={modelStatus}
          modelCached={modelCached}
          progress={progress}
          loadError={loadError}
          onLoadModel={handleLoadModel}
          engineRef={engineRef}
        />
        <Benchmarks />
        <Quickstart />
      </main>
      <Footer />
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <I18nProvider>
        <KramaWebsite />
      </I18nProvider>
    </ThemeProvider>
  );
}
