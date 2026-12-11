'use client';

import React, { useState, useEffect } from 'react';
import Header from '@/components/Header';
import SongUploader from '@/components/SongUploader';
import VoiceRecorder from '@/components/VoiceRecorder';
import SettingsPanel from '@/components/SettingsPanel';
import ProgressCard from '@/components/ProgressCard';
import ABPlayer from '@/components/ABPlayer';
import DownloadCard from '@/components/DownloadCard';
import {
  createConversionJob,
  uploadAudioFile,
  startConversion,
  pollJobStatus,
  getAvailableModels,
  EngineId,
  JobOptions,
  JobStatusResponse,
  VoiceModelInfo,
} from '@/lib/api';

export default function Home() {
  const [engine, setEngine] = useState<EngineId>('seed-vc');
  const [selectedModelId, setSelectedModelId] = useState<string>('zero-shot');
  const [availableModels, setAvailableModels] = useState<VoiceModelInfo[]>([]);

  const [selectedSong, setSelectedSong] = useState<File | null>(null);
  const [voiceSample, setVoiceSample] = useState<Blob | File | null>(null);
  const [consent, setConsent] = useState<boolean>(false);
  const [options, setOptions] = useState<JobOptions>({
    semitone_shift: 0,
    diffusion_steps: 60,
    inference_cfg_rate: 0.7,
    output_format: 'mp3',
    use_karaoke: true,
    use_dereverb: false,
    reference_type: 'singing',
  });

  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<JobStatusResponse | null>(null);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const refreshModels = React.useCallback(() => {
    getAvailableModels().then((catalog) => {
      setAvailableModels(catalog.models);
      setSelectedModelId((prev) =>
        catalog.models.some((m) => m.id === prev) ? prev : 'zero-shot'
      );
    });
  }, []);

  useEffect(() => {
    refreshModels();
  }, [refreshModels]);

  // Managed polling lifecycle with cleanup and error bailout
  useEffect(() => {
    if (!isProcessing || !activeJobId) return;

    let cancelled = false;
    let consecutiveFailures = 0;

    const interval = setInterval(async () => {
      try {
        const status = await pollJobStatus(activeJobId);
        if (cancelled) return;
        consecutiveFailures = 0;
        setJobStatus(status);

        if (status.status === 'DONE') {
          clearInterval(interval);
          setIsProcessing(false);
        } else if (status.status === 'FAILED') {
          clearInterval(interval);
          setIsProcessing(false);
          setError(status.error || status.message || 'Conversion failed on GPU.');
        }
      } catch (err) {
        consecutiveFailures += 1;
        console.error('Polling error:', err);
        const msg = err instanceof Error ? err.message : '';
        if (msg.includes('HTTP 404') || consecutiveFailures >= 5) {
          clearInterval(interval);
          if (!cancelled) {
            setIsProcessing(false);
            setError('Lost connection to conversion job. Please check backend status and retry.');
          }
        }
      }
    }, 2500);

    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [isProcessing, activeJobId]);

  const requiresVoiceSample = selectedModelId === 'zero-shot';
  const canSubmit =
    !!selectedSong &&
    consent &&
    !isProcessing &&
    (!requiresVoiceSample || !!voiceSample);

  const handleSubmit = async () => {
    if (!selectedSong || !consent) return;
    if (requiresVoiceSample && !voiceSample) return;

    setError(null);
    setJobStatus(null);
    setIsProcessing(true);

    try {
      const jobRes = await createConversionJob(options, engine, selectedModelId);
      const jId = jobRes.job_id;
      setActiveJobId(jId);

      await uploadAudioFile(jId, 'song', selectedSong, selectedSong.name);

      if (requiresVoiceSample && voiceSample) {
        const ext = voiceSample.type.includes('mp4')
          ? 'm4a'
          : voiceSample.type.includes('ogg')
          ? 'ogg'
          : voiceSample.type.includes('wav')
          ? 'wav'
          : 'webm';
        const sampleFilename = voiceSample instanceof File ? voiceSample.name : `recorded_sample.${ext}`;
        await uploadAudioFile(jId, 'sample', voiceSample, sampleFilename);
      }

      await startConversion(jId, consent);
    } catch (err) {
      console.error('Job submission failed:', err);
      setIsProcessing(false);
      setError(err instanceof Error ? err.message : 'Could not connect to backend server.');
    }
  };

  const resetAll = () => {
    setSelectedSong(null);
    setVoiceSample(null);
    setConsent(false);
    setActiveJobId(null);
    setJobStatus(null);
    setIsProcessing(false);
    setError(null);
  };

  const resolvedEngine = jobStatus?.engine_used || engine;

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100 flex flex-col justify-between">
      <div>
        <Header onBackendOnline={refreshModels} />

        <main className="max-w-4xl mx-auto px-4 py-8 sm:py-12">
          {!isProcessing && jobStatus?.status !== 'DONE' && (
            <div className="text-center mb-10">
              <h2 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-white mb-3">
                Transform Any Song with{' '}
                <span className="bg-clip-text text-transparent bg-gradient-to-r from-indigo-400 via-indigo-200 to-violet-400">
                  Zero-Shot Voice AI
                </span>
              </h2>
              <p className="text-sm sm:text-base text-slate-400 max-w-xl mx-auto">
                {engine === 'seed-vc'
                  ? 'Seed-VC Mode: Fast 44.1 kHz Diffusion Transformer for natural same-gender vocal conversion.'
                  : engine === 'hybrid-svc'
                  ? 'Hybrid-SVC Mode: DDSP harmonic scaffold + DiT refinement for formant-locked singing.'
                  : 'YingMusic-SVC Mode: Singing-tuned cross-gender timbre transfer with stronger leakage suppression.'}
              </p>
            </div>
          )}

          {!isProcessing && jobStatus?.status !== 'DONE' && (
            <div className="space-y-6">
              <SongUploader
                onSongSelected={setSelectedSong}
                selectedSong={selectedSong}
              />

              {requiresVoiceSample ? (
                <VoiceRecorder
                  onSampleReady={setVoiceSample}
                  sampleReady={!!voiceSample}
                />
              ) : (
                <div className="p-5 rounded-2xl bg-violet-950/20 border border-violet-800/30 text-xs text-violet-300 flex items-center justify-between">
                  <div>
                    <p className="font-semibold text-white">Using Preset Vocal Target</p>
                    <p className="text-violet-400 mt-0.5">
                      No recording required. Using preset voice reference from backend storage.
                    </p>
                  </div>
                  <span className="px-3 py-1 rounded-full bg-violet-500/20 text-violet-200 font-medium">
                    Ready
                  </span>
                </div>
              )}

              <SettingsPanel
                engine={engine}
                onEngineChange={setEngine}
                selectedModelId={selectedModelId}
                onModelIdChange={setSelectedModelId}
                availableModels={availableModels}
                options={options}
                onOptionsChange={setOptions}
                consent={consent}
                onConsentChange={setConsent}
                canSubmit={canSubmit}
                onSubmit={handleSubmit}
              />

              {error && (
                <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs text-center">
                  {error}
                </div>
              )}
            </div>
          )}

          {isProcessing && (
            <ProgressCard
              status={jobStatus}
              error={error}
              onRetry={resetAll}
            />
          )}

          {!isProcessing && jobStatus?.status === 'DONE' && jobStatus.outputs && (
            <div>
              <div className="text-center mb-8">
                <span className="text-xs font-semibold px-3 py-1 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  Conversion Complete •{' '}
                  {resolvedEngine === 'yingmusic'
                    ? 'YingMusic-SVC'
                    : resolvedEngine === 'hybrid-svc'
                    ? 'Hybrid-SVC (DDSP + DiT)'
                    : 'Seed-VC 44.1kHz DiT'}
                  {typeof jobStatus.applied_shift === 'number' && jobStatus.applied_shift !== 0
                    ? ` • Shift ${jobStatus.applied_shift > 0 ? `+${jobStatus.applied_shift}` : jobStatus.applied_shift} st`
                    : ''}
                </span>
                <h3 className="text-2xl font-bold text-white mt-2">Listen & Compare</h3>
                <p className="text-xs text-slate-400 mt-1">
                  Seamlessly toggle between the original song and your AI-rendered mix.
                </p>
              </div>

              {jobStatus.warnings && jobStatus.warnings.length > 0 && (
                <div className="mb-6 p-3 rounded-xl bg-amber-500/10 border border-amber-500/20 text-amber-300 text-xs space-y-1">
                  {jobStatus.warnings.map((w, i) => (
                    <p key={i}>{w}</p>
                  ))}
                </div>
              )}

              <ABPlayer
                originalUrl={jobStatus.outputs.original_song_url}
                convertedUrl={jobStatus.outputs.final_mix_url}
                engineUsed={resolvedEngine}
              />

              <DownloadCard
                jobId={jobStatus.job_id}
                finalMixUrl={jobStatus.outputs.final_mix_url}
                vocalsUrl={jobStatus.outputs.vocals_url}
                outputFormat={jobStatus.output_format || options.output_format}
                onReset={resetAll}
              />
            </div>
          )}
        </main>
      </div>

      <footer className="border-t border-slate-900 bg-slate-950/80 py-6 text-center text-xs text-slate-500">
        <p>
          VocalMorph • Seed-VC & YingMusic-SVC • BS-RoFormer / Demucs FT • For research & creative use.
        </p>
      </footer>
    </div>
  );
}
