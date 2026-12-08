'use client';

import React, { useState } from 'react';
import { Zap, Award, ChevronDown, ChevronUp, Sparkles, Sliders } from 'lucide-react';
import { EngineId, JobOptions, VoiceModelInfo } from '@/lib/api';

interface SettingsPanelProps {
  engine: EngineId;
  onEngineChange: (engine: EngineId) => void;
  selectedModelId: string;
  onModelIdChange: (modelId: string) => void;
  availableModels: VoiceModelInfo[];
  options: JobOptions;
  onOptionsChange: (opts: JobOptions) => void;
  consent: boolean;
  onConsentChange: (c: boolean) => void;
  canSubmit: boolean;
  onSubmit: () => void;
}

export default function SettingsPanel({
  engine,
  onEngineChange,
  selectedModelId,
  onModelIdChange,
  availableModels,
  options,
  onOptionsChange,
  consent,
  onConsentChange,
  canSubmit,
  onSubmit,
}: SettingsPanelProps) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-6 shadow-xl relative backdrop-blur-sm">
      {/* Header */}
      <div className="flex items-center justify-between mb-5">
        <div className="flex items-center gap-3">
          <div className="h-8 w-8 rounded-lg bg-indigo-500/10 text-indigo-400 flex items-center justify-center font-bold text-sm border border-indigo-500/20">
            3
          </div>
          <div>
            <h2 className="text-lg font-semibold text-white">AI Engine & Voice Settings</h2>
            <p className="text-xs text-slate-400">Choose between Seed-VC, YingMusic-SVC, or Hybrid DDSP+DiT</p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setIsOpen(!isOpen)}
          className="flex items-center gap-1.5 text-xs text-indigo-400 hover:text-indigo-300 font-medium transition-colors"
        >
          <span>{isOpen ? 'Collapse Options' : 'Customize Audio'}</span>
          {isOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>
      </div>

      {/* Engine Switcher */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-6">
        <button
          type="button"
          onClick={() => onEngineChange('seed-vc')}
          className={`p-4 rounded-xl border text-left transition-all relative ${
            engine === 'seed-vc'
              ? 'border-indigo-500 bg-gradient-to-br from-indigo-950/60 to-slate-900/80 shadow-md ring-1 ring-indigo-500/50'
              : 'border-slate-800 bg-slate-950/40 text-slate-400 hover:border-slate-700'
          }`}
        >
          <div className="flex items-center justify-between mb-2">
            <span className="flex items-center gap-2 font-bold text-sm text-white">
              <Zap className="w-4 h-4 text-amber-400" />
              Seed-VC
            </span>
            <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-amber-500/10 text-amber-400 border border-amber-500/20">
              Fast
            </span>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Zero-shot 44.1 kHz DiT. Great for same-gender or close-range vocal conversion.
          </p>
        </button>

        <button
          type="button"
          onClick={() => onEngineChange('yingmusic')}
          className={`p-4 rounded-xl border text-left transition-all relative ${
            engine === 'yingmusic'
              ? 'border-violet-500 bg-gradient-to-br from-violet-950/60 to-slate-900/80 shadow-md ring-1 ring-violet-500/50'
              : 'border-slate-800 bg-slate-950/40 text-slate-400 hover:border-slate-700'
          }`}
        >
          <div className="flex items-center justify-between mb-2">
            <span className="flex items-center gap-2 font-bold text-sm text-white">
              <Award className="w-4 h-4 text-violet-400" />
              YingMusic-SVC
            </span>
            <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-violet-500/10 text-violet-300 border border-violet-500/20">
              Cross-Gender
            </span>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            Singing-tuned F0-aware timbre model built for cross-gender songs and bleed suppression.
          </p>
        </button>

        <button
          type="button"
          onClick={() => onEngineChange('hybrid-svc')}
          className={`p-4 rounded-xl border text-left transition-all relative ${
            engine === 'hybrid-svc'
              ? 'border-emerald-500 bg-gradient-to-br from-emerald-950/50 to-slate-900/80 shadow-md ring-1 ring-emerald-500/50'
              : 'border-slate-800 bg-slate-950/40 text-slate-400 hover:border-slate-700'
          }`}
        >
          <div className="flex items-center justify-between mb-2">
            <span className="flex items-center gap-2 font-bold text-sm text-white">
              <Sliders className="w-4 h-4 text-emerald-400" />
              Hybrid-SVC
            </span>
            <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
              DDSP + DiT
            </span>
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            DDSP harmonic scaffold + DiT refinement for formant-locked cross-register singing.
          </p>
        </button>
      </div>

      {/* Dynamic Voice Model Selector (Zero-Shot + any available presets from backend) */}
      {availableModels.length > 1 && (
        <div className="mb-6 p-4 rounded-xl bg-slate-950/50 border border-slate-800">
          <label className="block text-xs font-semibold text-slate-200 mb-2">
            Voice Target Source
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {availableModels.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onModelIdChange(m.id)}
                className={`p-3 rounded-lg border text-left transition-all ${
                  selectedModelId === m.id
                    ? 'border-indigo-500 bg-indigo-600/20 text-white'
                    : 'border-slate-800/80 bg-slate-950/60 text-slate-400 hover:border-slate-700'
                }`}
              >
                <p className="font-semibold text-xs text-slate-200">{m.name}</p>
                <p className="text-[10px] text-slate-400 mt-0.5">{m.description}</p>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Accordion Content for Audio Tuning */}
      {isOpen && (
        <div className="space-y-6 pt-2 pb-4 border-b border-slate-800 text-sm">
          {/* Reference Type */}
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-2">Reference Voice Style</label>
            <div className="flex gap-3">
              {([
                { id: 'singing', label: 'Singing Clip' },
                { id: 'speaking', label: 'Speaking Clip (+1.25x F0 est.)' },
              ] as const).map((rt) => (
                <button
                  key={rt.id}
                  type="button"
                  onClick={() => onOptionsChange({ ...options, reference_type: rt.id })}
                  className={`px-3 py-1.5 rounded-lg border text-xs font-medium transition-all ${
                    options.reference_type === rt.id
                      ? 'border-indigo-500 bg-indigo-600 text-white shadow-sm'
                      : 'border-slate-800 bg-slate-950/40 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {rt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Key / Pitch Shift */}
          <div>
            <div className="flex justify-between items-center mb-1.5">
              <label className="text-xs font-medium text-slate-300">
                Key / Pitch Transposition (Semitones)
              </label>
              <span className="text-xs font-mono font-bold text-indigo-400 px-2 py-0.5 rounded bg-indigo-500/10 border border-indigo-500/20">
                {options.semitone_shift === 0
                  ? 'Auto Key-Locked'
                  : options.semitone_shift > 0
                  ? `+${options.semitone_shift} st`
                  : `${options.semitone_shift} st`}
              </span>
            </div>
            <input
              type="range"
              min="-12"
              max="12"
              step="1"
              value={options.semitone_shift}
              onChange={(e) =>
                onOptionsChange({ ...options, semitone_shift: parseInt(e.target.value, 10) })
              }
              className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500"
            />
            <div className="flex justify-between text-[10px] text-slate-500 mt-1">
              <span>-12 (Octave Down)</span>
              <span>0 (Auto Register Match)</span>
              <span>+12 (Octave Up)</span>
            </div>
          </div>

          {/* Seed-VC / Hybrid-SVC Diffusion Options */}
          {(engine === 'seed-vc' || engine === 'hybrid-svc') && (
            <div className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-2">
                  Diffusion Steps (Quality vs. Speed)
                </label>
                <div className="grid grid-cols-3 gap-2">
                  {[
                    { label: 'Fast', steps: 40, desc: '40 steps (minimum)' },
                    { label: 'Balanced', steps: 60, desc: '60 steps (Default)' },
                    { label: 'Studio', steps: 80, desc: '80 steps (High detail)' },
                  ].map((q) => (
                    <button
                      key={q.label}
                      type="button"
                      onClick={() => onOptionsChange({ ...options, diffusion_steps: q.steps })}
                      className={`p-3 rounded-xl border text-left transition-all ${
                        options.diffusion_steps === q.steps
                          ? 'border-indigo-500 bg-indigo-600/15 text-white shadow-sm'
                          : 'border-slate-800 bg-slate-950/40 text-slate-400 hover:border-slate-700'
                      }`}
                    >
                      <p className="font-semibold text-xs text-white">{q.label}</p>
                      <p className="text-[10px] text-slate-400 mt-0.5">{q.desc}</p>
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex justify-between items-center mb-1.5">
                  <label className="text-xs font-medium text-slate-300">
                    Timbre Guidance (CFG Rate)
                  </label>
                  <span className="text-xs font-mono font-bold text-indigo-400 px-2 py-0.5 rounded bg-indigo-500/10 border border-indigo-500/20">
                    {options.inference_cfg_rate.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min="0.1"
                  max="1.5"
                  step="0.05"
                  value={options.inference_cfg_rate}
                  onChange={(e) =>
                    onOptionsChange({ ...options, inference_cfg_rate: parseFloat(e.target.value) })
                  }
                  className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500"
                />
              </div>
            </div>
          )}

          {/* Stem Processing Toggles */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="flex items-center gap-2.5 p-3 rounded-xl bg-slate-950/40 border border-slate-800 cursor-pointer">
              <input
                type="checkbox"
                checked={options.use_karaoke}
                onChange={(e) => onOptionsChange({ ...options, use_karaoke: e.target.checked })}
                className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-indigo-600"
              />
              <div>
                <p className="text-xs font-medium text-slate-200">Keep Backing Harmonies</p>
                <p className="text-[10px] text-slate-400">Separates lead from backing vocals</p>
              </div>
            </label>

            <label className="flex items-center gap-2.5 p-3 rounded-xl bg-slate-950/40 border border-slate-800 cursor-pointer">
              <input
                type="checkbox"
                checked={options.use_dereverb}
                onChange={(e) => onOptionsChange({ ...options, use_dereverb: e.target.checked })}
                className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-indigo-600"
              />
              <div>
                <p className="text-xs font-medium text-slate-200">Pre-Convert De-Reverb</p>
                <p className="text-[10px] text-slate-400">Strips hall echo before AI conversion</p>
              </div>
            </label>
          </div>

          {/* Output Format */}
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-2">Output Format</label>
            <div className="flex gap-3">
              {(['mp3', 'wav'] as const).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  onClick={() => onOptionsChange({ ...options, output_format: fmt })}
                  className={`px-4 py-1.5 rounded-lg border text-xs font-medium uppercase tracking-wider transition-all ${
                    options.output_format === fmt
                      ? 'border-indigo-500 bg-indigo-600 text-white shadow-sm'
                      : 'border-slate-800 bg-slate-950/40 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {fmt}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Mandatory Consent Checkbox */}
      <div className="mt-4 pt-2">
        <label className="flex items-start gap-3 cursor-pointer group">
          <input
            type="checkbox"
            checked={consent}
            onChange={(e) => onConsentChange(e.target.checked)}
            className="mt-0.5 h-4 w-4 rounded border-slate-700 bg-slate-950 text-indigo-600 focus:ring-indigo-500/30"
          />
          <div className="text-xs text-slate-400 group-hover:text-slate-300 transition-colors">
            <span className="font-medium text-slate-200">Legal & Ethics Consent: </span>
            I certify that this voice sample is my own, or I have explicit authorization from the voice owner. I have the legal right to process this audio.
          </div>
        </label>
      </div>

      {/* Submit Button */}
      <div className="mt-6">
        <button
          type="button"
          onClick={onSubmit}
          disabled={!canSubmit}
          className={`w-full py-4 rounded-xl font-semibold text-sm flex items-center justify-center gap-2 transition-all shadow-xl ${
            canSubmit
              ? 'bg-gradient-to-r from-indigo-600 via-indigo-500 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white shadow-indigo-600/25 cursor-pointer scale-[1.01]'
              : 'bg-slate-800 text-slate-500 cursor-not-allowed'
          }`}
        >
          <Sparkles className="w-4 h-4" />
          <span>
            {engine === 'seed-vc'
              ? 'Convert Song with Seed-VC'
              : engine === 'hybrid-svc'
              ? 'Convert Song with Hybrid-SVC (DDSP + DiT)'
              : 'Convert Song with YingMusic-SVC'}
          </span>
        </button>
      </div>
    </div>
  );
}
