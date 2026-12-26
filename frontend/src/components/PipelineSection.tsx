import React from 'react';
import { PIPELINE_STAGES, PIPELINE_CONFIG } from '../data/projectMetrics';
import { Cpu, Waves, Compass, BellRing } from 'lucide-react';

const stageIcons = [Waves, Cpu, Compass, BellRing];

const DATA_STRUCTURES = [
  {
    name: 'CircularBuffer',
    impl: 'Fixed-capacity np.ndarray + write index',
    role: 'Maintains the rolling 2.0 s stereo window (self._ring) with modulo wraparound.',
  },
  {
    name: 'FrameQueue',
    impl: 'FIFO collections.deque',
    role: 'Transfers incoming 22,050 Hz audio chunks without blocking the live stream.',
  },
  {
    name: 'NumPy Arrays',
    impl: 'np.ndarray (float32 / float64)',
    role: 'Powers Mel/MFCC tensors, RMS slope math, and GCC-PHAT cross-correlation.',
  },
  {
    name: 'Result Dictionaries',
    impl: 'Python dict payloads',
    role: 'Stores per-window confidence, motion, direction, calibration gate, and JSON/CSV logs.',
  },
];

export const PipelineSection: React.FC = () => {
  return (
    <section id="pipeline" className="relative py-24 border-t border-slate-800/60">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="max-w-3xl">
          <p className="text-xs font-mono uppercase tracking-[0.2em] text-cyan-400">
            Acoustic Signal Pipeline
          </p>
          <h2 className="mt-3 text-3xl font-bold tracking-tight text-white sm:text-4xl">
            From raw stereo waveforms to real-time directional warnings
          </h2>
          <p className="mt-4 text-slate-400 leading-relaxed">
            Every{' '}
            <span className="font-mono text-slate-200">
              {PIPELINE_CONFIG.hopSeconds} s
            </span>
            , a{' '}
            <span className="font-mono text-slate-200">
              {PIPELINE_CONFIG.windowSeconds} s
            </span>{' '}
            sliding window at{' '}
            <span className="font-mono text-slate-200">
              {PIPELINE_CONFIG.sampleRateHz.toLocaleString()} Hz
            </span>{' '}
            flows through four deterministic stages.
          </p>
        </div>

        {/* 4-Stage Pipeline Grid */}
        <div className="mt-12 grid gap-6 md:grid-cols-2 lg:grid-cols-4">
          {PIPELINE_STAGES.map((stage, idx) => {
            const Icon = stageIcons[idx];
            return (
              <div
                key={stage.step}
                className="glass-panel group relative rounded-2xl p-6 transition-all duration-300 hover:-translate-y-1 hover:border-cyan-400/40"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold text-cyan-400">
                    STAGE {stage.step}
                  </span>
                  <span className="rounded-full border border-slate-700 bg-slate-900/80 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
                    {stage.badge}
                  </span>
                </div>

                <div className="mt-5 flex h-11 w-11 items-center justify-center rounded-xl bg-cyan-500/10 border border-cyan-400/20 text-cyan-400 group-hover:bg-cyan-500/20 transition-colors">
                  <Icon className="h-5 w-5" />
                </div>

                <h3 className="mt-4 text-lg font-semibold text-white">
                  {stage.title}
                </h3>
                <p className="mt-1 font-mono text-[11px] text-slate-400">
                  {stage.module}
                </p>
                <p className="mt-3 text-sm leading-relaxed text-slate-300">
                  {stage.description}
                </p>
              </div>
            );
          })}
        </div>

        {/* Core Data Structures */}
        <div className="mt-14 glass-panel rounded-2xl p-6 sm:p-8">
          <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
            <div>
              <h3 className="text-lg font-semibold text-white">
                Core Real-Time Data Structures
              </h3>
              <p className="text-sm text-slate-400">
                Explicitly engineered and unit-tested across{' '}
                <span className="font-mono text-slate-300">tests/test_day2.py</span>{' '}
                and <span className="font-mono text-slate-300">tests/test_day3b.py</span>.
              </p>
            </div>
            <span className="inline-flex w-fit items-center rounded-lg border border-cyan-400/30 bg-cyan-500/10 px-3 py-1 font-mono text-xs text-cyan-300">
              CPU-Only · Apple Silicon
            </span>
          </div>

          <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {DATA_STRUCTURES.map((ds) => (
              <div
                key={ds.name}
                className="rounded-xl border border-slate-800 bg-slate-950/60 p-4"
              >
                <p className="font-mono text-sm font-semibold text-white">
                  {ds.name}
                </p>
                <p className="mt-1 font-mono text-[11px] text-cyan-400">
                  {ds.impl}
                </p>
                <p className="mt-2 text-xs leading-relaxed text-slate-400">
                  {ds.role}
                </p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
};
