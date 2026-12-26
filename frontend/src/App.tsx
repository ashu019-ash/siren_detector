import { useState } from 'react';
import { Navbar } from './components/Navbar';
import { AcousticRadarScene } from './components/AcousticRadarScene';
import { PipelineSection } from './components/PipelineSection';
import { BenchmarksSection } from './components/BenchmarksSection';
import { Footer } from './components/Footer';
import {
  type DirectionMode,
  type MotionMode,
  PIPELINE_CONFIG,
} from './data/projectMetrics';
import {
  AlertOctagon,
  ArrowDownRight,
  Compass,
  MoveHorizontal,
  Radio,
  Volume2,
} from 'lucide-react';

export function App() {
  const [direction, setDirection] = useState<DirectionMode>('left');
  const [motion, setMotion] = useState<MotionMode>('approaching');

  const isWarning = motion === 'approaching';
  const simulatedSlope =
    motion === 'approaching' ? '+2.4 dB/s' : motion === 'receding' ? '-2.1 dB/s' : '+0.1 dB/s';
  const simulatedIld =
    direction === 'left' ? '+6.8 dB (L > R)' : direction === 'right' ? '-6.8 dB (R > L)' : '0.0 dB (L = R)';
  const simulatedConf = motion === 'approaching' ? '0.94' : motion === 'receding' ? '0.88' : '0.85';

  return (
    <div id="top" className="min-h-screen bg-[#06080D] text-slate-100">
      <Navbar />

      {/* Hero + Interactive 3D Acoustic Radar */}
      <section id="radar" className="relative overflow-hidden acoustic-grid">
        {/* Ambient radial glow */}
        <div className="pointer-events-none absolute -top-32 left-1/2 h-[480px] w-[820px] -translate-x-1/2 rounded-full bg-cyan-500/10 blur-[140px]" />

        <div className="mx-auto max-w-7xl px-4 pb-20 pt-10 sm:px-6 lg:px-8 lg:pt-14">
          <div className="grid items-center gap-10 lg:grid-cols-12">
            {/* Left Copy & Telemetry Controls */}
            <div className="lg:col-span-5 space-y-6">
              <div className="inline-flex items-center gap-2 rounded-full border border-rose-500/30 bg-rose-500/10 px-3.5 py-1 text-xs font-mono text-rose-300">
                <span className="h-2 w-2 rounded-full bg-rose-500 animate-ping" />
                <span>Real-Time Acoustic Early Warning</span>
              </div>

              <h1 className="text-4xl font-extrabold tracking-tight text-white sm:text-5xl leading-[1.08]">
                Hear approaching sirens{' '}
                <span className="bg-gradient-to-r from-cyan-400 via-sky-300 to-rose-400 bg-clip-text text-transparent">
                  before you see them.
                </span>
              </h1>

              <p className="text-base leading-relaxed text-slate-300">
                CPU-only acoustic detection, radial Doppler motion tracking (
                <span className="font-mono text-white">approaching</span> /{' '}
                <span className="font-mono text-white">receding</span>), and stereo
                lateral localization (<span className="font-mono text-white">left</span> /{' '}
                <span className="font-mono text-white">right</span> /{' '}
                <span className="font-mono text-white">center</span>) in noisy urban traffic.
              </p>

              {/* Interactive 3D Simulator Controls */}
              <div className="glass-panel rounded-2xl p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono uppercase tracking-wider text-cyan-400">
                    Interactive 3D Radar Controls
                  </span>
                  <span className="text-[11px] font-mono text-slate-400">
                    Drag 3D scene to orbit
                  </span>
                </div>

                {/* Direction Selector */}
                <div>
                  <label className="flex items-center gap-1.5 text-xs font-medium text-slate-300 mb-2">
                    <Compass className="h-3.5 w-3.5 text-cyan-400" />
                    Stereo Lateral Direction (ILD + GCC-PHAT)
                  </label>
                  <div className="grid grid-cols-3 gap-2">
                    {(['left', 'center', 'right'] as DirectionMode[]).map((dir) => (
                      <button
                        key={dir}
                        type="button"
                        onClick={() => setDirection(dir)}
                        className={`rounded-lg py-2 text-xs font-mono uppercase transition-all ${
                          direction === dir
                            ? 'bg-cyan-400 text-slate-950 font-semibold shadow-[0_0_16px_rgba(0,229,255,0.35)]'
                            : 'border border-slate-700 bg-slate-900/70 text-slate-300 hover:border-slate-500'
                        }`}
                      >
                        {dir}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Motion Selector */}
                <div>
                  <label className="flex items-center gap-1.5 text-xs font-medium text-slate-300 mb-2">
                    <MoveHorizontal className="h-3.5 w-3.5 text-rose-400" />
                    Radial Motion (RMS Slope Threshold ±{PIPELINE_CONFIG.motionThresholdDbPerS} dB/s)
                  </label>
                  <div className="grid grid-cols-3 gap-2">
                    {(['approaching', 'flat', 'receding'] as MotionMode[]).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setMotion(m)}
                        className={`rounded-lg py-2 text-xs font-mono uppercase transition-all ${
                          motion === m
                            ? m === 'approaching'
                              ? 'bg-rose-500 text-white font-semibold shadow-[0_0_16px_rgba(255,59,78,0.45)]'
                              : 'bg-sky-400 text-slate-950 font-semibold'
                            : 'border border-slate-700 bg-slate-900/70 text-slate-300 hover:border-slate-500'
                        }`}
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Live Warning Banner */}
                <div
                  className={`flex items-center justify-between rounded-xl border px-4 py-3 transition-colors ${
                    isWarning
                      ? 'border-rose-500/50 bg-rose-500/15 text-rose-200'
                      : 'border-slate-700 bg-slate-900/70 text-slate-300'
                  }`}
                >
                  <div className="flex items-center gap-2.5">
                    {isWarning ? (
                      <AlertOctagon className="h-5 w-5 text-rose-400 animate-pulse" />
                    ) : (
                      <Radio className="h-5 w-5 text-cyan-400" />
                    )}
                    <div>
                      <p className="text-xs font-mono font-semibold uppercase">
                        {isWarning
                          ? `WARNING: SIREN APPROACHING (${direction.toUpperCase()})`
                          : `MONITORING: SIREN ${motion.toUpperCase()} (${direction.toUpperCase()})`}
                      </p>
                      <p className="text-[11px] text-slate-400 font-mono">
                        Conf {simulatedConf} · RMS Slope {simulatedSlope} · ILD {simulatedIld}
                      </p>
                    </div>
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-4 pt-1">
                <a
                  href="#benchmarks"
                  className="inline-flex items-center gap-2 rounded-xl bg-white px-5 py-3 text-sm font-semibold text-slate-950 hover:bg-slate-200 transition-colors"
                >
                  Explore Benchmarks
                  <ArrowDownRight className="h-4 w-4" />
                </a>
                <a
                  href="#pipeline"
                  className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/60 px-5 py-3 text-sm font-medium text-slate-200 hover:border-cyan-400/50 transition-colors"
                >
                  <Volume2 className="h-4 w-4 text-cyan-400" />
                  Inspect Pipeline
                </a>
              </div>
            </div>

            {/* Right 3D Canvas Viewport */}
            <div className="lg:col-span-7">
              <div className="glass-panel relative h-[440px] sm:h-[520px] w-full overflow-hidden rounded-3xl border border-cyan-400/20 shadow-[0_0_60px_rgba(0,229,255,0.08)]">
                {/* HUD Overlay Top */}
                <div className="pointer-events-none absolute left-4 right-4 top-4 z-10 flex flex-wrap items-center justify-between gap-2">
                  <div className="rounded-lg border border-slate-700/80 bg-[#06080D]/80 px-3 py-1.5 font-mono text-[11px] text-slate-300 backdrop-blur-md">
                    SR {PIPELINE_CONFIG.sampleRateHz} Hz · WIN {PIPELINE_CONFIG.windowSeconds}s · HOP{' '}
                    {PIPELINE_CONFIG.hopSeconds}s
                  </div>
                  <div
                    className={`rounded-lg border px-3 py-1.5 font-mono text-[11px] backdrop-blur-md ${
                      isWarning
                        ? 'border-rose-500/50 bg-rose-950/70 text-rose-200'
                        : 'border-cyan-500/40 bg-slate-950/75 text-cyan-300'
                    }`}
                  >
                    GATE {PIPELINE_CONFIG.ambientGateDbfs} dBFS · {direction.toUpperCase()}
                  </div>
                </div>

                {/* Three.js 3D Scene */}
                <AcousticRadarScene
                  direction={direction}
                  motion={motion}
                  isWarning={isWarning}
                />

                {/* HUD Overlay Bottom */}
                <div className="pointer-events-none absolute bottom-4 left-4 right-4 z-10 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-slate-400">
                  <span>EGO STEREO ARRAY (L / R)</span>
                  <span className="rounded-md border border-slate-700/70 bg-[#06080D]/75 px-2.5 py-1 text-cyan-300/90 backdrop-blur-md">
                    PBR · PCFSoftShadow · HDRI IBL · Planar Reflector · Fog · Particles · ACES Bloom
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <PipelineSection />
      <BenchmarksSection />
      <Footer />
    </div>
  );
}

export default App;
