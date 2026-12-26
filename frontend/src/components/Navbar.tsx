import React from 'react';
import { Radio, Activity, ShieldAlert } from 'lucide-react';

export const Navbar: React.FC = () => {
  return (
    <header className="sticky top-0 z-50 border-b border-slate-800/70 bg-[#06080D]/80 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6 lg:px-8">
        <a href="#top" className="flex items-center gap-3 group">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-rose-500/20 to-cyan-500/20 border border-cyan-400/30 shadow-[0_0_20px_rgba(0,229,255,0.18)]">
            <Radio className="h-5 w-5 text-cyan-400 group-hover:scale-110 transition-transform" />
          </div>
          <div>
            <span className="text-sm font-bold tracking-tight text-white sm:text-base">
              SirenPulse <span className="text-cyan-400">3D</span>
            </span>
            <p className="hidden text-[11px] font-mono text-slate-400 sm:block">
              Emergency Vehicle Acoustic Detector
            </p>
          </div>
        </a>

        <nav className="hidden items-center gap-7 text-sm font-medium text-slate-300 md:flex">
          <a href="#radar" className="hover:text-cyan-400 transition-colors">
            3D Radar
          </a>
          <a href="#pipeline" className="hover:text-cyan-400 transition-colors">
            Pipeline
          </a>
          <a href="#benchmarks" className="hover:text-cyan-400 transition-colors">
            Benchmarks
          </a>
          <a href="#stack" className="hover:text-cyan-400 transition-colors">
            Architecture
          </a>
        </nav>

        <div className="flex items-center gap-3">
          <div className="hidden items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-mono text-emerald-300 sm:flex">
            <Activity className="h-3.5 w-3.5 animate-pulse" />
            <span>keras_nn v1 · 25.82 ms</span>
          </div>
          <a
            href="#radar"
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3.5 py-2 text-xs font-semibold text-slate-950 shadow-[0_0_20px_rgba(0,229,255,0.3)] hover:bg-cyan-300 transition-colors"
          >
            <ShieldAlert className="h-3.5 w-3.5" />
            Live 3D Sim
          </a>
        </div>
      </div>
    </header>
  );
};
