import React from 'react';
import { Terminal, AlertTriangle, Layers } from 'lucide-react';

const FRONTEND_STACK = [
  'HTML5',
  'CSS3',
  'TypeScript',
  'React 18',
  'Tailwind CSS',
  'Vite',
  'Three.js',
];

const BACKEND_STACK = [
  'Python 3',
  'TensorFlow / Keras (CPU)',
  'scikit-learn',
  'Librosa',
  'SciPy',
  'NumPy',
  'Streamlit',
  'pytest',
];

export const Footer: React.FC = () => {
  return (
    <footer id="stack" className="border-t border-slate-800/70 bg-[#05070B] py-20">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="grid gap-10 lg:grid-cols-3">
          {/* Tech Stack */}
          <div className="glass-panel rounded-2xl p-6">
            <div className="flex items-center gap-2 text-cyan-400">
              <Layers className="h-4 w-4" />
              <h3 className="text-sm font-semibold uppercase tracking-wider">
                Tech Stack
              </h3>
            </div>
            <p className="mt-3 text-xs font-mono text-slate-400">
              3D Landing UI/UX
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {FRONTEND_STACK.map((item) => (
                <span
                  key={item}
                  className="rounded-md border border-cyan-400/25 bg-cyan-500/10 px-2.5 py-1 font-mono text-xs text-cyan-200"
                >
                  {item}
                </span>
              ))}
            </div>
            <p className="mt-5 text-xs font-mono text-slate-400">
              Acoustic ML Backend
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {BACKEND_STACK.map((item) => (
                <span
                  key={item}
                  className="rounded-md border border-slate-700 bg-slate-900/80 px-2.5 py-1 font-mono text-xs text-slate-300"
                >
                  {item}
                </span>
              ))}
            </div>
          </div>

          {/* CLI Runbook */}
          <div className="glass-panel rounded-2xl p-6">
            <div className="flex items-center gap-2 text-emerald-400">
              <Terminal className="h-4 w-4" />
              <h3 className="text-sm font-semibold uppercase tracking-wider">
                Run Commands
              </h3>
            </div>
            <div className="mt-4 space-y-3 font-mono text-xs">
              <div className="rounded-lg bg-slate-950/90 p-3 border border-slate-800">
                <p className="text-slate-500"># Run test suite</p>
                <p className="text-slate-200 mt-1">./.venv/bin/pytest tests</p>
              </div>
              <div className="rounded-lg bg-slate-950/90 p-3 border border-slate-800">
                <p className="text-slate-500"># Launch Streamlit dashboard</p>
                <p className="text-slate-200 mt-1">
                  ./.venv/bin/streamlit run app/streamlit_app.py
                </p>
              </div>
              <div className="rounded-lg bg-slate-950/90 p-3 border border-slate-800">
                <p className="text-slate-500"># Calibrate &amp; live mic monitor</p>
                <p className="text-slate-200 mt-1">
                  python scripts/live_mic.py --calibrate
                </p>
              </div>
            </div>
          </div>

          {/* Known Limitations */}
          <div className="glass-panel rounded-2xl p-6">
            <div className="flex items-center gap-2 text-amber-400">
              <AlertTriangle className="h-4 w-4" />
              <h3 className="text-sm font-semibold uppercase tracking-wider">
                Known Limitations
              </h3>
            </div>
            <ul className="mt-4 space-y-2.5 text-xs leading-relaxed text-slate-300">
              <li>
                • Coarse <span className="font-mono text-white">left / right / center</span>{' '}
                localization only (not a 360° compass bearing).
              </li>
              <li>
                • Mono laptop microphones provide 1 channel, so live monitoring always
                reports <span className="font-mono text-white">center</span>.
              </li>
              <li>
                • Clips shorter than <span className="font-mono text-white">3.5 s</span>{' '}
                cannot accumulate 4 windows to report approaching or trigger a warning.
              </li>
              <li>
                • Ambient gate (<span className="font-mono text-white">-44.35 dBFS</span>)
                is room-specific and requires recalibration when changing environments.
              </li>
            </ul>
          </div>
        </div>

        <div className="mt-12 flex flex-col items-center justify-between gap-4 border-t border-slate-800/60 pt-8 text-xs text-slate-500 sm:flex-row">
          <p>
            Emergency Vehicle Siren Detector · Built with React, TypeScript, Tailwind CSS, Vite &amp; Three.js
          </p>
          <p className="font-mono">siren-detector · ESC-50 Fold 5</p>
        </div>
      </div>
    </footer>
  );
};
