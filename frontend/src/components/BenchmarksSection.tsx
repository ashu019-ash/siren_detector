import React from 'react';
import {
  TEST_FOLD_METRICS,
  VALIDATION_COMPARISON,
  SYNTHETIC_BENCHMARKS,
  MODEL_EXPERIMENTS,
} from '../data/projectMetrics';
import { CheckCircle2, Gauge, BarChart3 } from 'lucide-react';

const pct = (val: number) => `${(val * 100).toFixed(2)}%`;

export const BenchmarksSection: React.FC = () => {
  const cm = TEST_FOLD_METRICS.confusionMatrix;

  return (
    <section
      id="benchmarks"
      className="relative py-24 border-t border-slate-800/60 bg-slate-950/40"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <p className="text-xs font-mono uppercase tracking-[0.2em] text-rose-400">
              Verified Evaluation Results
            </p>
            <h2 className="mt-3 text-3xl font-bold tracking-tight text-white sm:text-4xl">
              Grounded in ESC-50 Fold 5 &amp; 1,080 evaluated windows
            </h2>
            <p className="mt-4 text-slate-400">
              All metrics are read directly from{' '}
              <span className="font-mono text-slate-200">reports/metrics.json</span>{' '}
              and{' '}
              <span className="font-mono text-slate-200">
                reports/final_metrics.csv
              </span>
              .
            </p>
          </div>

          <div className="flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-3">
            <Gauge className="h-5 w-5 text-cyan-400" />
            <div>
              <p className="text-xs font-mono text-slate-400">
                Per-window Latency (1,080 windows)
              </p>
              <p className="text-sm font-semibold text-white">
                {SYNTHETIC_BENCHMARKS.latency.meanMs} ms mean ·{' '}
                <span className="text-cyan-400">
                  {SYNTHETIC_BENCHMARKS.latency.p95Ms} ms p95
                </span>
              </p>
            </div>
          </div>
        </div>

        {/* Top KPI Cards */}
        <div className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {[
            { label: 'Test Accuracy', value: pct(TEST_FOLD_METRICS.accuracy), sub: 'ESC-50 Fold 5' },
            { label: 'Siren Recall', value: pct(TEST_FOLD_METRICS.recall), sub: '52 / 56 siren windows' },
            { label: 'F1 Score', value: pct(TEST_FOLD_METRICS.f1), sub: 'Selected keras_nn v1' },
            { label: 'Precision', value: pct(TEST_FOLD_METRICS.precision), sub: '8 false positives' },
            { label: 'False-Alarm Rate', value: pct(TEST_FOLD_METRICS.falseAlarmRate), sub: '216 / 224 true negatives' },
          ].map((kpi) => (
            <div key={kpi.label} className="glass-panel rounded-2xl p-5">
              <p className="text-xs font-mono text-slate-400">{kpi.label}</p>
              <p className="mt-2 text-3xl font-bold tracking-tight text-white">
                {kpi.value}
              </p>
              <p className="mt-1 text-xs text-slate-400">{kpi.sub}</p>
            </div>
          ))}
        </div>

        {/* Confusion Matrix + Synthetic Motion & Direction */}
        <div className="mt-8 grid gap-6 lg:grid-cols-12">
          {/* Confusion Matrix */}
          <div className="glass-panel rounded-2xl p-6 lg:col-span-5">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-semibold text-white">
                Test Fold 5 Confusion Matrix
              </h3>
              <span className="font-mono text-xs text-cyan-400">280 windows</span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              224 real traffic windows vs. 56 real siren windows
            </p>

            <div className="mt-6 grid grid-cols-2 gap-3 text-center">
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4">
                <p className="font-mono text-xs text-emerald-300">True Negative</p>
                <p className="mt-1 text-3xl font-bold text-white">{cm.tn}</p>
                <p className="mt-1 text-[11px] text-slate-400">Traffic → Traffic</p>
              </div>
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4">
                <p className="font-mono text-xs text-amber-300">False Positive</p>
                <p className="mt-1 text-3xl font-bold text-white">{cm.fp}</p>
                <p className="mt-1 text-[11px] text-slate-400">Traffic → Siren</p>
              </div>
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4">
                <p className="font-mono text-xs text-rose-300">False Negative</p>
                <p className="mt-1 text-3xl font-bold text-white">{cm.fn}</p>
                <p className="mt-1 text-[11px] text-slate-400">Siren → Traffic</p>
              </div>
              <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-4">
                <p className="font-mono text-xs text-cyan-300">True Positive</p>
                <p className="mt-1 text-3xl font-bold text-white">{cm.tp}</p>
                <p className="mt-1 text-[11px] text-slate-400">Siren → Siren</p>
              </div>
            </div>
          </div>

          {/* Validation + Synthetic Checks */}
          <div className="glass-panel rounded-2xl p-6 lg:col-span-7 flex flex-col justify-between gap-6">
            <div>
              <div className="flex items-center justify-between">
                <h3 className="text-lg font-semibold text-white">
                  Validation Model Selection
                </h3>
                <BarChart3 className="h-4 w-4 text-slate-400" />
              </div>
              <div className="mt-4 space-y-3">
                {VALIDATION_COMPARISON.map((row) => (
                  <div
                    key={row.model}
                    className={`rounded-xl border p-4 ${
                      row.selected
                        ? 'border-cyan-400/40 bg-cyan-500/10'
                        : 'border-slate-800 bg-slate-900/50'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        {row.selected && (
                          <CheckCircle2 className="h-4 w-4 text-cyan-400" />
                        )}
                        <span className="font-semibold text-white">
                          {row.model}
                        </span>
                      </div>
                      <div className="flex gap-4 font-mono text-xs text-slate-300">
                        <span>Acc {pct(row.accuracy)}</span>
                        <span>Recall {pct(row.recall)}</span>
                        <span>F1 {pct(row.f1)}</span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <p className="font-mono text-xs text-cyan-400">
                  SYNTHETIC MOTION (90 CLIPS)
                </p>
                <p className="mt-1 text-2xl font-bold text-white">
                  {pct(SYNTHETIC_BENCHMARKS.motion.overall)}
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Approaching 100% · Receding 100% · Flat 96.67%
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <p className="font-mono text-xs text-emerald-400">
                  SYNTHETIC DIRECTION (90 CLIPS)
                </p>
                <p className="mt-1 text-2xl font-bold text-white">
                  {pct(SYNTHETIC_BENCHMARKS.direction.overall)}
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Left 100% · Right 100% · Center 100%
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Model Experiments Table */}
        <div className="mt-8 glass-panel overflow-hidden rounded-2xl">
          <div className="border-b border-slate-800/80 px-6 py-4">
            <h3 className="text-base font-semibold text-white">
              Model Experiments (<span className="font-mono text-cyan-400">v1</span> vs{' '}
              <span className="font-mono">v2</span> vs{' '}
              <span className="font-mono">v3</span>)
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-900/60 font-mono text-xs text-slate-400">
                <tr>
                  <th className="px-6 py-3">Experiment</th>
                  <th className="px-4 py-3">Traffic Win.</th>
                  <th className="px-4 py-3">Siren Win.</th>
                  <th className="px-4 py-3">Precision</th>
                  <th className="px-4 py-3">Recall</th>
                  <th className="px-4 py-3">F1</th>
                  <th className="px-4 py-3">FAR</th>
                  <th className="px-6 py-3">Notes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {MODEL_EXPERIMENTS.map((exp, idx) => (
                  <tr
                    key={exp.version}
                    className={idx === 0 ? 'bg-cyan-500/5' : 'hover:bg-slate-900/40'}
                  >
                    <td className="px-6 py-3.5 font-mono font-semibold text-white">
                      {exp.version}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-slate-300">
                      {exp.trafficWindows}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-slate-300">
                      {exp.sirenWindows}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-slate-300">
                      {exp.precision.toFixed(4)}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-cyan-300">
                      {exp.recall.toFixed(4)}
                    </td>
                    <td className="px-4 py-3.5 font-mono font-semibold text-white">
                      {exp.f1.toFixed(4)}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-slate-300">
                      {exp.far.toFixed(4)}
                    </td>
                    <td className="px-6 py-3.5 text-xs text-slate-400">
                      {exp.note}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
};
