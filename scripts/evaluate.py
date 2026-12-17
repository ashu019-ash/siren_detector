"""End-to-end evaluation script for Day 4 metrics, clips, synthetic checks, and latency."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    # Ensure `src` and `scripts` imports resolve when invoked directly.
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.synth import SIREN_KINDS, add_noise, generate_siren
from src.config import DATA_DIR, REPORTS_DIR, SEED, SR
from src.pipeline import EmergencyDetector


def load_test_metrics(metrics_path: Path = REPORTS_DIR / "metrics.json") -> dict[str, Any]:
    """Load window-level test metrics from reports/metrics.json."""
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def evaluate_my_clips(detector: EmergencyDetector, clips_dir: Path = DATA_DIR / "my_clips") -> list[dict[str, Any]]:
    """Evaluate every WAV in data/my_clips/ against its siren_ or traffic_ prefix."""
    if not clips_dir.exists():
        return []
    rows: list[dict[str, Any]] = []
    for wav in sorted(p for p in clips_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"):
        results = list(detector.process_stream(wav))
        n_win, n_siren = len(results), sum(1 for r in results if r["label"] == "siren")
        mean_conf = float(np.mean([r["confidence"] for r in results])) if n_win else 0.0
        last = results[-1] if n_win else {"motion": "unknown", "side": "center"}
        lower = wav.name.lower()
        prefix = "siren" if lower.startswith("siren_") else ("traffic" if lower.startswith("traffic_") else "unknown")
        # Siren passes when >= half of windows are siren; traffic passes when < half are siren.
        ok = n_win > 0 and ((n_siren * 2 >= n_win) if prefix == "siren" else (n_siren * 2 < n_win))
        rows.append({
            "filename": wav.name, "prefix": prefix, "windows": n_win, "siren_windows": n_siren,
            "traffic_windows": n_win - n_siren, "mean_confidence": round(mean_conf, 4),
            "motion": str(last["motion"]), "side": str(last["side"]), "warning": any(bool(r["warning"]) for r in results),
            "passed": "N/A" if prefix == "unknown" else ("PASS" if ok else "FAIL"),
            "latencies_ms": [float(r["latency_ms"]) for r in results],
        })
    return rows


def _make_motion_clip(rng: np.random.Generator, expected: str, duration_s: float = 6.0) -> np.ndarray:
    """Generate a stereo siren-in-noise clip with approaching, receding, or flat envelope."""
    siren = generate_siren(duration=duration_s, sr=SR, kind=str(SIREN_KINDS[int(rng.integers(0, 3))]), rng=rng)
    env = np.linspace(0.15, 1.0, siren.size, dtype=np.float32) if expected == "approaching" else (
        np.linspace(1.0, 0.15, siren.size, dtype=np.float32) if expected == "receding" else np.full(siren.size, 0.5, dtype=np.float32))
    snr_db, ramped = float(rng.uniform(6.0, 14.0)), siren * env
    return np.vstack([add_noise(ramped, snr_db, rng=rng), add_noise(ramped, snr_db, rng=rng)]).astype(np.float32)


def _make_direction_clip(rng: np.random.Generator, expected: str, duration_s: float = 3.0) -> np.ndarray:
    """Generate a stereo siren-in-noise clip panned left, right, or centered."""
    siren = generate_siren(duration=duration_s, sr=SR, kind=str(SIREN_KINDS[int(rng.integers(0, 3))]), rng=rng)
    delay = max(1, int(round(float(rng.uniform(0.0003, 0.0006)) * SR)))
    hi, lo = float(rng.uniform(0.8, 1.0)), float(rng.uniform(0.25, 0.4))
    l_sig, r_sig = ((hi * siren, np.pad(lo * siren[:-delay], (delay, 0))) if expected == "left"
                    else (np.pad(lo * siren[:-delay], (delay, 0)), hi * siren) if expected == "right" else (0.6 * siren, 0.6 * siren))
    snr_db = float(rng.uniform(8.0, 15.0))
    return np.vstack([add_noise(l_sig, snr_db, rng=rng), add_noise(r_sig, snr_db, rng=rng)]).astype(np.float32)


def _run_synth_group(detector: EmergencyDetector, rng: np.random.Generator, per_class: int, targets: list[tuple[str, str]], builder: Any, key: str, prefix: str) -> tuple[dict[str, float], list[float]]:
    """Evaluate one synthetic group (motion or direction) and collect per-window latencies."""
    stats: dict[str, float] = {}; latencies: list[float] = []; hits_total = 0
    for name, expected in targets:
        hits = 0
        for _ in range(per_class):
            results = list(detector.process_stream(builder(rng, name)))
            latencies.extend(float(r["latency_ms"]) for r in results)
            if results and results[-1][key] == expected: hits += 1
        hits_total += hits; stats[f"{prefix}_{name}_acc"] = hits / float(per_class)
    total = per_class * len(targets)
    stats[f"{prefix}_total"], stats[f"{prefix}_accuracy"] = float(total), hits_total / float(total)
    return stats, latencies


def evaluate_synthetic(detector: EmergencyDetector, seed: int = SEED, per_class: int = 30) -> tuple[dict[str, float], list[float]]:
    """Run synthetic motion (approaching/receding/flat) and direction (left/right/center) checks."""
    rng = np.random.default_rng(seed)
    m_stats, m_lat = _run_synth_group(detector, rng, per_class, [("approaching", "approaching"), ("receding", "receding"), ("flat", "unknown")], _make_motion_clip, "motion", "motion")
    d_stats, d_lat = _run_synth_group(detector, rng, per_class, [("left", "left"), ("right", "right"), ("center", "center")], _make_direction_clip, "side", "direction")
    return {**m_stats, **d_stats}, m_lat + d_lat


def write_reports(
    metrics: dict[str, Any], clip_rows: list[dict[str, Any]],
    synth_stats: dict[str, float], latencies: list[float], reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path]:
    """Save reports/final_metrics.csv and reports/clip_results.csv."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    clip_csv, final_csv = reports_dir / "clip_results.csv", reports_dir / "final_metrics.csv"
    clip_fields = ["filename", "prefix", "windows", "siren_windows", "traffic_windows", "mean_confidence", "motion", "side", "warning", "passed"]
    with clip_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=clip_fields); w.writeheader()
        for row in clip_rows: w.writerow({k: row[k] for k in clip_fields})
    t, cm = metrics["test"], metrics["test"]["confusion_matrix"]
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0
    final_rows = [
        ("test_fold", "selected_model", metrics["selected_model"]),
        *[( "test_fold", k, f"{t[k]:.4f}" ) for k in ("accuracy", "precision", "recall", "f1", "false_alarm_rate")],
        ("test_fold", "traffic_windows", t["counts_per_class"]["traffic"]), ("test_fold", "siren_windows", t["counts_per_class"]["siren"]),
        ("test_fold", "confusion_tn", cm[0][0]), ("test_fold", "confusion_fp", cm[0][1]),
        ("test_fold", "confusion_fn", cm[1][0]), ("test_fold", "confusion_tp", cm[1][1]),
        ("my_clips", "clips_total", len(clip_rows)), ("my_clips", "clips_passed", sum(1 for r in clip_rows if r["passed"] == "PASS")),
        ("synthetic_motion", "clips_total", int(synth_stats["motion_total"])),
        *[( "synthetic_motion", f"{m}_acc" if m != "accuracy" else m, f"{synth_stats[f'motion_{m}' if m == 'accuracy' else f'motion_{m}_acc']:.4f}" ) for m in ("accuracy", "approaching", "receding", "flat")],
        ("synthetic_direction", "clips_total", int(synth_stats["direction_total"])),
        *[( "synthetic_direction", f"{d}_acc" if d != "accuracy" else d, f"{synth_stats[f'direction_{d}' if d == 'accuracy' else f'direction_{d}_acc']:.4f}" ) for d in ("accuracy", "left", "right", "center")],
        ("latency", "windows_evaluated", len(latencies)), ("latency", "mean_ms", f"{mean_lat:.2f}"), ("latency", "p95_ms", f"{p95_lat:.2f}"),
    ]
    with final_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["section", "metric", "value"]); w.writerows(final_rows)
    return final_csv, clip_csv


def main() -> int:
    """Run all evaluation checks, print summary tables, and write CSV reports."""
    metrics = load_test_metrics(); t = metrics["test"]
    print(f"Test fold ({metrics['selected_model']}): acc={t['accuracy']:.4f}, prec={t['precision']:.4f}, rec={t['recall']:.4f}, f1={t['f1']:.4f}, far={t['false_alarm_rate']:.4f}, cm={t['confusion_matrix']}")
    detector = EmergencyDetector(); clip_rows = evaluate_my_clips(detector)
    if not clip_rows: print("data/my_clips/: 0 WAV files found (skipping clip evaluation).")
    for r in clip_rows:
        print(f"{r['filename']}: siren={r['siren_windows']}, traffic={r['traffic_windows']}, mean_conf={r['mean_confidence']:.4f}, motion={r['motion']}, side={r['side']}, warning={r['warning']}, result={r['passed']}")
    synth_stats, latencies = evaluate_synthetic(detector, seed=SEED, per_class=30)
    for r in clip_rows: latencies.extend(r["latencies_ms"])
    mean_lat = float(np.mean(latencies)) if latencies else 0.0; p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0
    print(f"Synthetic motion (n={int(synth_stats['motion_total'])}): acc={synth_stats['motion_accuracy']:.4f} (approaching={synth_stats['motion_approaching_acc']:.4f}, receding={synth_stats['motion_receding_acc']:.4f}, flat={synth_stats['motion_flat_acc']:.4f})")
    print(f"Synthetic direction (n={int(synth_stats['direction_total'])}): acc={synth_stats['direction_accuracy']:.4f} (left={synth_stats['direction_left_acc']:.4f}, right={synth_stats['direction_right_acc']:.4f}, center={synth_stats['direction_center_acc']:.4f})")
    print(f"Latency ({len(latencies)} windows): mean={mean_lat:.2f} ms, p95={p95_lat:.2f} ms")
    final_csv, clip_csv = write_reports(metrics, clip_rows, synth_stats, latencies)
    print(f"Saved: {final_csv} and {clip_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
