"""Streamlit dashboard for acoustic emergency vehicle siren detection."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    # Ensure `src`, `scripts`, and `app` resolve when launched via `streamlit run`.
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import (
    HOW_IT_WORKS_MD, IDLE_RESULT, decode_audio_bytes, inject_custom_css, plot_clip_analysis, plot_live_history,
    read_selected_model, render_header, render_hero_card, render_indicators, stereo_to_wav_bytes, summarize_clip_batch,
)
from scripts.live_mic import save_calibration_from_audio
from scripts.synth import add_noise, generate_siren
from src.buffers import FrameQueue
from src.config import HOP_S, MODELS_DIR, REPORTS_DIR, SEED, SR, WARN_CONF, WINDOW_S
from src.pipeline import EmergencyDetector, load_gate_db

AUDIO_EXTS = ["wav", "mp3", "flac", "ogg"]


@st.cache_resource
def get_detector() -> EmergencyDetector:
    """Cache the EmergencyDetector so the selected model loads once per server."""
    return EmergencyDetector()


def build_sample_clip(sr: int = SR, duration_s: float = 6.0) -> np.ndarray:
    """Synthesize a stereo approaching siren in traffic noise for quick testing."""
    rng = np.random.default_rng(SEED)
    siren = generate_siren(duration=duration_s, sr=sr, kind="wail", base_hz=850.0, rng=rng)
    ramped = siren * np.linspace(0.15, 1.0, siren.size, dtype=np.float32)
    delay = max(1, int(round(0.0004 * sr)))
    left = add_noise(0.9 * ramped, snr_db=6.0, rng=rng)
    right = add_noise(np.pad(0.35 * ramped[:-delay], (delay, 0)), snr_db=6.0, rng=rng)
    return np.vstack([left, right]).astype(np.float32)


def _stop_live_stream() -> None:
    """Stop and close any active sounddevice InputStream cleanly."""
    stream = st.session_state.pop("live_stream", None)
    if stream is not None:
        try: stream.stop(); stream.close()
        except Exception: pass
    st.session_state["live_running"] = False


def _open_audio_input() -> tuple[Any, int] | tuple[None, int]:
    """Validate sounddevice and the default input device channel count."""
    try:
        import sounddevice as sd
        dev = sd.query_devices(kind="input")
        max_in = int(dev.get("max_input_channels", 0))
        if max_in < 1: st.error(f"Input device '{dev.get('name', 'unknown')}' has no input channels."); return None, 0
        return sd, (2 if max_in >= 2 else 1)
    except Exception as exc: st.error(f"Microphone unavailable or permission denied: {exc}"); return None, 0


def _drain_live_queue(detector: EmergencyDetector, warn_conf: float) -> None:
    """Process queued microphone chunks and append latest detections and warnings."""
    q: FrameQueue | None = st.session_state.get("live_queue")
    while q is not None and not q.empty():
        res = detector.process_chunk(q.get(), warn_conf=warn_conf)
        if res is not None:
            st.session_state["live_latest"] = res
            st.session_state["live_history"].append({"t": res["t"], "confidence": res["confidence"], "level_db": res["level_db"]})
            if res["warning"]:
                st.session_state["live_warnings"].appendleft({
                    "timestamp": datetime.now().strftime("%H:%M:%S"), "stream_s": res["t"],
                    "side": res["side"].upper(), "confidence": round(float(res["confidence"]), 3), "level_db": round(float(res["level_db"]), 1),
                })


def _tab_live_monitor(detector: EmergencyDetector, warn_conf: float) -> None:
    """Render Live Monitor: calibration, start/stop stream, cards, 30 s chart, warning log."""
    b1, b2, b3 = st.columns(3)
    if b1.button("Calibrate (10 s)", key="live_cal", width="stretch", help="Record 10 s of ambient room noise to set the RMS gate (median + 8 dB)."):
        _stop_live_stream(); sd, ch = _open_audio_input()
        if sd is not None:
            try:
                with st.spinner("Recording 10 s ambient noise for calibration..."):
                    rec = sd.rec(int(round(10.0 * SR)), samplerate=SR, channels=ch, dtype="float32"); sd.wait()
                cal = save_calibration_from_audio(rec, sr=SR)
                st.success(f"Calibrated gate: {cal['gate_db']:.1f} dBFS (median {cal['ambient_median_db']:.1f} + 8 dB)")
            except Exception as exc: st.error(f"Calibration failed: {exc}")
    if b2.button("Start", key="live_start", type="primary", width="stretch", help="Start continuous microphone capture and 0.5 s hop detection."):
        _stop_live_stream(); sd, ch = _open_audio_input()
        if sd is not None:
            try:
                q = FrameQueue()
                stream = sd.InputStream(samplerate=SR, channels=ch, dtype="float32", blocksize=max(1, int(round(HOP_S * SR))),
                                        callback=lambda indata, frames, ti, st_: q.put(np.array(indata, dtype=np.float32, copy=True)))
                stream.start(); detector.reset()
                st.session_state.update({"live_stream": stream, "live_queue": q, "live_latest": None,
                                         "live_history": deque(maxlen=60), "live_warnings": deque(maxlen=10), "live_running": True})
            except Exception as exc: _stop_live_stream(); st.error(f"Could not start microphone stream: {exc}")
    if b3.button("Stop", key="live_stop", width="stretch", help="Stop the active microphone stream."): _stop_live_stream()
    st.info("Note: A single-channel laptop microphone always reports direction as center.")

    # Poll every 0.5 s only while live capture is active so stopped sessions stay idle.
    @st.fragment(run_every=0.5 if st.session_state.get("live_running") else None)
    def _live_panel() -> None:
        if st.session_state.get("live_running"): _drain_live_queue(detector, warn_conf)
        latest: dict[str, Any] | None = st.session_state.get("live_latest")
        gate = load_gate_db()
        if latest is None:
            st.caption("Listening... waiting for initial 2.0 s window." if st.session_state.get("live_running") else "Stream stopped. Click Start to begin live monitoring.")
        render_hero_card(latest or IDLE_RESULT); render_indicators(latest or IDLE_RESULT, gate)
        if latest is not None:
            hist = [h for h in st.session_state.get("live_history", []) if h["t"] >= latest["t"] - 30.0]
            if hist: plot_live_history(hist, warn_conf, gate)
        warnings = list(st.session_state.get("live_warnings", []))
        st.subheader("Recent Warning Log (Last 10)")
        st.dataframe(pd.DataFrame(warnings), width="stretch", hide_index=True) if warnings else st.caption("No warnings recorded in this session yet.")
    _live_panel()


def _tab_analyze_clip(detector: EmergencyDetector, warn_conf: float, gate_db: float) -> None:
    """Render Analyze Clip: file upload, sample clip, mic recording, plots, and timeline CSV."""
    c_up, c_rec, c_smp = st.columns([1.4, 1.3, 0.8])
    uploaded = c_up.file_uploader("Upload audio clip", type=AUDIO_EXTS, key="clip_up", help="Supports WAV, MP3, FLAC, and OGG files (>= 2.0 s).")
    recorded = c_rec.audio_input("Record from microphone", sample_rate=SR, key="clip_rec", help="Record 6 to 10 s; clips under 3.5 s cannot report approaching.")
    if c_smp.button("Use sample clip", key="clip_sample", width="stretch", help="Load a synthesized 6.0 s approaching stereo siren panned left."):
        st.session_state["clip_audio"] = ("sample_approaching_left.wav", build_sample_clip(sr=SR))
    for widget, key in ((uploaded, "last_up"), (recorded, "last_rec")):
        if widget is None: st.session_state.pop(key, None)
        else:
            raw = widget.getvalue(); sig = f"{widget.name}:{hashlib.md5(raw).hexdigest()}"
            if st.session_state.get(key) != sig:
                st.session_state[key] = sig
                stereo, err = decode_audio_bytes(raw, Path(widget.name).suffix)
                if stereo is not None: st.session_state["clip_audio"] = (widget.name, stereo)
                else: st.error(f"Could not load {widget.name}: {err}")
    st.caption("Note: Clips under 3.5 s cannot report approaching or raise a warning.")
    clip_item = st.session_state.get("clip_audio")
    if clip_item is None: st.info("Upload a WAV/MP3/FLAC/OGG file, record from microphone, or click 'Use sample clip'."); return
    clip_name, stereo = clip_item
    st.audio(stereo_to_wav_bytes(stereo, SR), format="audio/wav")
    cache_key = (hashlib.md5(stereo.tobytes()).hexdigest(), round(warn_conf, 3))
    cache = st.session_state.setdefault("clip_cache", {})
    if cache_key not in cache:
        if st.session_state.get("live_running"): st.warning("Stop Live Monitor before analyzing a new clip."); return
        cache[cache_key] = list(detector.process_stream(stereo, warn_conf=warn_conf))
    results = cache[cache_key]
    if not results: st.error(f"Audio too short; at least {WINDOW_S:.1f} s required."); return
    render_hero_card(results[-1]); render_indicators(results[-1], gate_db)
    plot_clip_analysis(np.mean(stereo, axis=0, dtype=np.float32), results, SR)
    df = pd.DataFrame(results)
    st.subheader(f"Detection Timeline — {clip_name}")
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download timeline CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name=f"{Path(clip_name).stem}_timeline.csv", mime="text/csv", help="Export window-by-window detections as CSV.")


def _tab_test_clips(detector: EmergencyDetector, warn_conf: float) -> None:
    """Render Test Clips (batch): multi-file scoring, Pass/Fail check, plot selector, CSV."""
    st.caption("Prefix filenames with `siren_` or `traffic_` for Pass/Fail grading. Clips under 3.5 s cannot report approaching.")
    files = st.file_uploader("Upload test clips (batch)", type=AUDIO_EXTS, accept_multiple_files=True,
                             key="batch_up", help="Select multiple WAV, MP3, FLAC, or OGG files to score.")
    if not files: st.info("Select one or more audio clips above to run batch evaluation."); return
    if st.session_state.get("live_running"): st.warning("Stop Live Monitor before running batch clip evaluation."); return
    cache_key = (tuple((f.name, f.size, hashlib.md5(f.getvalue()).hexdigest()) for f in files), round(warn_conf, 3))
    cache = st.session_state.setdefault("batch_cache", {})
    if cache_key not in cache:
        rows, plots, skipped = [], {}, []
        for f in files:
            stereo, err = decode_audio_bytes(f.getvalue(), Path(f.name).suffix)
            if stereo is None: skipped.append(f"{f.name}: {err}"); continue
            results = list(detector.process_stream(stereo, warn_conf=warn_conf))
            if not results: skipped.append(f"{f.name}: no full windows"); continue
            rows.append(summarize_clip_batch(f.name, stereo, results))
            plots[f.name] = (np.mean(stereo, axis=0, dtype=np.float32), results)
        cache[cache_key] = (rows, plots, skipped)
    rows, plots, skipped = cache[cache_key]
    for msg in skipped: st.warning(f"Skipped {msg}")
    if not rows: st.info("No valid clips remained after filtering unreadable or short files."); return
    labeled = [r for r in rows if r["pass_fail"] in {"PASS", "FAIL"}]
    st.markdown(f"**Summary:** `{sum(1 for r in labeled if r['pass_fail'] == 'PASS')}/{len(labeled)}` labeled clips passed (`{len(rows)}` total analyzed)")
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download batch results CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="batch_test_results.csv", mime="text/csv", help="Export the batch evaluation summary table as CSV.")
    selected = st.selectbox("Inspect clip plots", [r["file_name"] for r in rows], key="batch_sel",
                            help="Choose a processed clip to display its waveform and mel spectrogram.")
    if selected in plots: plot_clip_analysis(*plots[selected], SR)


def _tab_results() -> None:
    """Render Results tab from reports/metrics.json, final_metrics.csv, and clip_results.csv."""
    metrics_p, final_p = REPORTS_DIR / "metrics.json", REPORTS_DIR / "final_metrics.csv"
    clip_p, cm_p = REPORTS_DIR / "clip_results.csv", REPORTS_DIR / "confusion_matrix.png"
    test_m = json.loads(metrics_p.read_text(encoding="utf-8")).get("test", {}) if metrics_p.exists() else None
    final_df = pd.read_csv(final_p) if final_p.exists() else None
    if test_m is None: st.info("`reports/metrics.json` is missing. Run evaluation to generate test metrics.")
    else:
        lat_row = final_df[(final_df["section"] == "latency") & (final_df["metric"] == "mean_ms")] if final_df is not None else pd.DataFrame()
        mean_lat = f"{float(lat_row['value'].iloc[0]):.2f} ms" if not lat_row.empty else "N/A"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{float(test_m.get('accuracy', 0.0)):.2%}"); m2.metric("Test Recall (Siren)", f"{float(test_m.get('recall', 0.0)):.2%}")
        m3.metric("False-Alarm Rate", f"{float(test_m.get('false_alarm_rate', 0.0)):.2%}"); m4.metric("Mean Latency / Window", mean_lat)
    c1, c2 = st.columns([1.0, 1.2])
    with c1:
        st.subheader("Confusion Matrix")
        st.image(str(cm_p), width="stretch") if cm_p.exists() else st.info("`reports/confusion_matrix.png` is missing.")
    with c2:
        st.subheader("Motion & Direction Accuracy (Synthetic)")
        if final_df is None: st.info("`reports/final_metrics.csv` is missing.")
        else:
            md_df = final_df[final_df["section"].isin(["synthetic_motion", "synthetic_direction"])].copy()
            st.dataframe(md_df, width="stretch", hide_index=True) if not md_df.empty else st.info("No synthetic motion or direction rows found.")
    st.subheader("Evaluated User Clips (`reports/clip_results.csv`)")
    if not clip_p.exists(): st.info("`reports/clip_results.csv` is missing.")
    else:
        clip_df = pd.read_csv(clip_p)
        st.info("No user clips recorded in `reports/clip_results.csv` yet.") if clip_df.empty else st.dataframe(clip_df, width="stretch", hide_index=True)


def main() -> None:
    """Configure page, inject dark-navy styling, and render the 5-tab dashboard."""
    st.set_page_config(page_title="Emergency Siren Detector", layout="wide")
    inject_custom_css()
    warn_conf = st.sidebar.slider("Warning confidence threshold", 0.50, 0.99, float(WARN_CONF), 0.01,
                                  help="Minimum siren probability per consecutive window required before raising an alert.")
    gate_db = load_gate_db()
    render_header(read_selected_model(MODELS_DIR), gate_db)
    detector = get_detector()
    t1, t2, t3, t4, t5 = st.tabs(["Live Monitor", "Analyze Clip", "Test Clips (batch)", "Results", "How it works"])
    with t1: _tab_live_monitor(detector, warn_conf)
    with t2: _tab_analyze_clip(detector, warn_conf, gate_db)
    with t3: _tab_test_clips(detector, warn_conf)
    with t4: _tab_results()
    with t5: st.markdown(HOW_IT_WORKS_MD)


if __name__ == "__main__":
    main()
