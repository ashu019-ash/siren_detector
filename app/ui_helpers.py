"""Reusable CSS, status cards, indicators, audio decoding, and dark-theme plots."""

from __future__ import annotations

import html
import io
import json
from pathlib import Path
import tempfile
from typing import Any

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

from src.audio_io import load_stereo
from src.config import N_MELS, SR, WINDOW_S

BG_NAVY, CARD_NAVY, BORDER_NAVY, TEXT_MAIN, TEXT_MUTED = "#0A1120", "#111C33", "#1E293B", "#E2E8F0", "#94A3B8"
TEAL_SAFE, AMBER_WARN, RED_ALERT = "#14B8A6", "#F59E0B", "#EF4444"
IDLE_RESULT: dict[str, Any] = {
    "label": "idle", "smoothed_label": "none", "confidence": 0.0,
    "motion": "unknown", "side": "center", "level_db": -80.0, "warning": False,
}
HOW_IT_WORKS_MD = (
    "This detector processes stereo or mono audio in overlapping **2.0 s windows** (**0.5 s hop**) "
    "to spot emergency sirens, estimate radial motion, and identify left/center/right side.\n\n"
    "### 6-Step Pipeline\n"
    "1. **Capture:** Read stereo or mono audio at 22,050 Hz in 0.5 s chunks.\n"
    "2. **Clean:** Gate quiet windows below the calibrated dBFS floor, bandpass-filter (400-3000 Hz), and peak-normalize.\n"
    "3. **Classify:** Extract 40 MFCCs, score with the selected Keras NN / RF model, and smooth over 3 of 4 windows.\n"
    "4. **Motion:** Fit energy slope (dB/s) across consecutive siren windows (`approaching`, `receding`, or `unknown`).\n"
    "5. **Direction:** Estimate Interaural Time Difference (ITD) and Level Difference (ILD) for `left`, `center`, or `right`.\n"
    "6. **Warning:** Raise an approaching alert after 3 consecutive high-confidence siren windows with approaching motion.\n\n"
    "### Core Data Structures\n"
    "- `NumPy ndarray`: Audio frames, sliding windows, and 40-bin MFCC feature vectors.\n"
    "- `FrameQueue`: Thread-safe FIFO (`collections.deque`) decoupling microphone callbacks from inference.\n"
    "- `CircularBuffer`: Fixed-size NumPy ring buffer with modulo write index for 2.0 s sliding windows.\n"
    "- `dict`: Structured detection output (`t`, `label`, `smoothed_label`, `confidence`, `level_db`, `motion`, `side`, `warning`, `latency_ms`).\n\n"
    "### Known Limitations\n"
    "- **Left / Center / Right only:** Estimates coarse stereo side, not a 360-degree compass bearing.\n"
    "- **Single-channel laptop mics:** Mono microphones carry identical L/R channels and always report `center`.\n"
    "- **Room-specific gate:** Background noise floors vary by room; recalibrate before live use.\n"
    "- **Short clips (< 3.5 s):** Need 3 consecutive 0.5 s hops after the first 2.0 s window to confirm approaching.\n"
    "- **Traffic scope:** Trained against ESC-50 `car_horn`, `engine`, `train`, and `helicopter` classes only."
)
CUSTOM_CSS = """<style>
#MainMenu, footer, [data-testid="stDecoration"], .stDeployButton {visibility: hidden; display: none;}
html, body, [class*="css"] {font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;}
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1280px;}
.app-header {display:flex; justify-content:space-between; align-items:center; gap:1rem; padding:0.75rem 1.1rem; margin-bottom:1rem; background:#111C33; border:1px solid #1E293B; border-radius:12px; flex-wrap:wrap;}
.app-title {font-size:1.55rem; font-weight:700; color:#F8FAFC; margin:0; line-height:1.2;}
.app-subtitle {font-size:0.92rem; color:#94A3B8; margin:0.2rem 0 0 0;}
.model-chip {display:inline-flex; align-items:center; gap:0.45rem; padding:0.35rem 0.75rem; background:#0A1120; border:1px solid #1E293B; border-radius:999px; font-size:0.82rem; color:#E2E8F0; font-weight:500;}
.chip-dot {width:8px; height:8px; border-radius:50%; background:#14B8A6; display:inline-block;}
@keyframes alert-pulse {0%,100% {box-shadow:0 0 0 0 rgba(239,68,68,0.45);} 50% {box-shadow:0 0 0 10px rgba(239,68,68,0.0);}}
.hero-card {padding:1.25rem 1.5rem; border-radius:14px; margin:0.75rem 0 1rem 0; display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;}
.hero-safe {background:rgba(20,184,166,0.13); border:1.5px solid #14B8A6;}
.hero-nearby {background:rgba(245,158,11,0.14); border:1.5px solid #F59E0B;}
.hero-alert {background:rgba(239,68,68,0.18); border:2px solid #EF4444; animation:alert-pulse 1.8s ease-in-out infinite;}
.hero-badge {font-size:0.75rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; padding:0.2rem 0.55rem; border-radius:6px; display:inline-block; margin-bottom:0.4rem;}
.hero-title {font-size:1.65rem; font-weight:800; color:#F8FAFC; margin:0; line-height:1.15;}
.hero-sub {font-size:0.96rem; color:#CBD5E1; margin:0.3rem 0 0 0;}
.hero-side-box {font-size:2.1rem; font-weight:800; letter-spacing:0.06em; color:#FEF2F2; background:rgba(239,68,68,0.28); border:1px solid rgba(254,202,202,0.45); padding:0.45rem 1.15rem; border-radius:10px; text-align:center;}
.ind-grid {display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:0.85rem; margin-bottom:1rem;}
@media (max-width:900px) {.ind-grid {grid-template-columns:repeat(2, minmax(0,1fr));}}
.ind-card {background:#111C33; border:1px solid #1E293B; border-radius:12px; padding:0.9rem 1rem; display:flex; flex-direction:column; justify-content:space-between;}
.ind-k {font-size:0.76rem; text-transform:uppercase; letter-spacing:0.06em; color:#94A3B8; font-weight:600;}
.ind-v {font-size:1.25rem; font-weight:700; color:#F8FAFC; margin:0.25rem 0 0.45rem 0;}
.ind-foot {font-size:0.8rem; color:#94A3B8; margin-top:0.35rem;}
.bar-track {position:relative; height:9px; background:#0A1120; border-radius:999px; overflow:hidden; border:1px solid #1E293B;}
.bar-fill {height:100%; border-radius:999px;} .gate-tick {position:absolute; top:-2px; bottom:-2px; width:2.5px; background:#F8FAFC;}
.seg-wrap {display:grid; grid-template-columns:repeat(3,1fr); gap:4px;}
.seg-item {text-align:center; padding:0.28rem 0; border-radius:6px; font-size:0.75rem; font-weight:700; background:#0A1120; color:#64748B; border:1px solid #1E293B;}
.seg-active {background:#14B8A6; color:#042F2E; border-color:#2DD4BF;} .seg-active-alert {background:#EF4444; color:#FEF2F2; border-color:#FCA5A5;}
</style>"""


def inject_custom_css() -> None:
    """Inject consistent dark-navy CSS and hide default Streamlit chrome."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def read_selected_model(models_dir: Path) -> str:
    """Read selected model name from models/best_model.json with safe fallback."""
    best_path = models_dir / "best_model.json"
    if not best_path.exists(): return "unavailable"
    try: return str(json.loads(best_path.read_text(encoding="utf-8")).get("selected_model", "unknown"))
    except (OSError, ValueError, TypeError): return "unknown"


def decode_audio_bytes(raw_bytes: bytes, suffix: str) -> tuple[np.ndarray | None, str | None]:
    """Decode uploaded audio bytes (WAV/MP3/FLAC/OGG) into (2, n) float32 stereo."""
    if not raw_bytes: return None, "empty file"
    tmp_path: Path | None = None
    try:
        # Write a temp file because libsndfile needs a file path for some compressed codecs.
        with tempfile.NamedTemporaryFile(suffix=suffix or ".wav", delete=False) as tmp:
            tmp.write(raw_bytes); tmp_path = Path(tmp.name)
        stereo, _ = load_stereo(tmp_path, target_sr=SR)
    except Exception as exc:
        return None, f"unreadable audio ({exc})"
    finally:
        if tmp_path is not None: tmp_path.unlink(missing_ok=True)
    if stereo.shape[1] == 0: return None, "zero samples"
    if stereo.shape[1] < int(round(WINDOW_S * SR)): return None, f"too short ({stereo.shape[1] / SR:.2f}s < {WINDOW_S:.1f}s)"
    return stereo, None


def stereo_to_wav_bytes(stereo: np.ndarray, sr: int) -> bytes:
    """Encode (2, n) float32 stereo audio into WAV bytes for st.audio playback."""
    buf = io.BytesIO()
    sf.write(buf, stereo.T, sr, format="WAV")
    return buf.getvalue()


def render_header(model_name: str, gate_db: float) -> None:
    """Render dashboard header with title, subtitle, and active model chip."""
    st.markdown(
        f'<div class="app-header"><div><h1 class="app-title">Emergency Siren Detector</h1>'
        f'<p class="app-subtitle">Acoustic siren classification, radial approach tracking, and left/right direction estimation</p></div>'
        f'<div class="model-chip" title="Active classifier from models/best_model.json">'
        f'<span class="chip-dot"></span><span>Model: <strong>{html.escape(model_name)}</strong> &middot; Gate: {gate_db:.1f} dBFS</span></div></div>',
        unsafe_allow_html=True,
    )


def render_hero_card(result: dict[str, Any]) -> None:
    """Render the high-visibility status hero card for Safe, Nearby, or Approaching."""
    warning = bool(result.get("warning", False))
    label, smoothed = str(result.get("label", "traffic")), str(result.get("smoothed_label", "traffic"))
    motion, side = str(result.get("motion", "unknown")), str(result.get("side", "center")).upper()
    if warning:
        cls, badge, badge_bg = "hero-alert", "&#x1F6A8; ALERT", "background:#EF4444;color:#FEF2F2;"
        title, sub = "EMERGENCY VEHICLE APPROACHING", "High-confidence siren approaching across consecutive windows"
        right = f'<div class="hero-side-box" aria-label="Direction">{html.escape(side)}</div>'
    elif label == "siren" or smoothed == "siren":
        cls, badge, badge_bg = "hero-nearby", "&#x26A0;&#xFE0F; CAUTION", "background:#F59E0B;color:#1F1300;"
        motion_txt = "approaching (confirming)" if motion == "approaching" else motion
        title, sub, right = "SIREN NEARBY", f"Motion: {html.escape(motion_txt)} &middot; Side: {html.escape(side)}", ""
    else:
        cls, badge, badge_bg = "hero-safe", "&#x2713; SAFE", "background:#14B8A6;color:#042F2E;"
        title, sub, right = "ALL CLEAR", "No siren detected", ""
    st.markdown(
        f'<div class="hero-card {cls}"><div><span class="hero-badge" style="{badge_bg}">{badge}</span>'
        f'<div class="hero-title">{title}</div><div class="hero-sub">{sub}</div></div>{right}</div>',
        unsafe_allow_html=True,
    )


def render_indicators(result: dict[str, Any], gate_db: float) -> None:
    """Render the row of four indicator cards: Label, Motion, Side, Loudness."""
    label, smoothed = str(result.get("label", "traffic")).upper(), str(result.get("smoothed_label", "traffic")).upper()
    conf = float(np.clip(float(result.get("confidence", 0.0)), 0.0, 1.0))
    motion, side = str(result.get("motion", "unknown")).lower(), str(result.get("side", "center")).lower()
    lvl, warning = float(result.get("level_db", -80.0)), bool(result.get("warning", False))
    bar_color = RED_ALERT if (warning or label == "SIREN") else TEAL_SAFE
    m_icon, m_txt = {"approaching": ("&#x2197;", "Approaching"), "receding": ("&#x2198;", "Receding")}.get(motion, ("&#x2194;", "Unknown"))
    active_cls = "seg-active-alert" if warning else "seg-active"
    segs = "".join(f'<div class="seg-item {active_cls if s == side else ""}">{s.upper()}</div>' for s in ("left", "center", "right"))
    lvl_pct, gate_pct = float(np.clip((lvl + 80.0) / 80.0 * 100.0, 0.0, 100.0)), float(np.clip((gate_db + 80.0) / 80.0 * 100.0, 0.0, 100.0))
    gate_state, lvl_color = ("Above gate", AMBER_WARN) if lvl >= gate_db else ("Below gate (muted)", "#475569")
    st.markdown(
        f'<div class="ind-grid">'
        f'<div class="ind-card"><div class="ind-k">Classification</div><div class="ind-v">{html.escape(label)} &middot; {conf:.0%}</div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{conf*100:.1f}%;background:{bar_color};"></div></div>'
        f'<div class="ind-foot">Smoothed (3/4): {html.escape(smoothed)}</div></div>'
        f'<div class="ind-card"><div class="ind-k">Radial Motion</div><div class="ind-v">{m_icon} {m_txt}</div>'
        f'<div class="ind-foot">Slope across consecutive siren windows</div></div>'
        f'<div class="ind-card"><div class="ind-k">Direction (Side)</div><div class="ind-v" style="font-size:1.05rem;">{side.upper()}</div>'
        f'<div class="seg-wrap">{segs}</div><div class="ind-foot">ITD + ILD stereo balance</div></div>'
        f'<div class="ind-card"><div class="ind-k">Loudness vs Gate</div><div class="ind-v">{lvl:.1f} dBFS</div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{lvl_pct:.1f}%;background:{lvl_color};"></div>'
        f'<div class="gate-tick" style="left:{gate_pct:.1f}%;"></div></div>'
        f'<div class="ind-foot">Gate {gate_db:.1f} dBFS &middot; {gate_state}</div></div></div>',
        unsafe_allow_html=True,
    )


def summarize_clip_batch(name: str, stereo: np.ndarray, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build one summary table row for Test Clips batch evaluation."""
    n_win, n_siren, last = len(results), sum(1 for r in results if r["label"] == "siren"), results[-1]
    warned, lower = any(bool(r["warning"]) for r in results), name.lower()
    verdict = "Approaching Siren" if warned else ("Siren" if n_siren * 2 >= n_win else "Traffic")
    pf = ("PASS" if n_siren * 2 >= n_win else "FAIL") if lower.startswith("siren_") else (
        ("PASS" if n_siren * 2 < n_win else "FAIL") if lower.startswith("traffic_") else "N/A")
    return {
        "file_name": name, "duration_s": round(stereo.shape[1] / float(SR), 2),
        "pct_siren_windows": round(100.0 * n_siren / n_win, 1),
        "mean_confidence": round(float(np.mean([r["confidence"] for r in results])), 4),
        "motion": str(last["motion"]), "side": str(last["side"]), "warning": warned, "verdict": verdict, "pass_fail": pf,
    }


def _style_dark_ax(ax: plt.Axes) -> None:
    """Apply consistent dark navy styling to Matplotlib axes."""
    ax.set_facecolor(CARD_NAVY); ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    ax.xaxis.label.set_color(TEXT_MUTED); ax.yaxis.label.set_color(TEXT_MUTED); ax.title.set_color(TEXT_MAIN)
    for spine in ax.spines.values(): spine.set_color(BORDER_NAVY)


def plot_clip_analysis(mono: np.ndarray, results: list[dict[str, Any]], sr: int) -> None:
    """Plot mono waveform with siren windows shaded alongside a mel spectrogram."""
    c1, c2 = st.columns(2)
    duration_s = mono.size / float(sr)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 3.0), facecolor=BG_NAVY); _style_dark_ax(ax)
        ax.plot(np.arange(mono.size, dtype=np.float32) / float(sr), mono, linewidth=0.6, color=TEAL_SAFE)
        labeled = False
        for row in results:
            if row.get("label") == "siren":
                t_end = float(row["t"])
                ax.axvspan(max(0.0, t_end - WINDOW_S), t_end, color=RED_ALERT, alpha=0.18, label=None if labeled else "Siren window")
                labeled = True
        if labeled: ax.legend(loc="upper right", frameon=False, labelcolor=TEXT_MAIN, fontsize=8)
        ax.set(title="Waveform (Siren Windows Shaded)", xlabel="Time (s)", ylabel="Amplitude", xlim=(0.0, duration_s))
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with c2:
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=mono, sr=sr, n_mels=N_MELS), ref=np.max)
        fig, ax = plt.subplots(figsize=(6, 3.0), facecolor=BG_NAVY); _style_dark_ax(ax)
        img = ax.imshow(mel, origin="lower", aspect="auto", extent=[0.0, duration_s, 0, N_MELS], cmap="magma")
        fig.colorbar(img, ax=ax, format="%+2.0f dB").ax.tick_params(colors=TEXT_MUTED, labelsize=8)
        ax.set(title="Mel Spectrogram", xlabel="Time (s)", ylabel="Mel Bin")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)


def plot_live_history(history: list[dict[str, Any]], warn_conf: float, gate_db: float) -> None:
    """Plot rolling 30 s confidence and dBFS level history on stacked dark axes."""
    times = [float(h["t"]) for h in history]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 3.5), sharex=True, facecolor=BG_NAVY)
    _style_dark_ax(ax1); _style_dark_ax(ax2)
    ax1.plot(times, [float(h["confidence"]) for h in history], color=TEAL_SAFE, linewidth=1.8, label="Confidence")
    ax1.axhline(warn_conf, color=RED_ALERT, linestyle="--", linewidth=1.0, label=f"Warn ({warn_conf:.2f})")
    ax1.set(ylim=(0.0, 1.05), ylabel="Confidence", title="Rolling 30 s Confidence & Input Level")
    ax1.legend(loc="upper left", frameon=False, labelcolor=TEXT_MAIN, fontsize=8, ncol=2)
    ax2.plot(times, [float(h["level_db"]) for h in history], color=AMBER_WARN, linewidth=1.8, label="Level (dBFS)")
    ax2.axhline(gate_db, color="#94A3B8", linestyle="--", linewidth=1.0, label=f"Gate ({gate_db:.1f} dBFS)")
    ax2.set(ylim=(-85.0, 5.0), ylabel="dBFS", xlabel="Stream Time (s)")
    ax2.legend(loc="upper left", frameon=False, labelcolor=TEXT_MAIN, fontsize=8, ncol=2)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
