"""Streamlit dashboard for approaching emergency vehicle siren detection."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import tempfile
from typing import Any

import librosa
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    # Ensure `src` and `scripts` resolve when launched via `streamlit run`.
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.live_mic import save_calibration_from_audio
from scripts.synth import add_noise, generate_siren
from src.audio_io import load_stereo
from src.buffers import FrameQueue
from src.config import HOP_S, N_MELS, SEED, SR, WARN_CONF, WINDOW_S
from src.pipeline import EmergencyDetector, load_gate_db


@st.cache_resource
def get_detector() -> EmergencyDetector:
    """Cache the EmergencyDetector so the Keras/RF model loads once."""
    return EmergencyDetector()


def build_sample_clip(sr: int = SR, duration_s: float = 6.0) -> np.ndarray:
    """Synthesize a stereo approaching siren in traffic noise using scripts/synth.py."""
    rng = np.random.default_rng(SEED)
    siren = generate_siren(duration=duration_s, sr=sr, kind="wail", base_hz=850.0, rng=rng)
    ramp = np.linspace(0.15, 1.0, siren.size, dtype=np.float32)
    approaching = siren * ramp

    # Pan clearly toward the left with a 0.4 ms ITD so direction estimates "left".
    delay = max(1, int(round(0.0004 * sr)))
    left_sig = 0.9 * approaching
    right_sig = np.pad(0.35 * approaching[:-delay], (delay, 0))
    left = add_noise(left_sig, snr_db=6.0, rng=rng)
    right = add_noise(right_sig, snr_db=6.0, rng=rng)
    return np.vstack([left, right]).astype(np.float32)


def _load_uploaded_wav(uploaded: Any) -> np.ndarray | None:
    """Validate and decode an uploaded WAV file into stereo (2, n) float32 audio."""
    raw_bytes = uploaded.getvalue()
    if len(raw_bytes) == 0:
        st.error("Empty file: please upload a non-empty WAV file.")
        return None
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        stereo, _ = load_stereo(tmp_path, target_sr=SR)
    except Exception as exc:
        st.error(f"Unreadable WAV file: {exc}")
        return None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    if stereo.shape[1] == 0:
        st.error("Empty audio: WAV file contains zero samples."); return None
    if stereo.shape[1] < int(round(WINDOW_S * SR)):
        st.error(f"Too-short audio ({stereo.shape[1] / SR:.2f}s); at least {WINDOW_S:.1f}s required."); return None
    return stereo


def _plot_waveform_and_mel(mono: np.ndarray, sr: int) -> None:
    """Render time-domain waveform and mel spectrogram side by side."""
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(np.arange(mono.size, dtype=np.float32) / float(sr), mono, linewidth=0.6, color="#1f77b4")
        ax.set(title="Waveform (Mono Mix)", xlabel="Time (s)", ylabel="Amplitude")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with col2:
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=mono, sr=sr, n_mels=N_MELS), ref=np.max)
        fig, ax = plt.subplots(figsize=(6, 3))
        img = ax.imshow(mel, origin="lower", aspect="auto", extent=[0.0, mono.size / float(sr), 0, N_MELS], cmap="magma")
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set(title="Mel Spectrogram", xlabel="Time (s)", ylabel="Mel Bin")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)


def _stop_live_stream() -> None:
    """Stop and close any active sounddevice InputStream cleanly."""
    stream = st.session_state.pop("live_stream", None)
    if stream is not None:
        try:
            stream.stop(); stream.close()
        except Exception:
            pass
    st.session_state["live_running"] = False


def _open_audio_input() -> tuple[Any, int] | tuple[None, int]:
    """Import sounddevice and validate the default input device."""
    try:
        import sounddevice as sd
        dev = sd.query_devices(kind="input")
        max_in = int(dev.get("max_input_channels", 0))
        if max_in < 1:
            st.error(f"Input device '{dev.get('name', 'unknown')}' has no input channels."); return None, 0
        return sd, (2 if max_in >= 2 else 1)
    except Exception as exc:
        st.error(f"Microphone unavailable or permission denied: {exc}")
        return None, 0


def _render_live_monitor(detector: EmergencyDetector, warn_conf: float) -> None:
    """Render live microphone controls, gate calibration, level meter, and 30 s chart."""
    st.subheader("Live monitor")
    b1, b2, b3 = st.columns(3)
    if b1.button("Start", key="live_start"):
        _stop_live_stream()
        sd, channels = _open_audio_input()
        if sd is not None:
            try:
                q = FrameQueue()
                def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
                    q.put(np.array(indata, dtype=np.float32, copy=True))
                stream = sd.InputStream(samplerate=SR, channels=channels, dtype="float32",
                                        blocksize=max(1, int(round(HOP_S * SR))), callback=_cb)
                stream.start(); detector.reset()
                st.session_state.update({"live_stream": stream, "live_queue": q, "live_latest": None,
                                         "live_history": deque(maxlen=60), "live_running": True})
            except Exception as exc:
                _stop_live_stream(); st.error(f"Could not start microphone stream: {exc}")
    if b2.button("Stop", key="live_stop"):
        _stop_live_stream()
    if b3.button("Calibrate (10 s)", key="live_calibrate"):
        _stop_live_stream()
        sd, channels = _open_audio_input()
        if sd is not None:
            try:
                with st.spinner("Recording 10 s ambient noise for calibration..."):
                    rec = sd.rec(int(round(10.0 * SR)), samplerate=SR, channels=channels, dtype="float32"); sd.wait()
                cal = save_calibration_from_audio(rec, sr=SR)
                st.success(f"Calibrated gate: {cal['gate_db']:.1f} dBFS (median {cal['ambient_median_db']:.1f} dBFS + 8 dB)")
            except Exception as exc:
                st.error(f"Calibration failed: {exc}")
    st.caption(f"Gate: {load_gate_db():.1f} dBFS | Status: {'Running' if st.session_state.get('live_running') else 'Stopped'}")

    @st.fragment(run_every=0.5)
    def _live_panel() -> None:
        if not st.session_state.get("live_running"): return
        q: FrameQueue | None = st.session_state.get("live_queue")
        while q is not None and not q.empty():
            res = detector.process_chunk(q.get(), warn_conf=warn_conf)
            if res is not None:
                st.session_state["live_latest"] = res
                st.session_state["live_history"].append({"t": res["t"], "confidence": res["confidence"]})
        latest: dict[str, Any] | None = st.session_state.get("live_latest")
        if latest is None:
            st.info("Listening... waiting for initial 2.0 s window."); return
        lvl = float(latest["level_db"])
        st.progress(float(np.clip((lvl + 80.0) / 80.0, 0.0, 1.0)), text=f"Input level: {lvl:.1f} dBFS")
        if latest["warning"]: st.error(f"WARNING: Emergency vehicle approaching from the {latest['side']}")
        else: st.success("No emergency detected")
        t1, t2, t3, t4, t5 = st.columns(5)
        t1.metric("Label", str(latest["label"]), delta=f"smooth: {latest['smoothed_label']}", delta_color="off")
        t2.metric("Confidence", f"{latest['confidence']:.2%}"); t3.metric("Motion", str(latest["motion"]))
        t4.metric("Side", str(latest["side"])); t5.metric("Level", f"{lvl:.1f} dBFS")
        hist = [h["confidence"] for h in st.session_state["live_history"] if h["t"] >= latest["t"] - 30.0]
        if hist: st.line_chart({"confidence": hist})
    _live_panel()


def _handle_wav_widget(widget_file: Any, state_key: str) -> None:
    """Decode a newly uploaded or recorded WAV widget value into session state."""
    if widget_file is None:
        st.session_state.pop(state_key, None)
        return
    file_key = f"{widget_file.name}:{widget_file.size}:{hash(widget_file.getvalue())}"
    if st.session_state.get(state_key) != file_key:
        st.session_state[state_key] = file_key
        loaded = _load_uploaded_wav(widget_file)
        if loaded is not None:
            st.session_state["audio"] = loaded
        else:
            st.session_state.pop("audio", None)


def main() -> None:
    """Run the Streamlit acoustic emergency vehicle detection UI."""
    st.set_page_config(page_title="Emergency Siren Detector", layout="wide")
    st.title("Emergency Vehicle Siren Detector")
    warn_conf = st.sidebar.slider("Warning confidence threshold", 0.50, 0.99, float(WARN_CONF), 0.01)
    _render_live_monitor(get_detector(), warn_conf)
    st.divider()

    uploaded = st.file_uploader("Upload a WAV file", type=["wav"])
    _handle_wav_widget(uploaded, "last_uploaded_key")
    st.subheader("Record from microphone")
    recorded = st.audio_input("Record 6 to 10 s of audio", sample_rate=SR)
    st.caption("Note: clips under 3.5 s cannot report approaching.")
    _handle_wav_widget(recorded, "last_recorded_key")
    if st.button("Use sample clip"):
        st.session_state["audio"] = build_sample_clip(sr=SR)

    stereo: np.ndarray | None = st.session_state.get("audio")
    if stereo is None:
        st.info("Upload a WAV file, record from your microphone, or click 'Use sample clip'.")
        return

    detector = get_detector()
    results = list(detector.process_stream(stereo, warn_conf=warn_conf))
    if not results:
        st.error(f"Too-short audio; at least {WINDOW_S:.1f}s is required.")
        return

    warn_events = [r for r in results if r["warning"]]
    if warn_events:
        side = warn_events[-1]["side"]
        st.error(f"WARNING: Emergency vehicle approaching from the {side}")
    else:
        st.success("No emergency detected")

    latest = results[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Label", str(latest["label"])); c2.metric("Confidence", f"{latest['confidence']:.2%}")
    c3.metric("Motion", str(latest["motion"])); c4.metric("Side", str(latest["side"]))
    _plot_waveform_and_mel(np.mean(stereo, axis=0, dtype=np.float32), SR)
    st.subheader("Detection Timeline")
    st.dataframe(results, width="stretch")


if __name__ == "__main__":
    main()
