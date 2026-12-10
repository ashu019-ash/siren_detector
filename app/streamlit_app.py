"""Streamlit dashboard for approaching emergency vehicle siren detection."""

from __future__ import annotations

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

from scripts.synth import add_noise, generate_siren
from src.audio_io import load_stereo
from src.config import N_MELS, SEED, SR, WARN_CONF, WINDOW_S
from src.pipeline import EmergencyDetector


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
        times = np.arange(mono.size, dtype=np.float32) / float(sr)
        ax.plot(times, mono, linewidth=0.6, color="#1f77b4")
        ax.set(title="Waveform (Mono Mix)", xlabel="Time (s)", ylabel="Amplitude")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    with col2:
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=mono, sr=sr, n_mels=N_MELS), ref=np.max)
        fig, ax = plt.subplots(figsize=(6, 3))
        img = ax.imshow(mel, origin="lower", aspect="auto", extent=[0.0, mono.size / float(sr), 0, N_MELS], cmap="magma")
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set(title="Mel Spectrogram", xlabel="Time (s)", ylabel="Mel Bin")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)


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
