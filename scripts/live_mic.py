"""Live microphone emergency vehicle siren detector CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    # Ensure `src` imports resolve when executed directly as `python scripts/live_mic.py`.
    sys.path.insert(0, str(PROJECT_ROOT))

from src.buffers import FrameQueue
from src.config import HOP_S, MODELS_DIR, SR, WINDOW_S
from src.pipeline import EmergencyDetector, compute_level_db


def save_calibration_from_audio(audio: np.ndarray, sr: int = SR, margin_db: float = 8.0) -> dict[str, float]:
    """Compute ambient median window level_db + margin_db and save models/live_calibration.json."""
    mono = np.mean(audio, axis=1, dtype=np.float32) if audio.ndim == 2 else np.asarray(audio, dtype=np.float32)
    win_len, hop_len = int(round(WINDOW_S * sr)), max(1, int(round(HOP_S * sr)))
    levels = (
        [compute_level_db(mono[s : s + win_len]) for s in range(0, mono.size - win_len + 1, hop_len)]
        if mono.size >= win_len
        else [compute_level_db(mono)]
    )
    median_db = float(np.median(levels))
    payload = {
        "gate_db": round(median_db + float(margin_db), 3),
        "ambient_median_db": round(median_db, 3),
        "margin_db": float(margin_db),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "live_calibration.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for device selection, listing, and calibration."""
    parser = argparse.ArgumentParser(description="Live microphone emergency siren detector.")
    parser.add_argument("--list-devices", action="store_true", help="List available audio input devices and exit.")
    parser.add_argument("--device", type=int, default=None, help="Input audio device index N.")
    parser.add_argument("--calibrate", action="store_true", help="Record 10 s ambient audio and save RMS gate.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Stream microphone audio via sounddevice and print one status line per HOP_S."""
    args = _parse_args(argv)
    try:
        import sounddevice as sd
    except ImportError:
        print("Missing dependency 'sounddevice'. Install with: ./.venv/bin/pip install sounddevice", file=sys.stderr)
        return 1

    if args.list_devices:
        for idx, dev in enumerate(sd.query_devices()):
            if int(dev.get("max_input_channels", 0)) > 0:
                print(f"[{idx}] {dev['name']} (in={dev['max_input_channels']}, sr={int(dev['default_samplerate'])})")
        return 0

    try:
        device = sd.query_devices(args.device, kind="input") if args.device is not None else sd.query_devices(kind="input")
    except Exception as exc:
        print(f"No audio input device available: {exc}", file=sys.stderr)
        return 1

    max_in = int(device.get("max_input_channels", 0))
    if max_in < 1:
        print(f"Input device '{device.get('name', 'unknown')}' has no input channels.", file=sys.stderr)
        return 1
    channels = 2 if max_in >= 2 else 1

    if args.calibrate:
        try:
            print(f"Calibrating for 10.0 s on '{device['name']}' (channels={channels}, sr={SR} Hz)...", flush=True)
            rec = sd.rec(int(round(10.0 * SR)), samplerate=SR, channels=channels, dtype="float32", device=args.device)
            sd.wait()
            cal = save_calibration_from_audio(rec, sr=SR)
            print(
                f"Ambient median: {cal['ambient_median_db']:.2f} dBFS | "
                f"Calibrated gate: {cal['gate_db']:.2f} dBFS -> {MODELS_DIR / 'live_calibration.json'}",
                flush=True,
            )
            return 0
        except Exception as exc:
            print(f"Calibration failed: {exc}", file=sys.stderr)
            return 1

    blocksize = max(1, int(round(HOP_S * SR)))
    print(f"Microphone: {device['name']} | channels={channels} | sr={SR} Hz", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    detector, audio_queue = EmergencyDetector(), FrameQueue()

    def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        """Copy PortAudio input buffer into FrameQueue because PortAudio reuses memory."""
        if status:
            print(f"[audio status: {status}]", file=sys.stderr, flush=True)
        audio_queue.put(np.array(indata, dtype=np.float32, copy=True))

    try:
        with sd.InputStream(
            samplerate=SR, channels=channels, dtype="float32", blocksize=blocksize, device=args.device, callback=callback
        ):
            while True:
                if audio_queue.empty():
                    time.sleep(0.02)
                    continue
                result = detector.process_chunk(audio_queue.get())
                if result is not None:
                    warn_txt = "WARNING" if result["warning"] else "-"
                    print(
                        f"t={result['t']:6.1f}s | {result['label']:<7s} | smooth={result['smoothed_label']:<7s} | "
                        f"conf={result['confidence']:.2f} | lvl={result['level_db']:6.1f}dB | "
                        f"motion={result['motion']:<11s} | side={result['side']:<6s} | {warn_txt}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    except Exception as exc:
        print(f"Audio stream error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
