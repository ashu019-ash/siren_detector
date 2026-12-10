"""Live microphone emergency vehicle siren detector CLI."""

from __future__ import annotations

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
from src.config import HOP_S, SR
from src.pipeline import EmergencyDetector


def main() -> int:
    """Stream microphone audio via sounddevice and print one status line per HOP_S."""
    try:
        import sounddevice as sd
    except ImportError:
        print(
            "Missing dependency 'sounddevice'. Install with: ./.venv/bin/pip install sounddevice",
            file=sys.stderr,
        )
        return 1

    try:
        device = sd.query_devices(kind="input")
    except Exception as exc:
        print(f"No audio input device available: {exc}", file=sys.stderr)
        return 1

    max_in = int(device.get("max_input_channels", 0))
    if max_in < 1:
        print(f"Input device '{device.get('name', 'unknown')}' has no input channels.", file=sys.stderr)
        return 1

    channels = 2 if max_in >= 2 else 1
    blocksize = max(1, int(round(HOP_S * SR)))
    print(f"Microphone: {device['name']} | channels={channels} | sr={SR} Hz", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    detector = EmergencyDetector()
    audio_queue = FrameQueue()

    def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        """Copy PortAudio input buffer into FrameQueue because PortAudio reuses memory."""
        if status:
            print(f"[audio status: {status}]", file=sys.stderr, flush=True)
        audio_queue.put(np.array(indata, dtype=np.float32, copy=True))

    try:
        with sd.InputStream(
            samplerate=SR,
            channels=channels,
            dtype="float32",
            blocksize=blocksize,
            callback=callback,
        ):
            while True:
                if audio_queue.empty():
                    time.sleep(0.02)
                    continue
                chunk = audio_queue.get()
                result = detector.process_chunk(chunk)
                if result is not None:
                    warn_txt = "WARNING" if result["warning"] else "-"
                    print(
                        f"t={result['t']:6.1f}s | {result['label']:<7s} | "
                        f"conf={result['confidence']:.2f} | motion={result['motion']:<11s} | "
                        f"side={result['side']:<6s} | {warn_txt}",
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
