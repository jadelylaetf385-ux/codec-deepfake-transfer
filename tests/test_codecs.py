"""Sanity tests for codec_sim: run with `python tests/test_codecs.py`."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import codec_sim as cs  # noqa: E402

SR = cs.SR


def speech_like(seconds=3.0, seed=0):
    """Harmonic source with a moving pitch, formant-like filtering and syllable envelope."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * phase) / k for k in range(1, 40))
    env = 0.5 * (1 - np.cos(2 * np.pi * 4 * t)) ** 2
    x = x * env + 0.01 * rng.standard_normal(len(t))
    hiss = rng.standard_normal(len(t)) * (np.sin(2 * np.pi * 1.3 * t) > 0.6)
    x = x + 0.0  # voiced part is filtered below; fricative-like noise is added after
    from scipy.signal import lfilter
    for fc, bw in ((700, 130), (1200, 70), (2600, 160), (5000, 300)):
        r = np.exp(-np.pi * bw / SR)
        x = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / SR), r * r], x)
    x = x / np.max(np.abs(x)) + 0.15 * hiss
    return (0.3 * x / np.max(np.abs(x))).astype(np.float32)


def high_band_ratio(y):
    spec = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return spec[f > 4200].sum() / spec.sum()


def main():
    x = speech_like()
    print(f"reference energy above 4.2 kHz: {high_band_ratio(x):.3f}")
    avail = cs.check_codecs()
    failures = []
    print(f"{'codec':7s} {'family':6s} {'bitrate':>8s} {'corr':>6s} {'HF>4k':>8s} {'ms':>6s}")
    for name, codec in cs.CODECS.items():
        if not avail[name]:
            print(f"{name:7s} encoder '{codec.encoder}' MISSING in this ffmpeg build")
            failures.append(f"{name}: encoder missing")
            continue
        for br in (codec.bitrates or (None,)):
            t0 = time.perf_counter()
            try:
                y = cs.apply_codec(x, name, br)
            except Exception as exc:  # report and continue
                failures.append(f"{name}@{br}: {exc}")
                continue
            ms = 1000 * (time.perf_counter() - t0)
            corr = float(np.corrcoef(x, y)[0, 1])
            hf = high_band_ratio(y)
            print(f"{name:7s} {codec.family:6s} {str(br):>8s} {corr:6.3f} {hf:8.5f} {ms:6.0f}")
            if len(y) != len(x):
                failures.append(f"{name}@{br}: length {len(y)} != {len(x)}")
            if codec.family == "NB" and hf > 0.01:
                failures.append(f"{name}@{br}: energy above 4 kHz = {hf:.4f}")
            if corr < 0.45:
                failures.append(f"{name}@{br}: low correlation {corr:.3f}")

    rng = np.random.default_rng(1)
    for rate in (0.05, 0.10, 0.20):
        rates = []
        for _ in range(20):
            y, mask = cs.packet_loss(x, rate, rng)
            rates.append(mask.mean())
            if len(y) != len(x):
                failures.append("packet_loss: length changed")
        print(f"packet loss target {rate:.2f} -> observed mean {np.mean(rates):.3f}")
        if abs(np.mean(rates) - rate) > 0.05:
            failures.append(f"packet_loss: observed {np.mean(rates):.3f} for target {rate}")
    y0, m0 = cs.packet_loss(x, 0.0, rng)
    if m0.any() or not np.allclose(y0, x):
        failures.append("packet_loss: 0% loss changed the signal")

    print("FAILURES:", "none" if not failures else "")
    for f in failures:
        print("  -", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
