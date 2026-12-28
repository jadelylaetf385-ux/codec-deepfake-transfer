"""Audio loading shared by all steps: mono float32 at 16 kHz, fixed length."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
MAX_LEN = 64600  # about 4.04 s, the input length used by AASIST


def _ffmpeg_decode(path: str | Path) -> np.ndarray:
    """Fallback decoder for files libsndfile rejects (decodes with ffmpeg to 16 kHz mono)."""
    import subprocess
    import codec_sim
    cmd = [codec_sim.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(path),
           "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(f"cannot decode {path}: {p.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(p.stdout, dtype="<i2").astype(np.float32) / 32768.0


def load(path: str | Path, max_len: int = MAX_LEN) -> np.ndarray:
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        print(f"[warn] libsndfile failed on {path} ({exc}); decoding with ffmpeg", flush=True)
        log = Path(__file__).resolve().parents[1] / "data" / "decode_fallback.txt"
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{path}\t{exc}\n")
        return fix_length(_ffmpeg_decode(path), max_len)
    x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return fix_length(x, max_len)


def fix_length(x: np.ndarray, max_len: int = MAX_LEN) -> np.ndarray:
    """Keep the first max_len samples; tile short signals (as in the AASIST recipe)."""
    if len(x) == 0:
        return np.zeros(max_len, dtype=np.float32)
    if len(x) < max_len:
        x = np.tile(x, int(np.ceil(max_len / len(x))))
    return x[:max_len].astype(np.float32)


def save_flac(path: str | Path, x: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), SR, subtype="PCM_16", format="FLAC")
