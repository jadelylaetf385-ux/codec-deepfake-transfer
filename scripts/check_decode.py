"""Inspect files that libsndfile could not decode (listed in data/decode_fallback.txt).

For a sample of them, compare the length stored in the FLAC header with the length
ffmpeg actually decodes, and count ffmpeg decoding errors. Equal lengths and no
errors mean the file is intact and only libsndfile struggles with it.
"""
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_io  # noqa: E402
import codec_sim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
log = ROOT / "data" / "decode_fallback.txt"
lines = [l.split("\t") for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
lines = [l for l in lines if len(l) >= 2 and Path(l[0]).is_file()]   # skip wrapped message lines
paths = sorted({l[0] for l in lines})
print(f"log lines: {len(lines)}, unique files: {len(paths)}")
print("by folder:", dict(Counter(Path(p).parent.name for p in paths)))
print("error kinds:", dict(Counter(l[1][:60] for l in lines)))

rng = np.random.default_rng(0)
n_check = len(paths) if "--all" in sys.argv else min(15, len(paths))
sample = [paths[i] for i in rng.choice(len(paths), size=n_check, replace=False)]
quiet = n_check > 50
print(f"\n{'file':22s} {'bytes':>8s} {'header_n':>9s} {'decoded_n':>9s} {'ratio':>6s} ffmpeg_errors")
ok = 0
for p in sample:
    try:
        info = sf.info(p)
        hdr = info.frames
    except Exception:
        hdr = -1
    y = audio_io._ffmpeg_decode(p)
    err = subprocess.run([codec_sim.ffmpeg_bin(), "-v", "error", "-i", p, "-f", "null", "-"],
                         stderr=subprocess.PIPE).stderr.decode(errors="replace").strip()
    n_err = len(err.splitlines()) if err else 0
    ratio = len(y) / hdr if hdr > 0 else float("nan")
    ok += int(hdr > 0 and abs(ratio - 1) < 0.01 and n_err == 0)
    if quiet and not (hdr > 0 and abs(ratio - 1) < 0.01 and n_err == 0):
        print("PROBLEM:", p, hdr, len(y), n_err)
    if quiet:
        continue
    print(f"{Path(p).name:22s} {Path(p).stat().st_size:8d} {hdr:9d} {len(y):9d} {ratio:6.3f} {n_err}"
          + (f"  | {err.splitlines()[0][:70]}" if n_err else ""))
print(f"\nintact in sample: {ok}/{len(sample)}")
