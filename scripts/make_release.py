"""Prepare the public code release (run on the machine that produced the results).

    python scripts/make_release.py

Writes, at the repository root:
    SHA256SUMS.txt   checksums of the split lists and of every results/*/*.csv
    ENVIRONMENT.txt  Python, package and ffmpeg versions, GPU name
and, in release/:
    scores_<detector>.zip  all runs' scores.npz, results*.csv and run.json, for the Zenodo archive
Nothing here uploads anything.
"""
from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
import zipfile
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codec_sim as cs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PKGS = ["torch", "torchaudio", "transformers", "numpy", "scipy", "pandas", "scikit-learn",
        "soundfile", "matplotlib", "tqdm"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = sorted((ROOT / "data" / "splits").glob("*.csv")) + sorted((ROOT / "results").glob("*/*.csv"))
    if not files:
        raise SystemExit("no split lists or results found")
    lines = [f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in files]
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    env = [f"python {platform.python_version()} ({platform.system()} {platform.release()})"]
    for p in PKGS:
        try:
            env.append(f"{p} {metadata.version(p)}")
        except metadata.PackageNotFoundError:
            env.append(f"{p} not installed")
    try:
        out = subprocess.run([cs.ffmpeg_bin(), "-version"], capture_output=True, text=True, timeout=30).stdout
        env.append(out.splitlines()[0] if out else "ffmpeg: no output")
    except Exception as e:  # noqa: BLE001
        env.append(f"ffmpeg: {type(e).__name__}")
    try:
        import torch
        env.append(f"gpu {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "gpu none")
    except Exception as e:  # noqa: BLE001
        env.append(f"gpu: {type(e).__name__}")
    (ROOT / "ENVIRONMENT.txt").write_text("\n".join(env) + "\n", encoding="utf-8")

    rel = ROOT / "release"
    rel.mkdir(exist_ok=True)
    for det_dir in sorted(p for p in (ROOT / "runs").iterdir() if p.is_dir()):
        keep = [f for pat in ("*/seed*/scores*.npz", "*/seed*/results*.csv", "*/seed*/run.json", "*/seed*/log.csv")
                for f in det_dir.glob(pat)]
        if not keep:
            continue
        zp = rel / f"scores_{det_dir.name}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(keep):
                z.write(f, f.relative_to(ROOT).as_posix())
        print(f"[ok] {zp.name}: {len(keep)} files, {zp.stat().st_size / 1e6:.1f} MB")
    print(f"[ok] SHA256SUMS.txt ({len(lines)} files), ENVIRONMENT.txt")
    print("\n".join(env))


if __name__ == "__main__":
    main()
