"""Print the software/hardware environment and fail loudly on anything missing."""
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

problems = []
print("python      :", sys.version.split()[0], platform.platform())

for mod in ("numpy", "scipy", "pandas", "soundfile", "sklearn", "tqdm"):
    try:
        m = __import__(mod)
        print(f"{mod:12s}:", getattr(m, "__version__", "ok"))
    except ImportError:
        problems.append(f"python package '{mod}' missing")

try:
    import torch
    import torchaudio
    print("torch       :", torch.__version__, "| torchaudio", torchaudio.__version__,
          "| built for CUDA", torch.version.cuda)
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
        a = torch.randn(2048, 2048, device="cuda")
        _ = (a @ a).sum().item()  # fails here if the wheel lacks kernels for this GPU
        print(f"gpu         : {name} | sm_{cap[0]}{cap[1]} | {mem:.1f} GB | matmul ok")
    else:
        problems.append("CUDA not available to PyTorch (install the cu128 wheel)")
except Exception as exc:
    problems.append(f"torch problem: {exc}")

ff = shutil.which("ffmpeg")
if ff is None:
    problems.append("ffmpeg not on PATH")
else:
    ver = subprocess.run([ff, "-version"], stdout=subprocess.PIPE).stdout.decode().splitlines()[0]
    print("ffmpeg      :", ver)
    import codec_sim
    for name, ok in codec_sim.check_codecs().items():
        print(f"  codec {name:6s}: {'ok' if ok else 'MISSING'}")
        if not ok:
            problems.append(f"ffmpeg encoder for {name} missing")

root = Path(__file__).resolve().parents[1]
free = shutil.disk_usage(root).free / 2**30
print(f"disk free   : {free:.1f} GB at {root.anchor}")
if free < 40:
    problems.append("less than 40 GB free on the project drive")

print("\nPROBLEMS:", "none" if not problems else "")
for p in problems:
    print("  -", p)
sys.exit(1 if problems else 0)
