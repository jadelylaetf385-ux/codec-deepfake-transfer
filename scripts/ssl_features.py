"""Extract frozen self-supervised (SSL) speech representations once, for every
split / codec version / packet-loss condition used by the study.

For each utterance we keep the time-averaged hidden state of 13 transformer layers
(fp16), so the back-end can learn its own layer weighting. The SSL model is never
fine-tuned, which keeps memory within a 2 GB GPU.

    python scripts/ssl_features.py --model xlsr300m --time 50     # speed test only
    python scripts/ssl_features.py --model xlsr300m               # everything (resumable)

Output: data/ssl/<model>/<split>__<version>__<loss>.npy, shape (N, 13, D), float16.
<loss> is 0, 0.05, 0.1, 0.2 (fixed rate, eval) or rand (train/dev augmentation copy).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache  # noqa: E402
import codec_sim as cs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SSL_DIR = ROOT / "data" / "ssl"
SEED = 42
MODELS = {
    "xlsr300m": ("facebook/wav2vec2-xls-r-300m", list(range(0, 25, 2))),
    "w2v2base": ("facebook/wav2vec2-base", list(range(0, 13))),
}
EVAL_LOSS = (0.0, 0.05, 0.1, 0.2)
TRAIN_LOSS = (0.05, 0.10, 0.20)


def apply_loss(x: np.ndarray, utt: str, version: str, loss: str) -> np.ndarray:
    """Same per-utterance seeding as evaluate.py for fixed rates."""
    if loss in ("0", "0.0"):
        return x
    if loss == "rand":
        rng = np.random.default_rng([SEED, zlib.crc32(f"trainloss|{version}|{utt}".encode())])
        rate = TRAIN_LOSS[rng.integers(len(TRAIN_LOSS))]
    else:
        rate = float(loss)
        rng = np.random.default_rng([SEED, zlib.crc32(f"loss|{rate}|{utt}".encode())])
    y, _ = cs.packet_loss(x, rate, rng)
    return y


def plan() -> list[tuple[str, str, str]]:
    jobs = []
    fams = list(cs.FAMILIES)
    for v in ["clean"] + fams:
        jobs.append(("train", v, "0"))
        jobs.append(("train", v, "rand"))     # packet-loss copy, used by all_pl only
        jobs.append(("dev_sel", v, "0"))
    for v in ["clean"] + list(cs.CODECS):
        for r in EVAL_LOSS:
            jobs.append(("eval19", v, str(r)))
    jobs += [("eval21", "clean", "0"), ("itw", "clean", "0")]
    # bandwidth experiment (scripts/bandwidth.py build must run first)
    jobs += [("train", "BW", "0"), ("dev_sel", "BW", "0"),
             ("eval19", "lp4k", "0"), ("eval19", "tel", "0")]
    return jobs


class Extractor:
    def __init__(self, name: str, device):
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
        repo, self.layers = MODELS[name]
        fe = Wav2Vec2FeatureExtractor.from_pretrained(repo)
        self.normalize = bool(fe.do_normalize)
        self.model = Wav2Vec2Model.from_pretrained(repo).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, batch: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(batch).to(self.device)
        if self.normalize:
            x = (x - x.mean(dim=1, keepdim=True)) / torch.sqrt(x.var(dim=1, keepdim=True) + 1e-7)
        out = self.model(x, output_hidden_states=True)
        hs = torch.stack([out.hidden_states[i].mean(dim=1) for i in self.layers], dim=1)
        return hs.half().cpu().numpy()


def run_job(ext, model_name, split, version, loss, bs, limit=0):
    out_dir = SSL_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{split}__{version}__{loss}.npy"
    if out.exists() and not limit:
        return 0
    df = cache.split_table(split)
    arr = cache.get(split, version)
    n = len(df) if not limit else min(limit, len(df))
    tmp = out.with_name(out.stem + ".tmp.npy")
    prog = out.with_name(out.stem + ".progress.json")
    shape = (n, len(ext.layers), ext.model.config.hidden_size)
    if tmp.exists() and prog.exists() and not limit:
        feats = np.load(tmp, mmap_mode="r+")
        start = json.loads(prog.read_text())["done"]
    else:
        feats = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)
        start = 0
    t0 = time.time()
    for s in range(start, n, bs):
        idx = range(s, min(s + bs, n))
        batch = np.stack([apply_loss(arr[i].astype(np.float32) / 32768.0, df.utt_id[i], version, loss)
                          for i in idx]).astype(np.float32)
        feats[s:s + len(idx)] = ext(batch)
        if not limit and (s // bs) % 50 == 0:
            feats.flush()
            prog.write_text(json.dumps({"done": s + len(idx)}))
            rate = (s + len(idx) - start) / max(time.time() - t0, 1e-6)
            print(f"  {split}/{version}/loss={loss}: {s + len(idx)}/{n} ({rate:.1f} files/s)", flush=True)
    feats.flush()
    del feats
    if limit:
        tmp.unlink()
        return n / (time.time() - t0)
    tmp.replace(out)
    prog.unlink(missing_ok=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="xlsr300m")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--time", type=int, default=0, help="speed test on this many files")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext = Extractor(args.model, device)
    jobs = plan()
    if args.time:
        speed = run_job(ext, args.model, "dev_sel", "clean", "0", args.bs, limit=args.time)
        total = sum(len(cache.split_table(s)) for s, _, _ in jobs)
        mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
        print(f"[time] {speed:.2f} files/s, peak GPU {mem:.0f} MB -> "
              f"{total:,} files in about {total / speed / 3600:.1f} h")
        return
    for k, (split, version, loss) in enumerate(jobs, 1):
        print(f"[{k}/{len(jobs)}] {split} {version} loss={loss}", flush=True)
        run_job(ext, args.model, split, version, loss, args.bs)
    print("[done] all SSL features extracted")


if __name__ == "__main__":
    main()
