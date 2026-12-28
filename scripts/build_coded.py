"""Create codec-processed copies of the study audio (resumable, parallel).

Plan
    train, dev_sel : one copy per codec family (codec and bitrate drawn per utterance
                     with a seed derived from the utterance id), used for augmentation
    eval19         : every codec at its middle bitrate (controlled test conditions)
    eval21, itw    : no copies; they already carry real channel conditions

Packet loss is not stored: it is applied on the fly with a per-utterance seed.

Usage
    python scripts/build_coded.py                 # all splits
    python scripts/build_coded.py --splits eval19 --workers 4
Outputs data/coded/<split>/<codec>/<utt_id>.flac and data/coded/<split>_coded.csv
"""
from __future__ import annotations

import argparse
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_io  # noqa: E402
import codec_sim as cs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 42


def utt_rng(utt_id: str, salt: str) -> np.random.Generator:
    return np.random.default_rng([SEED, zlib.crc32(f"{salt}|{utt_id}".encode())])


def plan(split: str, df: pd.DataFrame, codecs: list[str]) -> list[dict]:
    jobs = []
    for row in df.itertuples():
        if split in ("train", "dev_sel"):
            rng = utt_rng(row.utt_id, split)
            for fam in cs.FAMILIES:
                names = [c for c in cs.codecs_in([fam]) if c in codecs]
                if not names:
                    continue
                name = names[rng.integers(len(names))]
                brs = cs.CODECS[name].bitrates
                br = brs[rng.integers(len(brs))] if brs else None
                jobs.append(dict(utt_id=row.utt_id, src=row.path, codec=name, bitrate=br))
        elif split == "eval19":
            for name in codecs:
                brs = cs.CODECS[name].bitrates
                br = brs[len(brs) // 2] if brs else None
                jobs.append(dict(utt_id=row.utt_id, src=row.path, codec=name, bitrate=br))
    for j in jobs:
        j["family"] = cs.CODECS[j["codec"]].family
        j["path"] = f"coded/{split}/{j['codec']}/{j['utt_id']}.flac"
    return jobs


def run_job(job: dict) -> str | None:
    out = DATA / job["path"]
    if out.exists():
        return None
    try:
        x = audio_io.load(DATA / job["src"])
        y = cs.apply_codec(x, job["codec"], job["bitrate"])
        tmp = out.with_name(out.stem + ".tmp.flac")
        audio_io.save_flac(tmp, y)
        tmp.replace(out)
        return None
    except Exception as exc:
        return f"{job['utt_id']} {job['codec']}: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "dev_sel", "eval19"])
    ap.add_argument("--codecs", nargs="+", default=list(cs.CODECS), help="restrict codecs (testing)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    print("ffmpeg:", cs.ffmpeg_bin())
    missing = [c for c, ok in cs.check_codecs().items() if c in args.codecs and not ok]
    if missing:
        raise SystemExit(f"ffmpeg build lacks encoders for: {missing}")
    (DATA / "coded").mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        df = pd.read_csv(DATA / "splits" / f"{split}.csv")
        jobs = plan(split, df, args.codecs)
        errors = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for f in tqdm(as_completed(futs), total=len(futs), desc=split, ascii=True, mininterval=5):
                err = f.result()
                if err:
                    errors.append(err)
        print(f"[{split}] {len(jobs)} copies planned, {len(errors)} errors")
        for e in errors[:10]:
            print("   ", e)
        if errors:
            raise SystemExit("re-run the same command to retry the failed files")
        man = pd.DataFrame(jobs)[["utt_id", "codec", "family", "bitrate", "path"]]
        man.to_csv(DATA / "coded" / f"{split}_coded.csv", index=False)


if __name__ == "__main__":
    main()
