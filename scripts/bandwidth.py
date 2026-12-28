"""Bandwidth experiment: is it the 4 kHz band limit, not the codec, that fails to transfer?

Two codec-free band-limiting operators:
    lp4k : 16 kHz -> 8 kHz -> 16 kHz polyphase resampling (anti-aliasing low-pass at 4 kHz)
    tel  : 300-3400 Hz zero-phase Butterworth band-pass (the classic telephone band)

Commands
    python scripts/bandwidth.py build                       # copies for train/dev (lp4k, family BW) and eval19 (lp4k, tel)
    python scripts/bandwidth.py score --detector lcnn       # score finished LCNN runs on eval19 lp4k / tel
    python scripts/bandwidth.py score --detector ssl_xlsr300m
Outputs: data/coded/<split>/<lp4k|tel>/*.flac (+ rows in data/coded/<split>_coded.csv),
         per run: results_bw.csv and scores_bw.npz
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_io  # noqa: E402
import cache  # noqa: E402
import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SR = audio_io.SR
_TEL = butter(8, [300, 3400], btype="bandpass", fs=SR, output="sos")


def lp4k(x: np.ndarray) -> np.ndarray:
    y = resample_poly(resample_poly(x, 1, 2), 2, 1)
    return audio_io.fix_length(y.astype(np.float32), len(x))


def tel(x: np.ndarray) -> np.ndarray:
    return sosfiltfilt(_TEL, x).astype(np.float32)


OPS = {"lp4k": lp4k, "tel": tel}


def _job(args):
    src, dst, op = args
    out = DATA / dst
    if out.exists():
        return
    x = audio_io.load(DATA / src)
    audio_io.save_flac(out, OPS[op](x))


def build(workers: int) -> None:
    plan = {"train": [("lp4k", "BW")], "dev_sel": [("lp4k", "BW")],
            "eval19": [("lp4k", "BW"), ("tel", "BW_tel")]}
    for split, ops in plan.items():
        df = pd.read_csv(DATA / "splits" / f"{split}.csv")
        man_path = DATA / "coded" / f"{split}_coded.csv"
        man = pd.read_csv(man_path)
        rows, jobs = [], []
        for op, fam in ops:
            for r in df.itertuples():
                dst = f"coded/{split}/{op}/{r.utt_id}.flac"
                jobs.append((r.path, dst, op))
                rows.append(dict(utt_id=r.utt_id, codec=op, family=fam, bitrate=np.nan, path=dst))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(tqdm(ex.map(_job, jobs, chunksize=64), total=len(jobs), desc=split, ascii=True, mininterval=5))
        man = man[~man.codec.isin([op for op, _ in ops])]
        pd.concat([man, pd.DataFrame(rows)], ignore_index=True).to_csv(man_path, index=False)
        print(f"[{split}] {len(jobs)} band-limited copies")


def _row(name, y, s, thr):
    bpcer, apcer = metrics.error_rates_at(y, s, thr)
    return dict(split="eval19", condition=name, codec=name, family="BW", loss=0.0, n=len(y),
                eer=metrics.eer(y, s)[0], auc=metrics.auc(y, s),
                det_at_1=metrics.spoof_detection_at_fpr(y, s, 0.01),
                det_at_5=metrics.spoof_detection_at_fpr(y, s, 0.05),
                bona_reject_at_dev_thr=bpcer, spoof_accept_at_dev_thr=apcer, dev_threshold=thr)


def score(detector: str, bs: int) -> None:
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev = cache.split_table("eval19")
    y = (ev.label == "bonafide").astype(int).to_numpy()
    runs = sorted(p.parent for p in (ROOT / "runs" / detector).glob("*/seed*/results.csv"))
    if not runs:
        raise SystemExit("no evaluated runs found")
    for run in runs:
        if (run / "results_bw.csv").exists():
            print(f"[skip] {run}")
            continue
        thr = float(pd.read_csv(run / "results.csv").dev_threshold.iloc[0])
        raw, rows = {}, []
        if detector.startswith("ssl_"):
            import train_ssl
            model = detector[4:]
            x0 = train_ssl.load(model, "eval19", "lp4k", "0")
            net = train_ssl.Backend(x0.shape[1], x0.shape[2]).to(device)
            net.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
            for op in OPS:
                s = train_ssl.scores(net, train_ssl.load(model, "eval19", op, "0"), device)
                raw[f"eval19|{op}|0.0"] = s
                rows.append(_row(op, y, s, thr))
        else:
            import detectors
            import evaluate
            net = detectors.build(detector).to(device)
            net.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
            net.eval()
            for op in OPS:
                arr = cache.get("eval19", op).astype(np.float32) / 32768.0
                s = evaluate.score(net, arr, device, bs)
                raw[f"eval19|{op}|0.0"] = s
                rows.append(_row(op, y, s, thr))
        np.savez_compressed(run / "scores_bw.npz", **raw)
        pd.DataFrame(rows).to_csv(run / "results_bw.csv", index=False)
        print(f"[ok] {run.parent.name}/{run.name}: lp4k {100*rows[0]['eer']:.2f}%  tel {100*rows[1]['eer']:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    ap.add_argument("--detector")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.workers)
    else:
        if not a.detector:
            raise SystemExit("--detector is required for score")
        score(a.detector, a.bs)


if __name__ == "__main__":
    main()
