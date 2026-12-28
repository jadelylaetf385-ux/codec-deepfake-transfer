"""Score finished runs on all test conditions.

Conditions
    eval19 : clean + 9 codecs (middle bitrate) x packet loss {0, 5, 10, 20 %}
    eval21 : real VoIP / PSTN transmission (per codec condition)
    itw    : In-the-Wild
The operating threshold is the EER threshold of the clean dev set (fixed before testing).

    python scripts/evaluate.py --detector lcnn          # every finished lcnn run
Outputs per run: scores.npz (all raw scores) and results.csv (one row per condition).
Runs that already have results.csv are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache  # noqa: E402
import codec_sim as cs  # noqa: E402
import detectors  # noqa: E402
import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOSS = (0.0, 0.05, 0.10, 0.20)
SEED = 42


def lossy(arr: np.ndarray, utt_ids, rate: float) -> np.ndarray:
    if rate == 0:
        return arr.astype(np.float32) / 32768.0
    out = np.empty(arr.shape, dtype=np.float32)
    for k, (x, u) in enumerate(zip(arr, utt_ids)):
        rng = np.random.default_rng([SEED, zlib.crc32(f"loss|{rate}|{u}".encode())])
        out[k], _ = cs.packet_loss(x.astype(np.float32) / 32768.0, rate, rng)
    return out


@torch.no_grad()
def score(model, x: np.ndarray, device, bs) -> np.ndarray:
    out = []
    for s in range(0, len(x), bs):
        lg = model(torch.from_numpy(x[s:s + bs]).to(device)).float()
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)


def row(split, cond, codec, family, loss, y, s, thr):
    if len(set(y)) < 2:
        raise ValueError(f"{split}/{cond}: needs both bona fide and spoofed trials")
    bpcer, apcer = metrics.error_rates_at(y, s, thr)
    return dict(split=split, condition=cond, codec=codec, family=family, loss=loss, n=len(y),
                eer=metrics.eer(y, s)[0], auc=metrics.auc(y, s),
                det_at_1=metrics.spoof_detection_at_fpr(y, s, 0.01),
                det_at_5=metrics.spoof_detection_at_fpr(y, s, 0.05),
                bona_reject_at_dev_thr=bpcer, spoof_accept_at_dev_thr=apcer)


def evaluate_run(run: Path, detector: str, device, bs: int) -> None:
    model = detectors.build(detector).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=True))
    model.eval()
    raw, rows = {}, []

    dev = cache.split_table("dev_sel")
    y_dev = (dev.label == "bonafide").astype(int).to_numpy()
    s_dev = score(model, cache.get("dev_sel", "clean").astype(np.float32) / 32768.0, device, bs)
    _, thr = metrics.eer(y_dev, s_dev)
    raw["dev_sel|clean"] = s_dev

    ev = cache.split_table("eval19")
    y = (ev.label == "bonafide").astype(int).to_numpy()
    for version in ["clean"] + list(cs.CODECS):
        arr = cache.get("eval19", version)
        fam = "none" if version == "clean" else cs.CODECS[version].family
        for rate in tqdm(LOSS, desc=f"{run.parent.name}/{run.name} eval19 {version}", ascii=True, mininterval=5):
            s = score(model, lossy(arr, ev.utt_id, rate), device, bs)
            raw[f"eval19|{version}|{rate}"] = s
            rows.append(row("eval19", version, version, fam, rate, y, s, thr))

    for split in ("eval21", "itw"):
        df = cache.split_table(split)
        yy = (df.label == "bonafide").astype(int).to_numpy()
        s = score(model, cache.get(split, "clean").astype(np.float32) / 32768.0, device, bs)
        raw[f"{split}|all"] = s
        rows.append(row(split, "pooled", "mixed", "real", 0.0, yy, s, thr))
        if split == "eval21":
            codec = df.condition.str.split("|").str[0].to_numpy()
            for c in sorted(set(codec)):
                m = codec == c
                rows.append(row(split, c, c, "real", 0.0, yy[m], s[m], thr))

    np.savez_compressed(run / "scores.npz", **raw)
    res = pd.DataFrame(rows)
    res.insert(0, "dev_threshold", thr)
    res.to_csv(run / "results.csv", index=False)
    clean = res[(res.split == "eval19") & (res.condition == "clean") & (res.loss == 0)].eer.iloc[0]
    print(f"[ok] {run}: eval19 clean EER {100*clean:.2f}%, "
          f"eval21 {100*res[(res.split=='eval21')&(res.condition=='pooled')].eer.iloc[0]:.2f}%, "
          f"itw {100*res[res.split=='itw'].eer.iloc[0]:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = sorted(p.parent for p in (ROOT / "runs" / args.detector).glob("*/seed*/run.json"))
    if not runs:
        raise SystemExit("no finished runs found")
    for run in runs:
        if (run / "results.csv").exists() and not args.force:
            print(f"[skip] {run}")
            continue
        evaluate_run(run, args.detector, device, args.bs)


if __name__ == "__main__":
    main()
