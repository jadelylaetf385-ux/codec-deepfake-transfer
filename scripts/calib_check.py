"""Does the pooled ASVspoof 2021 gap come from score offsets between channels?

    python scripts/calib_check.py --detector lcnn
    python scripts/calib_check.py --detector ssl_xlsr300m

Scores of each eval21 transmission condition are z-normalised with that condition's own
mean and standard deviation over all its trials (label-free, a simple channel-aware
calibration). The pooled EER is then recomputed. If the gap between configurations
shrinks after this normalisation, it was mostly an offset between channels.
Contrasts use the same paired speaker-level bootstrap (1,000 resamples, mean over seeds)
with Holm correction within each normalisation.

Output: results/<detector>/calibration_check.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate  # noqa: E402
import cache  # noqa: E402
import metrics  # noqa: E402
from extra_stats import bootstrap, seeds_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFGS = ("all", "no_NB", "no_NB_bw")
PAIRS = (("no_NB", "all"), ("no_NB_bw", "no_NB"), ("no_NB_bw", "all"))


def znorm(s, cond):
    out = np.empty_like(s, dtype=np.float64)
    for c in np.unique(cond):
        m = cond == c
        sd = s[m].std()
        out[m] = (s[m] - s[m].mean()) / (sd if sd > 0 else 1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    args = ap.parse_args()
    _, scores = aggregate.load_runs(args.detector)
    df = cache.split_table("eval21")
    y = (df.label == "bonafide").astype(int).to_numpy()
    cond = df.condition.str.split("|").str[0].to_numpy()
    spk = df.speaker.astype(str).to_numpy()
    rng = np.random.default_rng(11)

    rows = []
    for norm in ("raw", "per-condition z-norm"):
        def get(cfg, s, idx=None):
            v = scores[(cfg, s)]["eval21|all"]
            v = v if norm == "raw" else znorm(v, cond)
            return v if idx is None else v[idx]

        for cfg in CFGS:
            sd = seeds_of(scores, cfg)
            if sd:
                e = np.mean([metrics.eer(y, get(cfg, s))[0] for s in sd])
                rows.append(dict(normalisation=norm, kind="EER", config=cfg, value_pct=100 * e, seeds=len(sd)))
        block = []
        for a, b in PAIRS:
            sd = seeds_of(scores, a, b)
            if not sd:
                continue

            def stat(idx, a=a, b=b, sd=sd):
                ea = np.mean([metrics.eer(y[idx], get(a, s, idx))[0] for s in sd])
                eb = np.mean([metrics.eer(y[idx], get(b, s, idx))[0] for s in sd])
                return ea - eb

            r = bootstrap(stat, spk, lambda idx: len(set(y[idx])) == 2, rng)
            block.append(dict(normalisation=norm, kind="contrast", config=f"{a} - {b}", seeds=len(sd), **r))
        if block:
            p = aggregate.holm(np.array([r["p_boot"] for r in block]))
            for r, ph in zip(block, p):
                r["p_holm"] = ph
                r["significant_holm"] = ph < 0.05
            rows += block

    out = pd.DataFrame(rows)
    path = ROOT / "results" / args.detector / "calibration_check.csv"
    out.round(3).to_csv(path, index=False)
    pd.set_option("display.width", 200)
    print(out.round(2).to_string(index=False))
    print(f"\n[ok] written to {path}")


if __name__ == "__main__":
    main()
