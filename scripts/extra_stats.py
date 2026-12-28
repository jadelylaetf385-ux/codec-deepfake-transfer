"""Extra statistics for the paper (no new training or scoring; reads existing scores).

    python scripts/extra_stats.py --detector lcnn
    python scripts/extra_stats.py --detector ssl_xlsr300m

A) eval21 per transmission condition: EER contrasts no_NB - all, no_NB_bw - no_NB and
   no_NB_bw - all on each condition (alaw, ulaw, gsm, pstn, g722, opus, none).
B) Fixed operating point: bona fide rejection (BPCER), spoof acceptance (APCER) and their
   mean (HTER) at each run's clean-dev EER threshold, pooled over eval19 clean + 9 codecs,
   at each packet-loss rate; contrast all_pl - all.

Both use the same paired speaker-level bootstrap (1,000 resamples, mean over seeds) and
Holm correction within each group as aggregate.py.

Outputs in results/<detector>/: eval21_per_condition.csv, fixed_threshold.csv,
extra_contrasts.csv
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
import codec_sim as cs  # noqa: E402
import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 1000
LOSS = (0.0, 0.05, 0.1, 0.2)


def thresholds(detector):
    thr = {}
    for res in sorted((ROOT / "runs" / detector).glob("*/seed*/results.csv")):
        cfg, seed = res.parent.parent.name, int(res.parent.name[4:])
        thr[(cfg, seed)] = float(pd.read_csv(res, nrows=1).dev_threshold.iloc[0])
    return thr


def seeds_of(scores, *cfgs):
    s = None
    for c in cfgs:
        cs_ = {sd for (cc, sd) in scores if cc == c}
        s = cs_ if s is None else s & cs_
    return sorted(s or [])


def bootstrap(stat, spk, valid, rng):
    """Paired speaker-level bootstrap of a statistic stat(idx) -> float (a difference)."""
    groups = [np.flatnonzero(spk == s) for s in np.unique(spk)]
    point = stat(np.arange(len(spk)))
    reps = []
    for _ in range(N_BOOT):
        pick = rng.integers(len(groups), size=len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        if valid(idx):
            reps.append(stat(idx))
    reps = np.asarray(reps)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    p = 2 * min(np.mean(reps <= 0), np.mean(reps >= 0))
    return dict(diff_pp=100 * point, ci_lo_pp=100 * lo, ci_hi_pp=100 * hi, p_boot=min(1.0, p), n_boot=len(reps))


def part_a(scores, rng):
    df = cache.split_table("eval21")
    y_all = (df.label == "bonafide").astype(int).to_numpy()
    cond_all = df.condition.str.split("|").str[0].to_numpy()
    spk_all = df.speaker.astype(str).to_numpy()
    point_rows, out = [], []
    for c in sorted(set(cond_all)):
        m = np.flatnonzero(cond_all == c)
        y, spk = y_all[m], spk_all[m]
        for cfg in ("all", "no_NB", "no_NB_bw"):
            sd = seeds_of(scores, cfg)
            if sd:
                e = np.mean([metrics.eer(y, scores[(cfg, s)]["eval21|all"][m])[0] for s in sd])
                point_rows.append(dict(condition=c, config=cfg, eer_pct=100 * e, seeds=len(sd)))
        for a, b in (("no_NB", "all"), ("no_NB_bw", "no_NB"), ("no_NB_bw", "all")):
            sd = seeds_of(scores, a, b)
            if not sd:
                continue

            def stat(idx, a=a, b=b, sd=sd, m=m, y=y):
                ea = np.mean([metrics.eer(y[idx], scores[(a, s)]["eval21|all"][m][idx])[0] for s in sd])
                eb = np.mean([metrics.eer(y[idx], scores[(b, s)]["eval21|all"][m][idx])[0] for s in sd])
                return ea - eb

            r = bootstrap(stat, spk, lambda idx, y=y: len(set(y[idx])) == 2, rng)
            out.append(dict(group="E21", contrast=f"{a} - {b}", test=f"eval21 {c}", seeds=len(sd), **r))
    return pd.DataFrame(point_rows), out


def part_b(scores, thr, rng):
    ev = cache.split_table("eval19")
    y = (ev.label == "bonafide").astype(int).to_numpy()
    spk = ev.speaker.astype(str).to_numpy()
    versions = ["clean"] + list(cs.CODECS)

    def rates(cfg, s, rate, idx):
        t = thr[(cfg, s)]
        yy = y[idx]
        bp, ap = [], []
        for v in versions:
            sc = scores[(cfg, s)][f"eval19|{v}|{rate}"][idx]
            bp.append(np.mean(sc[yy == 1] < t))
            ap.append(np.mean(sc[yy == 0] >= t))
        return np.mean(bp), np.mean(ap)

    point_rows, out = [], []
    full = np.arange(len(y))
    for cfg in ("clean", "all", "all_pl"):
        sd = [s for s in seeds_of(scores, cfg) if (cfg, s) in thr]
        for rate in LOSS:
            if sd:
                r = np.array([rates(cfg, s, rate, full) for s in sd])
                point_rows.append(dict(config=cfg, loss=rate, bpcer_pct=100 * r[:, 0].mean(),
                                       apcer_pct=100 * r[:, 1].mean(), hter_pct=50 * r.sum(axis=1).mean(), seeds=len(sd)))
    sd = [s for s in seeds_of(scores, "all_pl", "all") if ("all_pl", s) in thr and ("all", s) in thr]
    if sd:
        for rate in LOSS:
            for name, k in (("BPCER", 0), ("APCER", 1), ("HTER", 2)):
                def stat(idx, rate=rate, k=k):
                    vals = []
                    for cfg in ("all_pl", "all"):
                        r = np.array([rates(cfg, s, rate, idx) for s in sd])
                        r = np.c_[r, r.mean(axis=1)]
                        vals.append(r[:, k].mean())
                    return vals[0] - vals[1]

                r = bootstrap(stat, spk, lambda idx: len(set(y[idx])) == 2, rng)
                out.append(dict(group=f"THR_{name}", contrast="all_pl - all", test=f"eval19 pooled loss {rate}",
                                seeds=len(sd), **r))
    return pd.DataFrame(point_rows), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    args = ap.parse_args()
    _, scores = aggregate.load_runs(args.detector)
    thr = thresholds(args.detector)
    rng = np.random.default_rng(7)
    out_dir = ROOT / "results" / args.detector
    out_dir.mkdir(parents=True, exist_ok=True)

    pa, ca = part_a(scores, rng)
    pb, cb = part_b(scores, thr, rng)
    c = pd.DataFrame(ca + cb)
    c["p_holm"] = np.nan
    for g, idx in c.groupby("group").groups.items():
        c.loc[idx, "p_holm"] = aggregate.holm(c.loc[idx, "p_boot"].to_numpy())
    c["significant_holm"] = c.p_holm < 0.05

    pa.round(3).to_csv(out_dir / "eval21_per_condition.csv", index=False)
    pb.round(3).to_csv(out_dir / "fixed_threshold.csv", index=False)
    c.round(3).to_csv(out_dir / "extra_contrasts.csv", index=False)
    pd.set_option("display.width", 200)
    print("eval21 per condition, EER (%):\n",
          pa.pivot(index="condition", columns="config", values="eer_pct").round(2).to_string())
    print("\nFixed threshold (clean-dev EER point), eval19 pooled, %:\n", pb.round(2).to_string(index=False))
    print("\nContrasts (pp, 95% speaker bootstrap CI, Holm within group):\n", c.round(2).to_string(index=False))
    print(f"\n[ok] written to {out_dir}")


if __name__ == "__main__":
    main()
