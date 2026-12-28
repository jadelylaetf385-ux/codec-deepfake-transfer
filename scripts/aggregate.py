"""Aggregate finished runs into the paper's tables, figures and statistics.

    python scripts/aggregate.py --detector lcnn
    python scripts/aggregate.py --detector ssl_xlsr300m

Outputs in results/<detector>/:
    summary.csv            mean and sd over seeds for every config x condition
    transfer_matrix.csv    EER (%) of each held-out-family model on each codec family
    transfer_matrix.png    heatmap of the same
    packet_loss.png        EER vs packet-loss rate per config
    contrasts.csv          paired speaker-level bootstrap CIs for the key comparisons
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache  # noqa: E402
import codec_sim as cs  # noqa: E402
import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAMS = list(cs.FAMILIES)
CONFIGS = ["clean", "all", "no_NB", "no_WB", "no_VOIP", "no_MEDIA", "all_pl", "no_NB_bw"]
N_BOOT = 1000


def load_runs(detector):
    rows, scores = [], {}
    for res in sorted((ROOT / "runs" / detector).glob("*/seed*/results.csv")):
        cfg, seed = res.parent.parent.name, int(res.parent.name[4:])
        df = pd.read_csv(res)
        df["config"], df["seed"] = cfg, seed
        rows.append(df)
        scores[(cfg, seed)] = dict(np.load(res.parent / "scores.npz"))
        bw = res.parent / "results_bw.csv"
        if bw.exists():
            b = pd.read_csv(bw)
            b["config"], b["seed"] = cfg, seed
            rows.append(b)
            scores[(cfg, seed)].update(dict(np.load(res.parent / "scores_bw.npz")))
    if not rows:
        raise SystemExit("no evaluated runs found")
    return pd.concat(rows, ignore_index=True), scores


def summary(res):
    key = ["config", "split", "condition", "family", "loss"]
    agg = res.groupby(key).agg(eer_mean=("eer", "mean"), eer_sd=("eer", "std"), n_seeds=("seed", "nunique"),
                               auc_mean=("auc", "mean"), det1_mean=("det_at_1", "mean"),
                               bona_rej_mean=("bona_reject_at_dev_thr", "mean"),
                               spoof_acc_mean=("spoof_accept_at_dev_thr", "mean")).reset_index()
    return agg


def transfer_matrix(res):
    ev = res[(res.split == "eval19") & (res.loss == 0) & (res.family.isin(FAMS))]
    rows = {}
    for cfg in [c for c in CONFIGS if c in set(ev.config)]:
        sub = ev[ev.config == cfg]
        # mean over codecs of a family, then over seeds
        per_seed = sub.groupby(["seed", "family"]).eer.mean().unstack()
        rows[cfg] = (100 * per_seed.mean()).reindex(FAMS)
    return pd.DataFrame(rows).T


def plot_matrix(tm, path, title):
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    im = ax.imshow(tm.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(tm.shape[1]), tm.columns)
    ax.set_yticks(range(tm.shape[0]), tm.index)
    ax.set_xlabel("Test codec family (eval19, no packet loss)")
    ax.set_ylabel("Training configuration")
    for i in range(tm.shape[0]):
        for j in range(tm.shape[1]):
            v = tm.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if v > np.nanmean(tm.values) else "black")
    fig.colorbar(im, ax=ax, label="EER (%)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loss(res, path, title):
    ev = res[(res.split == "eval19") & (res.family != "BW")]
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
    for cfg in [c for c in CONFIGS if c in set(ev.config)]:
        g = ev[ev.config == cfg].groupby(["seed", "loss"]).eer.mean().unstack()
        m, s = 100 * g.mean(), 100 * g.std().fillna(0)
        ax.errorbar(100 * m.index.values, m.values, yerr=s.values, marker="o", ms=3, capsize=2, label=cfg)
    ax.set_xlabel("Packet loss rate (%)")
    ax.set_ylabel("EER (%), mean over all eval19 conditions")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def boot_diff(scores, split_df, key_a, key_b, cfg_a, cfg_b, rng):
    """Paired speaker-level bootstrap of mean-over-seeds EER(a) - EER(b)."""
    seeds = sorted({s for (c, s) in scores if c == cfg_a} & {s for (c, s) in scores if c == cfg_b})
    if not seeds:
        return None
    y = (split_df.label == "bonafide").astype(int).to_numpy()
    spk = split_df.speaker.astype(str).to_numpy()
    groups = [np.flatnonzero(spk == s) for s in np.unique(spk)]

    def stat(idx):
        ea = np.mean([metrics.eer(y[idx], scores[(cfg_a, s)][key_a][idx])[0] for s in seeds])
        eb = np.mean([metrics.eer(y[idx], scores[(cfg_b, s)][key_b][idx])[0] for s in seeds])
        return ea - eb

    full = np.arange(len(y))
    point = stat(full)
    reps = []
    for _ in range(N_BOOT):
        pick = rng.integers(len(groups), size=len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        if len(set(y[idx])) < 2:
            continue
        reps.append(stat(idx))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    p = 2 * min(np.mean(np.array(reps) <= 0), np.mean(np.array(reps) >= 0))
    return dict(diff_pp=100 * point, ci_lo_pp=100 * lo, ci_hi_pp=100 * hi, p_boot=min(1.0, p), seeds=len(seeds))


def contrasts(scores):
    rng = np.random.default_rng(42)
    ev19 = cache.split_table("eval19")
    out = []
    # 1) cost of not seeing a family: no_F vs all, on each codec of F
    for fam in FAMS:
        for codec in cs.codecs_in([fam]):
            k = f"eval19|{codec}|0.0"
            r = boot_diff(scores, ev19, k, k, f"no_{fam}", "all", rng)
            if r:
                out.append(dict(group="RQ1", contrast=f"no_{fam} - all", test=f"eval19 {codec}", **r))
    # 1b) the same leave-one-family-out contrasts on real channels (pooled)
    for split in ("eval21", "itw"):
        df_real = cache.split_table(split)
        for fam in FAMS:
            r = boot_diff(scores, df_real, f"{split}|all", f"{split}|all", f"no_{fam}", "all", rng)
            if r:
                out.append(dict(group="RQ1", contrast=f"no_{fam} - all", test=split, **r))
    # 2) benefit of packet-loss training: all_pl vs all at each loss rate (all codecs pooled per rate)
    for rate in (0.0, 0.05, 0.1, 0.2):
        for codec in ["clean"] + list(cs.CODECS):
            k = f"eval19|{codec}|{rate}"
            r = boot_diff(scores, ev19, k, k, "all_pl", "all", rng)
            if r and codec in ("clean", "opus", "amrnb"):
                out.append(dict(group="RQ2", contrast="all_pl - all", test=f"eval19 {codec} loss {rate}", **r))
    # 4) bandwidth: is the NB failure a 4 kHz band-limit effect, and does codec-free band limiting fix it?
    have_bw = any("eval19|lp4k|0.0" in v for v in scores.values())
    if have_bw:
        for op in ("lp4k", "tel"):
            k = f"eval19|{op}|0.0"
            for a, b in (("no_NB", "all"), ("no_NB_bw", "no_NB")):
                r = boot_diff(scores, ev19, k, k, a, b, rng)
                if r:
                    out.append(dict(group="RQ4", contrast=f"{a} - {b}", test=f"eval19 {op}", **r))
        for codec in cs.codecs_in(["NB"]):
            k = f"eval19|{codec}|0.0"
            for a, b in (("no_NB_bw", "no_NB"), ("no_NB_bw", "all")):
                r = boot_diff(scores, ev19, k, k, a, b, rng)
                if r:
                    out.append(dict(group="RQ4", contrast=f"{a} - {b}", test=f"eval19 {codec}", **r))
        e21 = cache.split_table("eval21")
        for a, b in (("no_NB_bw", "no_NB"), ("no_NB_bw", "all")):
            r = boot_diff(scores, e21, "eval21|all", "eval21|all", a, b, rng)
            if r:
                out.append(dict(group="RQ4", contrast=f"{a} - {b}", test="eval21", **r))
    # 3) real channels: augmentation vs clean training
    for split in ("eval21", "itw"):
        df = cache.split_table(split)
        for a, b in (("all", "clean"), ("all_pl", "clean"), ("all_pl", "all")):
            r = boot_diff(scores, df, f"{split}|all", f"{split}|all", a, b, rng)
            if r:
                out.append(dict(group="RQ3", contrast=f"{a} - {b}", test=split, **r))
    df = pd.DataFrame(out)
    df["p_holm"] = np.nan
    for g, idx in df.groupby("group").groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_boot"].to_numpy())
    df["significant_holm"] = df["p_holm"] < 0.05
    return df


def holm(p):
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--no_boot", action="store_true")
    args = ap.parse_args()
    res, scores = load_runs(args.detector)
    out = ROOT / "results" / args.detector
    out.mkdir(parents=True, exist_ok=True)
    summary(res).to_csv(out / "summary.csv", index=False)
    tm = transfer_matrix(res)
    tm.round(2).to_csv(out / "transfer_matrix.csv")
    plot_matrix(tm, out / "transfer_matrix.png", args.detector)
    plot_loss(res, out / "packet_loss.png", args.detector)
    print("Transfer matrix, EER (%):\n", tm.round(2).to_string())
    real = res[res.split.isin(["eval21", "itw"]) & (res.condition == "pooled")]
    bw = res[(res.split == "eval19") & (res.family == "BW")]
    if len(bw):
        t = (100 * bw.groupby(["config", "condition"]).eer.mean().unstack()).round(2)
        t.to_csv(out / "bandwidth.csv")
        print("\nCodec-free band limiting (eval19), EER (%):\n", t.to_string())
    print("\nReal channels, EER (%) mean over seeds:\n",
          (100 * real.groupby(["config", "split"]).eer.mean().unstack()).round(2).to_string())
    if not args.no_boot:
        c = contrasts(scores)
        c.round(3).to_csv(out / "contrasts.csv", index=False)
        print("\nContrasts (percentage points, 95% speaker bootstrap CI):\n", c.round(2).to_string(index=False))
    print(f"\n[ok] written to {out}")


if __name__ == "__main__":
    main()
