"""Back-end on frozen SSL features: learnable layer weighting + small MLP.
Same configurations, seeds, model selection and test conditions as train.py/evaluate.py.

    python scripts/train_ssl.py --model xlsr300m --config no_VOIP --seed 1
    python scripts/train_ssl.py --model xlsr300m --all            # every config x seed

Outputs runs/ssl_<model>/<config>/seed<k>/: best.pt, log.csv, results.csv, scores.npz, run.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache  # noqa: E402
import codec_sim as cs  # noqa: E402
import metrics  # noqa: E402
from evaluate import row  # noqa: E402
from ssl_features import EVAL_LOSS, SSL_DIR  # noqa: E402
from train import allowed_families, set_seed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ["clean", "all", "no_NB", "no_WB", "no_VOIP", "no_MEDIA", "all_pl", "no_NB_bw"]


class Backend(nn.Module):
    def __init__(self, n_layers: int, dim: int, hidden: int = 256, p: float = 0.3):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(p), nn.Linear(dim, hidden),
                                 nn.GELU(), nn.Dropout(p), nn.Linear(hidden, 2))

    def forward(self, x):                      # x: (B, L, D)
        a = torch.softmax(self.w, dim=0)
        return self.net((x * a[None, :, None]).sum(dim=1))


def load(model, split, version, loss):
    return np.load(SSL_DIR / model / f"{split}__{version}__{loss}.npy", mmap_mode="r")


@torch.no_grad()
def scores(net, x, device, bs=512):
    net.eval()
    out = []
    for s in range(0, len(x), bs):
        lg = net(torch.from_numpy(np.asarray(x[s:s + bs], dtype=np.float32)).to(device))
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)


def run(args, config, seed):
    out = ROOT / "runs" / f"ssl_{args.model}" / config / f"seed{seed}"
    if (out / "run.json").exists():
        print(f"[skip] {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fams = allowed_families(config)
    p_loss = 0.5 if config == "all_pl" else 0.0

    tr = cache.split_table("train")
    y = torch.tensor((tr.label == "bonafide").astype(int).to_numpy())
    versions = ["clean"] + fams
    feats = {(v, l): torch.from_numpy(np.asarray(load(args.model, "train", v, l), dtype=np.float16))
             for v in versions for l in (["0", "rand"] if p_loss else ["0"])}
    n, n_layers, dim = feats[("clean", "0")].shape

    dev = cache.split_table("dev_sel")
    y_dev = (dev.label == "bonafide").astype(int).to_numpy()
    dev_x = [load(args.model, "dev_sel", v, "0") for v in versions]

    net = Backend(n_layers, dim).to(device)
    pos = y.float().mean().item()
    crit = nn.CrossEntropyLoss(weight=torch.tensor([pos, 1 - pos], device=device))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (n // args.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=args.lr / 20)
    gen = torch.Generator().manual_seed(seed)
    best, hist = float("inf"), []
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(n, generator=gen)
        # per-utterance choice of codec version and packet loss for this epoch
        vi = torch.zeros(n, dtype=torch.long)
        if fams:
            aug = torch.rand(n, generator=gen) < args.p_aug
            vi[aug] = 1 + torch.randint(len(fams), (int(aug.sum()),), generator=gen)
        li = (torch.rand(n, generator=gen) < p_loss).long()
        tot = 0.0
        for s in range(0, n - args.bs + 1, args.bs):
            idx = perm[s:s + args.bs]
            xb = torch.stack([feats[(versions[vi[i]], "rand" if li[i] else "0")][i] for i in idx.tolist()])
            xb, yb = xb.float().to(device), y[idx].to(device)
            loss = crit(net(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        e = metrics.eer(np.tile(y_dev, len(dev_x)), np.concatenate([scores(net, d, device) for d in dev_x]))[0]
        hist.append(dict(epoch=ep, loss=tot / n, dev_eer=e))
        if e < best:
            best = e
            torch.save(net.state_dict(), out / "best.pt")
    pd.DataFrame(hist).to_csv(out / "log.csv", index=False)

    net.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    s_dev = scores(net, load(args.model, "dev_sel", "clean", "0"), device)
    _, thr = metrics.eer(y_dev, s_dev)
    raw, rows = {"dev_sel|clean": s_dev}, []
    ev = cache.split_table("eval19")
    ye = (ev.label == "bonafide").astype(int).to_numpy()
    for v in ["clean"] + list(cs.CODECS):
        fam = "none" if v == "clean" else cs.CODECS[v].family
        for r in EVAL_LOSS:
            s = scores(net, load(args.model, "eval19", v, str(r)), device)
            raw[f"eval19|{v}|{r}"] = s
            rows.append(row("eval19", v, v, fam, r, ye, s, thr))
    for split in ("eval21", "itw"):
        df = cache.split_table(split)
        yy = (df.label == "bonafide").astype(int).to_numpy()
        s = scores(net, load(args.model, split, "clean", "0"), device)
        raw[f"{split}|all"] = s
        rows.append(row(split, "pooled", "mixed", "real", 0.0, yy, s, thr))
        if split == "eval21":
            codec = df.condition.str.split("|").str[0].to_numpy()
            for c in sorted(set(codec)):
                m = codec == c
                rows.append(row(split, c, c, "real", 0.0, yy[m], s[m], thr))
    np.savez_compressed(out / "scores.npz", **raw)
    res = pd.DataFrame(rows)
    res.insert(0, "dev_threshold", thr)
    res.to_csv(out / "results.csv", index=False)
    layer_w = torch.softmax(net.w.detach().cpu(), 0).numpy().round(4).tolist()
    (out / "run.json").write_text(json.dumps(dict(model=args.model, config=config, seed=seed,
                                                  families=fams, p_loss=p_loss, best_dev_eer=best,
                                                  layer_weights=layer_w, epochs=args.epochs,
                                                  params=sum(p.numel() for p in net.parameters())), indent=2))
    c = res[(res.split == "eval19") & (res.condition == "clean") & (res.loss == 0)].eer.iloc[0]
    print(f"[done] {config} seed {seed}: dev {100*best:.2f}% | eval19 clean {100*c:.2f}% | "
          f"eval21 {100*res[(res.split=='eval21')&(res.condition=='pooled')].eer.iloc[0]:.2f}% | "
          f"itw {100*res[res.split=='itw'].eer.iloc[0]:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlsr300m")
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--all", action="store_true", help="all configs, seeds 1-3")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--p_aug", type=float, default=0.8)
    args = ap.parse_args()
    if args.all:
        for seed in (1, 2, 3):
            for cfg in CONFIGS:
                run(args, cfg, seed)
    else:
        run(args, args.config, args.seed)


if __name__ == "__main__":
    main()
