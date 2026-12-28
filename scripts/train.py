"""Train one detector under one codec-family configuration and seed.

Configurations (which coded copies may be used for augmentation):
    clean     no codec augmentation
    all       all four families (NB, WB, VOIP, MEDIA)
    no_<FAM>  all families except one (leave-one-family-out)
    all_pl    all families + on-the-fly packet loss (5/10/20 %)

Examples
    python scripts/train.py --detector lcnn --config no_VOIP --seed 1
    python scripts/train.py --detector aasist_l --config clean --seed 1 --max_steps 100   # timing pilot

Outputs runs/<detector>/<config>/seed<k>/: best.pt (lowest dev EER), last.pt (resume),
log.csv, run.json (written only when training finished).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache  # noqa: E402
import codec_sim as cs  # noqa: E402
import detectors  # noqa: E402
import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAMS = list(cs.FAMILIES)
LOSS_RATES = (0.05, 0.10, 0.20)
USE_AMP = False


def allowed_families(config: str) -> list[str]:
    if config == "clean":
        return []
    if config in ("all", "all_pl"):
        return FAMS
    if config == "no_NB_bw":      # NB codecs withheld, replaced by codec-free 4 kHz band limiting
        return ["WB", "VOIP", "MEDIA", "BW"]
    if config.startswith("no_") and config[3:] in FAMS:
        return [f for f in FAMS if f != config[3:]]
    raise ValueError(config)


class TrainSet(Dataset):
    def __init__(self, split, families, p_aug, p_loss, seed):
        self.df = cache.split_table(split)
        self.labels = (self.df["label"] == "bonafide").astype(np.int64).to_numpy()
        self.versions = ["clean"] + list(families)
        for v in self.versions:          # build caches in the main process
            cache.get(split, v)
        self.split, self.families = split, list(families)
        self.p_aug, self.p_loss, self.seed = p_aug, p_loss, seed
        self._arrays = None
        self.epoch = 0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        if self._arrays is None:          # open memmaps lazily inside each worker
            self._arrays = {v: cache.get(self.split, v) for v in self.versions}
        rng = np.random.default_rng([self.seed, self.epoch, i])
        v = "clean"
        if self.families and rng.random() < self.p_aug:
            v = self.families[rng.integers(len(self.families))]
        x = self._arrays[v][i].astype(np.float32) / 32768.0
        if self.p_loss > 0 and rng.random() < self.p_loss:
            x, _ = cs.packet_loss(x, LOSS_RATES[rng.integers(len(LOSS_RATES))], rng)
        return torch.from_numpy(np.ascontiguousarray(x)), self.labels[i]


@torch.no_grad()
def score_array(model, arr, device, bs) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(arr), bs):
        x = torch.from_numpy(arr[s:s + bs].astype(np.float32) / 32768.0).to(device)
        with torch.autocast(device_type=device.type, enabled=USE_AMP):
            lg = model(x).float()
        out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out)


def dev_eer(model, families, device, bs) -> float:
    df = cache.split_table("dev_sel")
    y = (df["label"] == "bonafide").astype(int).to_numpy()
    scores, labels = [], []
    for v in ["clean"] + list(families):
        scores.append(score_array(model, cache.get("dev_sel", v), device, bs))
        labels.append(y)
    return metrics.eer(np.concatenate(labels), np.concatenate(scores))[0]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["lcnn", "aasist_l", "aasist"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--p_aug", type=float, default=0.8)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--amp", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--max_steps", type=int, default=0, help=">0: timing pilot, no checkpoints")
    args = ap.parse_args()

    families = allowed_families(args.config)
    p_loss = 0.5 if args.config == "all_pl" else 0.0
    out = ROOT / "runs" / args.detector / args.config / f"seed{args.seed}"
    pilot = args.max_steps > 0
    if not pilot and (out / "run.json").exists():
        print(f"[skip] {out} already finished")
        return
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global USE_AMP
    # fp16 is very slow on Pascal (sm_6x) GPUs such as the MX330; use it only on sm_70+
    USE_AMP = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 7
    if args.amp != "auto":
        USE_AMP = args.amp == "on" and device.type == "cuda"

    ds = TrainSet("train", families, args.p_aug, p_loss, args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    drop_last=True, generator=gen, persistent_workers=args.workers > 0,
                    pin_memory=device.type == "cuda")
    model = detectors.build(args.detector).to(device)
    pos = ds.labels.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor([pos, 1 - pos], dtype=torch.float32, device=device))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(dl) // args.accum
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    start_epoch, best, history = 0, float("inf"), []
    last = out / "last.pt"
    if last.exists() and not pilot:
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        # RNG states must be CPU ByteTensors (map_location moved them to the GPU)
        torch.set_rng_state(ck["rng_torch"].cpu()); np.random.set_state(ck["rng_np"])
        gen.set_state(ck["rng_gen"].cpu())
        print(f"[resume] from epoch {start_epoch}")

    print(f"{args.detector} | {args.config} | seed {args.seed} | families {families} | "
          f"params {detectors.n_params(model):,} | device {device} | amp {USE_AMP}")
    for epoch in range(start_epoch, args.epochs):
        ds.epoch = epoch
        model.train()
        t0, n, loss_sum, step = time.time(), 0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        for it, (x, y) in enumerate(dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=USE_AMP):
                loss = crit(model(x).float(), y) / args.accum
            scaler.scale(loss).backward()
            if (it + 1) % args.accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
            loss_sum += loss.item() * args.accum * len(y); n += len(y)
            if pilot and step and step % 20 == 0 and (it + 1) % args.accum == 0:
                print(f"[pilot] step {step}: {(time.time()-t0)/step:.2f} s/step", flush=True)
            if pilot and step and (step >= args.max_steps or it == len(dl) - 1):
                dt = time.time() - t0
                mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
                per_epoch = dt / step * steps_per_epoch
                print(f"[pilot] {step} steps in {dt:.1f}s -> {per_epoch/60:.1f} min/epoch "
                      f"(train only), peak GPU memory {mem:.0f} MB, loss {loss_sum/n:.4f}")
                t1 = time.time(); e = dev_eer(model, families, device, args.eval_bs)
                print(f"[pilot] dev scoring {time.time()-t1:.1f}s (EER {e:.3f}, untrained)")
                return
        train_time = time.time() - t0
        e = dev_eer(model, families, device, args.eval_bs)
        history.append(dict(epoch=epoch, loss=loss_sum / n, dev_eer=e, seconds=round(train_time)))
        flag = ""
        if e < best:
            best = e
            torch.save(model.state_dict(), out / "best.pt")
            flag = " *"
        print(f"epoch {epoch+1:02d}/{args.epochs} loss {loss_sum/n:.4f} dev EER {100*e:.2f}%{flag} "
              f"({train_time/60:.1f} min)")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, best=best, history=history,
                        rng_torch=torch.get_rng_state(), rng_np=np.random.get_state(),
                        rng_gen=gen.get_state()), last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        import pandas as pd
        pd.DataFrame(history).to_csv(out / "log.csv", index=False)

    info = dict(vars(args), families=families, p_loss=p_loss, best_dev_eer=best,
                params=detectors.n_params(model), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
    (out / "run.json").write_text(json.dumps(info, indent=2))
    print(f"[done] best dev EER {100*best:.2f}% -> {out}")


if __name__ == "__main__":
    main()
