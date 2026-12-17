"""Train + evaluate the SNN: 4 LOUO folds x {raw, FIR, IIR}, same data/split as the CNN.

    pip install torch numpy
    python train_snn.py --sweep                    # step 1: encoding threshold vs accuracy / spikes (validation only)
    python train_snn.py --theta 0.2 --final        # step 2: the 12 (+3 deployment) runs with the chosen threshold

Pipeline (gesture_data.py up to the window, then):
  normalised window (6 x 312) --signed delta encoding--> 12 spike trains x 312 time steps
  -> LIF layer (64) -> LIF layer (64) -> 5 leaky-integrator read-out neurons
  -> class = argmax of the read-out membrane averaged over the 312 steps

Spike encoding (send-on-delta, causal, one comparator per channel in hardware):
  ref = x[0]; at every step: if x - ref >= theta -> spike on the '+' line, ref += theta
                              if x - ref <= -theta -> spike on the '-' line, ref -= theta
  Positive and negative changes use separate input lines (12 = 6 channels x 2 polarities).
LIF neuron (per time step, one step = one IMU frame = 1/104 s):
  v = beta * v + W @ s_in;  spike = (v >= 1);  v -= spike   (reset by subtraction), beta = 0.9
Training: backprop through time with a fast-sigmoid surrogate gradient (direct training, no conversion).
Model selection: best validation loss. Threshold selection: --sweep, validation data only.

Results: runs/snn/<filter>/<fold>/ (model.pt, metrics.json incl. spike counts, history.csv),
runs/snn/summary.csv, and runs/snn/sweep.csv for the threshold study.
"""
from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch
from torch import nn

import gesture_data as gd
from train_cnn1d import augment, confusion, make_phys, report

OUT_ROOT = gd.PY_DIR / "runs" / "snn"


# ------------------------------------------------------------------ encoding
@torch.no_grad()
def delta_encode(x: torch.Tensor, theta: float) -> torch.Tensor:
    """x (B, 6, T) normalised -> spikes (T, B, 12) in {0, 1}; lines 0-5 '+', 6-11 '-'."""
    B, C, T = x.shape
    ref = x[:, :, 0].clone()
    out = torch.zeros(T, B, 2 * C, device=x.device)
    for t in range(1, T):
        d = x[:, :, t] - ref
        up, dn = d >= theta, d <= -theta
        ref = ref + theta * up - theta * dn
        out[t, :, :C] = up.float()
        out[t, :, C:] = dn.float()
    return out


# ------------------------------------------------------------------ neurons
class SpikeFn(torch.autograd.Function):
    """Heaviside forward, fast-sigmoid derivative backward (slope k)."""
    k = 10.0

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1 + SpikeFn.k * v.abs()) ** 2


class SNN(nn.Module):
    def __init__(self, n_in=12, hidden=(64, 64), n_out=len(gd.CLASSES), beta=0.9, beta_out=0.95,
                 recurrent=False):
        super().__init__()
        sizes = [n_in, *hidden]
        self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        # optional recurrent weights on the last hidden layer (its own spikes of the previous step)
        self.rec = nn.Linear(sizes[-1], sizes[-1], bias=False) if recurrent else None
        self.out = nn.Linear(sizes[-1], n_out)
        self.beta, self.beta_out = beta, beta_out

    def forward(self, s_in):
        """s_in (T, B, 12) -> logits (B, 5), spike counts per layer (B, n_layers+1)."""
        T, B, _ = s_in.shape
        v = [torch.zeros(B, fc.out_features, device=s_in.device) for fc in self.fcs]
        vo = torch.zeros(B, self.out.out_features, device=s_in.device)
        acc = torch.zeros_like(vo)
        counts = torch.zeros(B, len(self.fcs) + 1, device=s_in.device)
        s_last = torch.zeros(B, self.fcs[-1].out_features, device=s_in.device)
        for t in range(T):
            s = s_in[t]
            counts[:, 0] += s.sum(1).detach()
            for i, fc in enumerate(self.fcs):
                v[i] = self.beta * v[i] + fc(s)
                if self.rec is not None and i == len(self.fcs) - 1:
                    v[i] = v[i] + self.rec(s_last)
                s = SpikeFn.apply(v[i] - 1.0)
                v[i] = v[i] - s                      # reset by subtraction
                counts[:, i + 1] += s.sum(1).detach()
            s_last = s
            vo = self.beta_out * vo + self.out(s)    # non-spiking read-out
            acc = acc + vo
        return acc / T, counts


def synops(model: SNN, counts: torch.Tensor) -> float:
    """Synaptic operations per sample: every spike adds one weight per target neuron."""
    fan_out = [fc.out_features for fc in model.fcs] + [model.out.out_features]
    if model.rec is not None:                      # last hidden spikes also feed the recurrent weights
        fan_out[-1] += model.rec.out_features
    return float(sum(counts[:, i].mean() * fan_out[i] for i in range(counts.shape[1])))


@torch.inference_mode()
def predict(model, X, theta, device, bs=128):
    model.eval()
    logits, counts = [], []
    for i in range(0, len(X), bs):
        l, c = model(delta_encode(torch.from_numpy(X[i:i + bs]).to(device), theta))
        logits.append(l.cpu()), counts.append(c.cpu())
    return torch.cat(logits), torch.cat(counts)


# ------------------------------------------------------------------ one run
def run(split, filt, kind, theta, out_dir, args, device, save=True):
    t0 = time.time()
    Xtr, ytr = gd.make_arrays(split["train"], filt, kind)
    Xva, yva = gd.make_arrays(split["val"], filt, kind)
    mean, std = gd.norm_stats(Xtr)
    Xtr, Xva = gd.normalise(Xtr, mean, std), gd.normalise(Xva, mean, std)

    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    model = SNN(beta=args.beta, beta_out=args.beta_out, recurrent=args.recurrent).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    crit = nn.CrossEntropyLoss()
    Xtr_t, ytr_t, yva_t = torch.from_numpy(Xtr), torch.from_numpy(ytr), torch.from_numpy(yva)
    phys = make_phys(args, mean, std)

    best = (np.inf, -1, None)
    hist = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        tot = 0.0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            s = delta_encode(augment(Xtr_t[idx], g, phys=phys).to(device), theta)
            logits, _ = model(s)
            loss = crit(logits, ytr_t[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        lv, _ = predict(model, Xva, theta, device)
        vloss = crit(lv, yva_t).item()
        vacc = (lv.argmax(1) == yva_t).float().mean().item()
        hist.append((ep + 1, tot / len(Xtr_t), vloss, vacc))
        if vloss < best[0]:
            best = (vloss, ep + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])

    lv, cv = predict(model, Xva, theta, device)
    res = {"filter": kind, "theta": theta, "best_epoch": best[1], "val_loss": best[0],
           "n_params": sum(p.numel() for p in model.parameters()),
           "n_train": len(ytr), "n_val": len(yva), "time_steps": gd.WIN_LEN,
           "train_time_s": round(time.time() - t0, 1),
           "val": report(confusion(yva, lv.argmax(1).numpy()))}
    res["val"]["spikes_per_sample"] = cv.mean(0).tolist()   # [input, hidden1, hidden2]
    res["val"]["synops_per_sample"] = synops(model, cv)
    for part in ("test", "free"):
        if split[part]:
            X, y = gd.make_arrays(split[part], filt, kind)
            l, c = predict(model, gd.normalise(X, mean, std), theta, device)
            res[part] = report(confusion(y, l.argmax(1).numpy()))
            res[part]["spikes_per_sample"] = c.mean(0).tolist()
            res[part]["synops_per_sample"] = synops(model, c)

    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "filter": kind,
                    "theta": theta, "recurrent": args.recurrent, "beta": model.beta, "beta_out": model.beta_out,
                    "classes": gd.CLASSES, "win_start": gd.WIN_START, "win_len": gd.WIN_LEN,
                    "args": vars(args)}, out_dir / "model.pt")
        (out_dir / "metrics.json").write_text(json.dumps(res, indent=1))
        with open(out_dir / "history.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_loss", "val_loss", "val_acc"])
            w.writerows(hist)
    return res


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filters", nargs="+", default=gd.FILTERS, choices=gd.FILTERS)
    ap.add_argument("--folds", nargs="+", default=gd.USERS, choices=gd.USERS)
    ap.add_argument("--theta", type=float, default=0.2, help="delta-encoding threshold (normalised units)")
    ap.add_argument("--sweep", action="store_true",
                    help="threshold study on the validation split (no test numbers), see --thetas")
    ap.add_argument("--thetas", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4, 0.8])
    ap.add_argument("--final", action="store_true", help="also train one deployment model per filter on all users")
    ap.add_argument("--recurrent", action="store_true", help="recurrent weights on the last hidden layer")
    ap.add_argument("--beta", type=float, default=0.9, help="hidden membrane decay per time step")
    ap.add_argument("--beta-out", type=float, default=0.95, help="read-out membrane decay per time step")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--sample", action="store_true", help="skip takes missing on disk (quick test)")
    ap.add_argument("--aug-rot", type=float, default=0.0,
                    help="random 3D rotation of the board, max angle in degrees (other grip)")
    ap.add_argument("--aug-rev", type=float, default=0.0,
                    help="probability of drawing the gesture backwards (time reversal, gyro negated)")
    ap.add_argument("--tag", default="", help="write to runs/snn_<tag>/ instead of runs/snn/")
    args = ap.parse_args()
    out_root = OUT_ROOT.parent / f"{OUT_ROOT.name}_{args.tag}" if args.tag else OUT_ROOT

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    takes = gd.load_takes(skip_missing=args.sample)
    filt = gd.Filters()
    print(f"{len(takes)} takes, device {device}")

    if args.sweep:
        rows = []
        for kind in args.filters:
            for theta in args.thetas:
                accs, spk, ops = [], [], []
                for u in args.folds:
                    split = gd.louo_split(takes, u)
                    split = {**split, "test": [], "free": []}      # validation only
                    r = run(split, filt, kind, theta, None, args, device, save=False)
                    accs.append(r["val"]["accuracy"])
                    spk.append(sum(r["val"]["spikes_per_sample"]))
                    ops.append(r["val"]["synops_per_sample"])
                row = {"filter": kind, "theta": theta, "val_acc_mean": round(float(np.mean(accs)), 4),
                       "val_acc_std": round(float(np.std(accs)), 4),
                       "spikes_per_sample": round(float(np.mean(spk)), 1),
                       "synops_per_sample": round(float(np.mean(ops)), 1)}
                rows.append(row)
                print(row)
        write_csv(out_root / "sweep.csv", rows)
        print("\nChoose the smallest-cost theta whose val_acc_mean is close to the best one,"
              "\nthen run:  python train_snn.py --theta <value> --final")
        return

    rows = []
    for kind in args.filters:
        jobs = [(u, gd.louo_split(takes, u)) for u in args.folds]
        if args.final:
            jobs.append(("all", gd.all_users_split(takes)))
        for fold, split in jobs:
            r = run(split, filt, kind, args.theta, out_root / kind / fold, args, device)
            t = r.get("test")
            row = {"filter": kind, "fold": fold, "theta": args.theta, "best_epoch": r["best_epoch"],
                   "val_acc": round(r["val"]["accuracy"], 4),
                   "test_acc": round(t["accuracy"], 4) if t else "",
                   "test_macro_f1": round(t["macro_f1"], 4) if t else "",
                   "idle_recall": round(t["per_class"]["idle"]["recall"], 4) if t else "",
                   "spikes_per_sample": round(sum((t or r["val"])["spikes_per_sample"]), 1),
                   "synops_per_sample": round((t or r["val"])["synops_per_sample"], 1),
                   "free_acc": round(r["free"]["accuracy"], 4) if "free" in r else "",
                   "train_time_s": r["train_time_s"]}
            rows.append(row)
            print(row)
    write_csv(out_root / "summary.csv", rows)

    print("\nLOUO test accuracy (mean +- std over folds):")
    for kind in args.filters:
        a = [r["test_acc"] for r in rows if r["filter"] == kind and r["fold"] != "all"]
        if a:
            print(f"  {kind:4s}: {np.mean(a):.3f} +- {np.std(a):.3f}   folds {a}")


if __name__ == "__main__":
    main()
