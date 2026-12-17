"""Train + evaluate the 1D CNN baseline: 4 LOUO folds x {raw, FIR, IIR}.

    pip install torch numpy
    python train_cnn1d.py                          # all 12 runs (4 folds x 3 filters)
    python train_cnn1d.py --filters iir --folds A  # one run
    python train_cnn1d.py --final                  # + one model per filter on all users (deployment)

Data, filters, split and normalisation come from gesture_data.py (shared with the SNN).
Results go to runs/cnn1d/<filter>/<fold>/ :
    model.pt       state_dict + normalisation mean/std + config (everything needed for export)
    metrics.json   val/test accuracy, per-class precision/recall, confusion matrix, freestyle
    history.csv    loss/accuracy per epoch
and runs/cnn1d/summary.csv (one line per run) + a table printed at the end.
Model selection uses the validation split only (best validation loss).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import gesture_data as gd

OUT_ROOT = gd.PY_DIR / "runs" / "cnn1d"


# ------------------------------------------------------------------ model
class CNN1D(nn.Module):
    """Input (B, 6, 312). 3 conv blocks, global average pooling, linear classifier.
    ~3.6k parameters: small enough to keep every weight in on-chip ROM in HLS."""

    def __init__(self, n_classes=len(gd.CLASSES), c=(8, 16, 32), k=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(6, c[0], k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(4),     # 312 -> 78
            nn.Conv1d(c[0], c[1], k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(4),  # 78 -> 19
            nn.Conv1d(c[1], c[2], k, padding=k // 2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.classifier = nn.Linear(c[2], n_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


# ------------------------------------------------------------------ augmentation (train only, on normalised data)
def random_rotation(g: torch.Generator, max_deg: float) -> torch.Tensor:
    """3x3 rotation, random axis, angle uniform in [-max_deg, max_deg] (Rodrigues)."""
    k = torch.randn(3, generator=g)
    k = k / k.norm()
    a = float(torch.empty(1).uniform_(-max_deg, max_deg, generator=g)) * np.pi / 180
    K = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return torch.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def physical_augment(x: torch.Tensor, g: torch.Generator, phys) -> torch.Tensor:
    """Augmentations that follow the physics of the IMU, done in sensor units:
    - other grip: the same 3D rotation applied to the gyro vector and the accel vector
      (exact for a rigid change of how the board is held; the filters are linear, so
      it also holds after FIR / IIR)
    - other drawing direction: time reversal of the window, gyro sign flipped
      (same path drawn backwards: accelerations reversed in time, angular rates negated)
    phys = (mean (6,), std (6,), rot_deg, p_rev); x is normalised (B, 6, L)."""
    mean, std, rot_deg, p_rev = phys
    if rot_deg <= 0 and p_rev <= 0:
        return x
    m, s = mean[None, :, None], std[None, :, None]
    raw = x * s + m
    out = raw.clone()
    for i in range(len(x)):
        xi = raw[i]
        if rot_deg > 0:
            R = random_rotation(g, rot_deg)
            xi = torch.cat([R @ xi[:3], R @ xi[3:]])
        if p_rev > 0 and torch.rand(1, generator=g) < p_rev:
            xi = xi.flip(1)
            xi = torch.cat([-xi[:3], xi[3:]])
        out[i] = xi
    return (out - m) / s


def make_phys(args, mean, std):
    return (torch.from_numpy(mean).float(), torch.from_numpy(std).float(),
            getattr(args, "aug_rot", 0.0), getattr(args, "aug_rev", 0.0))


def augment(x: torch.Tensor, g: torch.Generator, shift=20, scale=0.15, jitter=0.05,
            stretch=(0.8, 1.2), p_stretch=0.5, phys=None) -> torch.Tensor:
    if phys is not None:
        x = physical_augment(x, g, phys)
    B, C, L = x.shape
    out = torch.zeros_like(x)
    for i in range(B):
        xi = x[i]
        if torch.rand(1, generator=g) < p_stretch:       # draw faster / slower
            f = float(torch.empty(1).uniform_(*stretch, generator=g))
            n = max(8, int(L * f))
            xi = F.interpolate(xi[None], size=n, mode="linear", align_corners=True)[0]
            xi = xi[:, (n - L) // 2:(n - L) // 2 + L] if n >= L else F.pad(xi, (0, L - n))
        s = int(torch.randint(-shift, shift + 1, (1,), generator=g))  # start earlier / later
        if s > 0:
            out[i, :, s:] = xi[:, :-s]
        elif s < 0:
            out[i, :, :s] = xi[:, -s:]
        else:
            out[i] = xi
    out = out * (1 + scale * torch.randn(B, C, 1, generator=g))      # bigger / smaller
    return out + jitter * torch.randn(x.shape, generator=g)          # sensor noise


# ------------------------------------------------------------------ metrics
def confusion(y_true, y_pred, n=len(gd.CLASSES)):
    m = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def report(cm):
    prec = cm.diagonal() / np.maximum(cm.sum(0), 1)
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
    return {
        "accuracy": float(cm.trace() / max(cm.sum(), 1)),
        "macro_f1": float(np.mean(2 * prec * rec / np.maximum(prec + rec, 1e-9))),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "support": int(cm[i].sum())}
                      for i, c in enumerate(gd.CLASSES)},
        "confusion": cm.tolist(),
    }


@torch.inference_mode()
def predict(model, X, device, bs=256):
    model.eval()
    out = [model(torch.from_numpy(X[i:i + bs]).to(device)).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out) if out else torch.empty(0, len(gd.CLASSES))


# ------------------------------------------------------------------ one run
def run(split, filt, kind, out_dir: Path, args, device):
    t0 = time.time()
    Xtr, ytr = gd.make_arrays(split["train"], filt, kind)
    Xva, yva = gd.make_arrays(split["val"], filt, kind)
    mean, std = gd.norm_stats(Xtr)                      # train only
    Xtr, Xva = gd.normalise(Xtr, mean, std), gd.normalise(Xva, mean, std)

    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    model = CNN1D().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    crit = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    yva_t = torch.from_numpy(yva)
    phys = make_phys(args, mean, std)

    best = (np.inf, -1, None)
    hist = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        tot = 0.0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            xb = augment(Xtr_t[idx], g, phys=phys).to(device)
            loss = crit(model(xb), ytr_t[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        lv = predict(model, Xva, device)
        vloss = crit(lv, yva_t).item()
        vacc = (lv.argmax(1) == yva_t).float().mean().item()
        hist.append((ep + 1, tot / len(Xtr_t), vloss, vacc))
        if vloss < best[0]:
            best = (vloss, ep + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])

    res = {"filter": kind, "best_epoch": best[1], "val_loss": best[0],
           "n_params": sum(p.numel() for p in model.parameters()),
           "n_train": len(ytr), "n_val": len(yva), "train_time_s": round(time.time() - t0, 1)}
    res["val"] = report(confusion(yva, predict(model, Xva, device).argmax(1).numpy()))
    for part in ("test", "free"):
        if split[part]:
            X, y = gd.make_arrays(split[part], filt, kind)
            p = predict(model, gd.normalise(X, mean, std), device).argmax(1).numpy()
            res[part] = report(confusion(y, p))

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "filter": kind,
                "classes": gd.CLASSES, "win_start": gd.WIN_START, "win_len": gd.WIN_LEN,
                "args": vars(args)}, out_dir / "model.pt")
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1))
    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "val_acc"])
        w.writerows(hist)
    return res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filters", nargs="+", default=gd.FILTERS, choices=gd.FILTERS)
    ap.add_argument("--folds", nargs="+", default=gd.USERS, choices=gd.USERS)
    ap.add_argument("--final", action="store_true", help="also train one deployment model per filter on all users")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--sample", action="store_true", help="skip takes missing on disk (quick test)")
    ap.add_argument("--aug-rot", type=float, default=0.0,
                    help="random 3D rotation of the board, max angle in degrees (other grip)")
    ap.add_argument("--aug-rev", type=float, default=0.0,
                    help="probability of drawing the gesture backwards (time reversal, gyro negated)")
    ap.add_argument("--tag", default="", help="write to runs/cnn1d_<tag>/ instead of runs/cnn1d/")
    args = ap.parse_args()
    out_root = OUT_ROOT.parent / f"{OUT_ROOT.name}_{args.tag}" if args.tag else OUT_ROOT

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    takes = gd.load_takes(skip_missing=args.sample)
    filt = gd.Filters()
    print(f"{len(takes)} takes, device {device}")

    rows = []
    for kind in args.filters:
        jobs = [(u, gd.louo_split(takes, u)) for u in args.folds]
        if args.final:
            jobs.append(("all", gd.all_users_split(takes)))
        for fold, split in jobs:
            r = run(split, filt, kind, out_root / kind / fold, args, device)
            row = {"filter": kind, "fold": fold, "best_epoch": r["best_epoch"],
                   "val_acc": round(r["val"]["accuracy"], 4),
                   "test_acc": round(r["test"]["accuracy"], 4) if "test" in r else "",
                   "test_macro_f1": round(r["test"]["macro_f1"], 4) if "test" in r else "",
                   "idle_recall": round(r["test"]["per_class"]["idle"]["recall"], 4) if "test" in r else "",
                   "free_acc": round(r["free"]["accuracy"], 4) if "free" in r else "",
                   "train_time_s": r["train_time_s"]}
            rows.append(row)
            print(row)

    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nLOUO test accuracy (mean +- std over folds):")
    for kind in args.filters:
        a = [r["test_acc"] for r in rows if r["filter"] == kind and r["fold"] != "all"]
        if a:
            print(f"  {kind:4s}: {np.mean(a):.3f} +- {np.std(a):.3f}   folds {a}")


if __name__ == "__main__":
    main()
