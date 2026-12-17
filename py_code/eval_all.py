"""eval_all.py - held-out test metrics for the six scenarios (procedure step 1.7).

    python3 eval_all.py --tag rot            # ~5 min (the bit-exact CNN model is slow)

For each model (CNN, SNN) x filter (raw, FIR, IIR) and each leave-one-user-out fold:
float prediction (PyTorch) and fixed-point prediction (FixedCNN / FixedSNN = what the board
computes, bit-exact), on the fold's test user (b1+b2) and on its freestyle takes.
Confusion matrices are summed over the 4 folds (every main take tested once).

Output in results/sw/:
  summary.csv                 one row per scenario (S1..S6): accuracies, macro-F1, idle P/R, spikes
  per_fold.csv                accuracy per scenario and test user
  S<k>_<model>_<filter>.json  full metrics: per-class P/R, confusion (float + fixed), freestyle
  confusion_fixed.pdf/.png    2x3 grid of the fixed-point confusion matrices (if matplotlib)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import gesture_data as gd
from export_cnn_hls import FixedCNN
from export_snn_hls import FixedSNN
from train_cnn1d import CNN1D, confusion, report
from train_snn import SNN, delta_encode

SCEN = {("cnn", "raw"): "S1", ("cnn", "fir"): "S2", ("cnn", "iir"): "S3",
        ("snn", "raw"): "S4", ("snn", "fir"): "S5", ("snn", "iir"): "S6"}


def run_cnn(ckpt, X):
    m = CNN1D()
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    with torch.no_grad():
        fl = m(torch.from_numpy(gd.normalise(X, ckpt["mean"], ckpt["std"]))).numpy().argmax(1)
    fx = FixedCNN(ckpt)
    raw = np.round(X).astype(np.int64).transpose(0, 2, 1)
    fp = np.array([fx(r)[1] for r in raw])
    return fl, fp, None


def run_snn(ckpt, X):
    m = SNN(beta=ckpt["beta"], beta_out=ckpt["beta_out"])
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    with torch.no_grad():
        l, _ = m(delta_encode(torch.from_numpy(gd.normalise(X, ckpt["mean"], ckpt["std"])), ckpt["theta"]))
    fx = FixedSNN(ckpt)
    raw = np.round(X).astype(np.int64).transpose(0, 2, 1)
    _, fp, cnt = fx(raw)
    return l.numpy().argmax(1), fp, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="rot")
    ap.add_argument("--out", default=str(gd.PY_DIR.parent / "results/sw"))
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    takes = gd.load_takes()
    filt = gd.Filters()
    rows, fold_rows, cms = [], [], {}
    for (model, kind), sid in SCEN.items():
        root = gd.PY_DIR / f"runs/{'cnn1d' if model == 'cnn' else 'snn'}{sfx}/{kind}"
        acc = {p: {"y": [], "fl": [], "fx": []} for p in ("test", "free")}
        spikes = []
        for user in gd.USERS:
            ckpt = torch.load(root / user / "model.pt", map_location="cpu", weights_only=False)
            split = gd.louo_split(takes, user)
            for part in ("test", "free"):
                X, y = gd.make_arrays(split[part], filt, kind)
                fl, fp, cnt = (run_cnn if model == "cnn" else run_snn)(ckpt, X)
                acc[part]["y"].append(y), acc[part]["fl"].append(fl), acc[part]["fx"].append(fp)
                if part == "test":
                    if cnt is not None:
                        spikes.append(cnt)
                    fold_rows.append({"scenario": sid, "model": model, "filter": kind, "test_user": user,
                                      "n": len(y), "acc_float": round(float(np.mean(fl == y)), 4),
                                      "acc_fixed": round(float(np.mean(fp == y)), 4)})
            print(f"{sid} {model} {kind} fold {user}: fixed {fold_rows[-1]['acc_fixed']:.3f}", flush=True)

        res = {"scenario": sid, "model": model, "filter": kind, "tag": args.tag}
        for part in ("test", "free"):
            y, fl, fx = (np.concatenate(acc[part][k]) for k in ("y", "fl", "fx"))
            res[part] = {"float": report(confusion(y, fl)), "fixed": report(confusion(y, fx)),
                         "fixed_vs_float_agreement": float(np.mean(fl == fx)), "n": int(len(y))}
        if spikes:
            c = np.concatenate(spikes)
            res["test"]["spikes_per_window"] = {"input": float(c[:, 0].mean()), "hidden1": float(c[:, 1].mean()),
                                                "hidden2": float(c[:, 2].mean()), "total": float(c.sum(1).mean()),
                                                "total_std": float(c.sum(1).std())}
        (out / f"{sid}_{model}_{kind}.json").write_text(json.dumps(res, indent=1))
        cms[sid] = np.array(res["test"]["fixed"]["confusion"])

        t, f = res["test"], res["free"]
        idle = t["fixed"]["per_class"]["idle"]
        rows.append({"scenario": sid, "model": model, "filter": kind, "n_test": t["n"],
                     "acc_float": round(t["float"]["accuracy"], 4), "acc_fixed": round(t["fixed"]["accuracy"], 4),
                     "macro_f1_fixed": round(t["fixed"]["macro_f1"], 4),
                     "fixed_vs_float": round(t["fixed_vs_float_agreement"], 4),
                     "idle_prec": round(idle["precision"], 4), "idle_rec": round(idle["recall"], 4),
                     "fold_acc_std": round(float(np.std([r["acc_fixed"] for r in fold_rows[-4:]])), 4),
                     "free_acc_fixed": round(f["fixed"]["accuracy"], 4),
                     "spikes_per_window": round(t["spikes_per_window"]["total"], 1) if spikes else ""})

    for name, data in (("summary.csv", rows), ("per_fold.csv", fold_rows)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    print(f"\n{'':4} {'model':5} {'filter':6} {'float':>6} {'fixed':>6} {'F1':>6} {'idleP':>6} {'idleR':>6} {'free':>6} spikes")
    for r in rows:
        print(f"{r['scenario']:4} {r['model']:5} {r['filter']:6} {r['acc_float']:6.3f} {r['acc_fixed']:6.3f} "
              f"{r['macro_f1_fixed']:6.3f} {r['idle_prec']:6.3f} {r['idle_rec']:6.3f} {r['free_acc_fixed']:6.3f} "
              f"{r['spikes_per_window']}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not found: no confusion figure")
        return
    fig, axs = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    short = ["circ", "squ", "tri", "str", "idle"]
    for ax, ((model, kind), sid) in zip(axs.flat, SCEN.items()):
        cm = cms[sid]
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > 0.5 * cm[i].sum() else "black")
        acc_ = np.trace(cm) / cm.sum()
        ax.set_title(f"{sid} {model.upper()} {kind.upper()}  acc {acc_:.3f}")
        ax.set_xticks(range(5), short)
        ax.set_yticks(range(5), short)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"confusion_fixed.{ext}", dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
