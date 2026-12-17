"""Export a trained 1D CNN (runs/cnn1d/<filter>/<fold>/model.pt) to the HLS accelerator.

    python export_cnn_hls.py                                   # deployment model, IIR (runs/cnn1d/iir/all)
    python export_cnn_hls.py --model runs/cnn1d/iir/D/model.pt # a LOUO fold model (its test user = tb data)

Writes into ../hls/cnn1d/ :
    cnn1d_weights.h       quantised weights, biases and normalisation constants
    tb_data/inputs_i16.bin       N x 312 x 6 int16 raw filtered IMU frames (what the ARM sends)
    tb_data/labels_i32.bin       N true labels
    tb_data/expected_i32.bin     N x 6 logits of the bit-exact model (feat_t raw, value * 256)
    tb_data/float_logits_f32.bin N x 6 logits of the float PyTorch model
and prints float vs fixed-point accuracy and prediction agreement (for the report).

Fixed-point formats (must match cnn1d.h):
    input after normalisation  in_t   ap_fixed<16,6>  AP_RND AP_SAT   (10 fraction bits)
    feature maps / logits      feat_t ap_fixed<16,8>  AP_RND AP_SAT   ( 8 fraction bits)
    weights / biases           wgt_t  ap_fixed<18,6>  AP_RND AP_SAT   (12 fraction bits, +-32)
    normalisation              mean: int16, 1/std: ap_ufixed<18,-6>   (24 fraction bits)
    accumulators: wide enough to be exact (no rounding inside a sum).
Rounding everywhere = AP_RND = round half up = floor(x + 1/2).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import gesture_data as gd
from train_cnn1d import CNN1D

HLS_DIR = gd.PY_DIR.parent / "hls" / "cnn1d"

IN_F, FEAT_F, W_F, INV_F, GAPK_F = 10, 8, 12, 24, 18
W_BITS, INV_BITS = 18, 18


def rnd_shift(a, s):
    """AP_RND from scale 2^(f+s) to 2^f: floor(a / 2^s + 1/2) on python ints / int64 arrays."""
    return (a + (1 << (s - 1))) >> s


def sat(a, bits):
    return np.clip(a, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)


def q_w(w):
    q = np.round(np.asarray(w, np.float64) * (1 << W_F)).astype(np.int64)  # np.round = half-even, only at export
    n = int(np.sum(np.abs(q) >= (1 << (W_BITS - 1))))
    if n:
        print(f"[WARNING] {n} weights saturate the wgt_t range")
    return sat(q, W_BITS)


class FixedCNN:
    """Bit-exact integer model of cnn1d.cpp."""

    def __init__(self, ckpt):
        sd = ckpt["state_dict"]
        self.mean = np.round(ckpt["mean"]).astype(np.int64)                       # int16
        inv = 1.0 / ckpt["std"].astype(np.float64)
        self.inv = np.round(inv * (1 << INV_F)).astype(np.int64)                  # ap_ufixed<18,-6>
        if np.any(self.inv >= (1 << INV_BITS)):
            raise ValueError("1/std too large for ap_ufixed<18,-6> (std < 64): change INV format")
        self.w = [q_w(sd[f"features.{i}.weight"].numpy()) for i in (0, 3, 6)]    # (out, in, k)
        self.b = [q_w(sd[f"features.{i}.bias"].numpy()) for i in (0, 3, 6)]
        self.fw = q_w(sd["classifier.weight"].numpy())                            # (5, 32)
        self.fb = q_w(sd["classifier.bias"].numpy())
        self.gap_n = None
        self.sat_count = 0

    def _sat(self, a, bits=16):
        lim = 1 << (bits - 1)
        self.sat_count += int(np.sum((a < -lim) | (a >= lim)))
        return sat(a, bits)

    @staticmethod
    def conv(x, w, b, in_f):
        """x (C, T) int at scale 2^in_f, w (O, C, K) at 2^12, same padding -> acc (O, T) at 2^(in_f+12)."""
        C, T = x.shape
        O, _, K = w.shape
        xp = np.pad(x, ((0, 0), (K // 2, K // 2)))
        acc = np.repeat((b << in_f)[:, None], T, axis=1).astype(object)  # python ints: exact
        for k in range(K):
            acc = acc + np.tensordot(w[:, :, k].astype(object), xp[:, k:k + T].astype(object), axes=(1, 0))
        return acc

    def relu_q(self, acc, s):
        q = self._sat(np.array([[rnd_shift(int(v), s) for v in row] for row in acc], np.int64))
        return np.maximum(q, 0)

    @staticmethod
    def pool(x, p):
        C, T = x.shape
        n = T // p
        return x[:, :n * p].reshape(C, n, p).max(axis=2)

    def __call__(self, raw):
        """raw: (312, 6) int16 frames -> (logits feat_t raw ints (5,), pred)"""
        d = raw.T.astype(np.int64) - self.mean[:, None]
        x = self._sat(rnd_shift(d * self.inv[:, None], INV_F - IN_F))              # in_t
        h = self.pool(self.relu_q(self.conv(x, self.w[0], self.b[0], IN_F), IN_F + W_F - FEAT_F), 4)
        h = self.pool(self.relu_q(self.conv(h, self.w[1], self.b[1], FEAT_F), W_F), 4)
        h = self.relu_q(self.conv(h, self.w[2], self.b[2], FEAT_F), W_F)            # (32, 19)
        n = h.shape[1]
        self.gap_n = n
        k = int(round((1 << GAPK_F) / n))
        gap = self._sat(rnd_shift(h.sum(axis=1) * k, GAPK_F))                      # feat_t
        acc = [int(self.fb[o]) << FEAT_F for o in range(len(self.fb))]
        acc = [acc[o] + sum(int(gap[i]) * int(self.fw[o, i]) for i in range(len(gap))) for o in range(len(acc))]
        logits = self._sat(np.array([rnd_shift(a, W_F) for a in acc], np.int64))
        pred = int(np.argmax(np.array(acc, dtype=object)))                       # first max, like the HLS
        return logits, pred


def c_array(name, ctype, arr):
    arr = np.asarray(arr)
    dims = "".join(f"[{d}]" for d in arr.shape)
    flat = ", ".join(f"{int(v)}" for v in arr.reshape(-1))
    scale = {"wgt_t": 1 << W_F, "inv_t": 1 << INV_F}.get(ctype)
    if scale:   # written as integer / 2^f so the C value is exact
        flat = ", ".join(f"{int(v)}/{scale}.0" for v in arr.reshape(-1))
    return f"static const {ctype} {name}{dims} = {{{flat}}};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(gd.PY_DIR / "runs/cnn1d/iir/all/model.pt"))
    ap.add_argument("--out", default=str(HLS_DIR))
    ap.add_argument("--n-tb", type=int, default=100, help="windows written for the C testbench")
    ap.add_argument("--sample", action="store_true", help="skip takes missing on disk (quick test)")
    args = ap.parse_args()

    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    kind = ckpt["filter"]
    model = CNN1D()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    fx = FixedCNN(ckpt)

    # evaluation data: the fold's test user if the model is a LOUO fold, else all main takes
    fold = Path(args.model).parent.name
    takes = gd.load_takes(skip_missing=args.sample)
    takes = [t for t in takes if t.block != "free" and (fold not in gd.USERS or t.user == fold)]
    filt = gd.Filters()
    X, y = gd.make_arrays(takes, filt, kind)                     # (N, 6, 312) filtered ints as float
    raw = np.round(X).astype(np.int64).transpose(0, 2, 1)        # (N, 312, 6)

    with torch.no_grad():
        fl = model(torch.from_numpy(gd.normalise(X, ckpt["mean"], ckpt["std"]))).numpy()
    fix = [fx(r) for r in raw]
    flog = np.stack([f[0] for f in fix])
    fpred = np.array([f[1] for f in fix])
    agree = np.mean(fpred == fl.argmax(1))
    print(f"model {args.model} (filter {kind}), {len(y)} windows "
          f"({'test user ' + fold if fold in gd.USERS else 'all main takes: train+val, not a test score'})")
    print(f"  float accuracy {np.mean(fl.argmax(1) == y):.4f}   fixed-point accuracy {np.mean(fpred == y):.4f}")
    print(f"  fixed vs float prediction agreement {agree:.4f}, "
          f"max |logit error| {np.abs(flog / 2**FEAT_F - fl).max():.4f}, saturations {fx.sat_count}")

    out = Path(args.out)
    (out / "tb_data").mkdir(parents=True, exist_ok=True)
    k = int(round((1 << GAPK_F) / fx.gap_n))
    h = ["// Generated by py_code/export_cnn_hls.py - do not edit\n",
         f"// model: {Path(args.model).relative_to(gd.PY_DIR) if Path(args.model).is_relative_to(gd.PY_DIR) else args.model}"
         f", filter: {kind}\n",
         "#pragma once\n#include \"cnn1d.h\"\n\n",
         c_array("NORM_MEAN", "mean_t", fx.mean),
         c_array("NORM_INV", "inv_t", fx.inv),
         f"static const gapk_t GAP_K = {k}/{1 << GAPK_F}.0;   // 1/{fx.gap_n}\n\n"]
    for i, (w, b) in enumerate(zip(fx.w, fx.b), 1):
        h += [c_array(f"C{i}_W", "wgt_t", w), c_array(f"C{i}_B", "wgt_t", b)]
    h += [c_array("FC_W", "wgt_t", fx.fw), c_array("FC_B", "wgt_t", fx.fb)]
    (out / "cnn1d_weights.h").write_text("".join(h))

    n = min(args.n_tb, len(y))
    sel = np.linspace(0, len(y) - 1, n).round().astype(int)
    raw[sel].astype(np.int16).tofile(out / "tb_data/inputs_i16.bin")
    y[sel].astype(np.int32).tofile(out / "tb_data/labels_i32.bin")
    flog[sel].astype(np.int32).tofile(out / "tb_data/expected_i32.bin")
    fl[sel].astype(np.float32).tofile(out / "tb_data/float_logits_f32.bin")
    print(f"wrote {out / 'cnn1d_weights.h'} and {n} testbench windows in {out / 'tb_data'}")


if __name__ == "__main__":
    main()
