"""Export a trained SNN (runs/snn/<filter>/<fold>/model.pt) to the HLS accelerator.

    python export_snn_hls.py --model runs/snn/iir/D/model.pt   # fold D: tb data = test user D
    python export_snn_hls.py                                   # deployment model runs/snn/iir/all

Writes into ../hls/snn1d/ :
    snn1d_weights.h              quantised weights, normalisation, threshold, decays
    tb_data/inputs_i16.bin       N x 312 x 6 raw filtered frames (what the ARM sends)
    tb_data/labels_i32.bin       N true labels
    tb_data/expected_i32.bin     N x 5 logits of the bit-exact model (feat_t, value * 256)
    tb_data/expected_spk_i32.bin N x 3 spike counts (input, hidden1, hidden2)
    tb_data/float_logits_f32.bin N x 5 logits of the float PyTorch model
and prints float vs fixed-point accuracy, agreement and spike counts.

Fixed point (must match snn1d.h), rounding AP_RND = floor(x + 1/2) everywhere:
    in_t   ap_fixed<16,6>   normalised input (10 fraction bits), same as the CNN
    theta  in_t             delta-encoding threshold
    wgt_t  ap_fixed<18,6>   weights / biases (12 fraction bits)
    v_t    ap_fixed<24,8>   membrane potentials (16 fraction bits), saturating
    beta   ap_ufixed<18,0>  membrane decays
    one update: v = round_sat(beta * v + I) with I = bias + sum of the weights of the spiking inputs
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import gesture_data as gd
from export_cnn_hls import IN_F, INV_F, W_F, c_array, q_w, rnd_shift, sat
from train_snn import SNN, delta_encode

HLS_DIR = gd.PY_DIR.parent / "hls" / "snn1d"
V_F, V_BITS, B_F, FEAT_F = 16, 24, 18, 8


class FixedSNN:
    """Bit-exact integer model of snn1d.cpp, vectorised over windows."""

    def __init__(self, ckpt):
        sd = ckpt["state_dict"]
        if any(k.startswith("rec.") for k in sd):
            raise ValueError("recurrent SNN not supported by the HLS accelerator")
        self.mean = np.round(ckpt["mean"]).astype(np.int64)
        self.inv = np.round((1.0 / ckpt["std"].astype(np.float64)) * (1 << INV_F)).astype(np.int64)
        self.theta = int(round(ckpt["theta"] * (1 << IN_F)))
        self.kb = int(round(ckpt["beta"] * (1 << B_F)))
        self.kbo = int(round(ckpt["beta_out"] * (1 << B_F)))
        # stored [pre][post] = transposed PyTorch weights: one row per spiking input (event-driven)
        self.w = [q_w(sd["fcs.0.weight"].numpy().T), q_w(sd["fcs.1.weight"].numpy().T),
                  q_w(sd["out.weight"].numpy().T)]
        self.b = [q_w(sd["fcs.0.bias"].numpy()), q_w(sd["fcs.1.bias"].numpy()), q_w(sd["out.bias"].numpy())]
        self.sat_count = 0

    def _vsat(self, a):
        lim = 1 << (V_BITS - 1)
        self.sat_count += int(np.sum((a < -lim) | (a >= lim)))
        return np.clip(a, -lim, lim - 1)

    def update(self, v, cur, kb):
        """v at 2^16, cur at 2^12 -> round_sat(beta*v + cur) at 2^16."""
        return self._vsat(rnd_shift(v * kb + (cur << (V_F + B_F - W_F)), B_F))

    def __call__(self, raw):
        """raw (N, 312, 6) int -> logits feat_t ints (N, 5), preds (N,), spike counts (N, 3)"""
        N, T, C = raw.shape
        d = raw.astype(np.int64) - self.mean
        x = sat(rnd_shift(d * self.inv, INV_F - IN_F), 16)          # in_t (N, T, 6)
        ref = x[:, 0].copy()
        v1 = np.zeros((N, 64), np.int64)
        v2 = np.zeros((N, 64), np.int64)
        vo = np.zeros((N, 5), np.int64)
        acc = np.zeros((N, 5), np.int64)
        cnt = np.zeros((N, 3), np.int64)
        one = 1 << V_F
        for t in range(T):
            s0 = np.zeros((N, 2 * C), np.int64)
            if t > 0:
                dd = x[:, t] - ref
                up, dn = dd >= self.theta, dd <= -self.theta
                ref = ref + self.theta * up - self.theta * dn
                s0 = np.concatenate([up, dn], 1).astype(np.int64)
            v1 = self.update(v1, s0 @ self.w[0] + self.b[0], self.kb)
            s1 = (v1 >= one).astype(np.int64)
            v1 = v1 - s1 * one
            v2 = self.update(v2, s1 @ self.w[1] + self.b[1], self.kb)
            s2 = (v2 >= one).astype(np.int64)
            v2 = v2 - s2 * one
            vo = self.update(vo, s2 @ self.w[2] + self.b[2], self.kbo)
            acc = acc + vo
            cnt += np.stack([s0.sum(1), s1.sum(1), s2.sum(1)], 1)
        k_t = int(round((1 << B_F) / T))
        logits = sat(rnd_shift(acc * k_t, V_F + B_F - FEAT_F), 16)
        return logits, acc.argmax(1), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(gd.PY_DIR / "runs/snn/iir/all/model.pt"))
    ap.add_argument("--out", default=str(HLS_DIR))
    ap.add_argument("--n-tb", type=int, default=100)
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    kind, theta = ckpt["filter"], ckpt["theta"]
    model = SNN(beta=ckpt["beta"], beta_out=ckpt["beta_out"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    fx = FixedSNN(ckpt)

    fold = Path(args.model).parent.name
    takes = gd.load_takes(skip_missing=args.sample)
    takes = [t for t in takes if t.block != "free" and (fold not in gd.USERS or t.user == fold)]
    X, y = gd.make_arrays(takes, gd.Filters(), kind)
    raw = np.round(X).astype(np.int64).transpose(0, 2, 1)

    with torch.no_grad():
        fl, fc = model(delta_encode(torch.from_numpy(gd.normalise(X, ckpt["mean"], ckpt["std"])), theta))
    fl, fc = fl.numpy(), fc.numpy()
    flog, fpred, cnt = fx(raw)
    print(f"model {args.model} (filter {kind}, theta {theta}), {len(y)} windows "
          f"({'test user ' + fold if fold in gd.USERS else 'all main takes: train+val, not a test score'})")
    print(f"  float accuracy {np.mean(fl.argmax(1) == y):.4f}   fixed-point accuracy {np.mean(fpred == y):.4f}")
    print(f"  fixed vs float prediction agreement {np.mean(fpred == fl.argmax(1)):.4f}, "
          f"max |logit error| {np.abs(flog / 2**FEAT_F - fl).max():.4f}, membrane saturations {fx.sat_count}")
    print(f"  spikes per window (input, h1, h2): float {fc.mean(0).round(1).tolist()}  "
          f"fixed {cnt.mean(0).round(1).tolist()}")

    out = Path(args.out)
    (out / "tb_data").mkdir(parents=True, exist_ok=True)
    T = gd.WIN_LEN
    h = ["// Generated by py_code/export_snn_hls.py - do not edit\n",
         f"// model: {Path(args.model).name} in {Path(args.model).parent}, filter: {kind}, theta: {theta}\n",
         "#pragma once\n#include \"snn1d.h\"\n\n",
         c_array("NORM_MEAN", "mean_t", fx.mean),
         c_array("NORM_INV", "inv_t", fx.inv),
         f"static const in_t THETA = {fx.theta}/{1 << IN_F}.0;\n",
         f"static const beta_t BETA = {fx.kb}/{1 << B_F}.0;\n",
         f"static const beta_t BETA_OUT = {fx.kbo}/{1 << B_F}.0;\n",
         f"static const beta_t INV_T = {int(round((1 << B_F) / T))}/{1 << B_F}.0;   // 1/{T}\n\n"]
    for name, w, b in zip(("W1", "W2", "WO"), fx.w, fx.b):
        h += [c_array(name, "wgt_t", w), c_array(name.replace("W", "B", 1), "wgt_t", b)]
    (out / "snn1d_weights.h").write_text("".join(h))

    n = min(args.n_tb, len(y))
    sel = np.linspace(0, len(y) - 1, n).round().astype(int)
    raw[sel].astype(np.int16).tofile(out / "tb_data/inputs_i16.bin")
    y[sel].astype(np.int32).tofile(out / "tb_data/labels_i32.bin")
    flog[sel].astype(np.int32).tofile(out / "tb_data/expected_i32.bin")
    cnt[sel].astype(np.int32).tofile(out / "tb_data/expected_spk_i32.bin")
    fl[sel].astype(np.float32).tofile(out / "tb_data/float_logits_f32.bin")
    print(f"wrote {out / 'snn1d_weights.h'} and {n} testbench windows in {out / 'tb_data'}")


if __name__ == "__main__":
    main()
