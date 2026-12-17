"""Shared data pipeline for the MiniProject (CNN and SNN use exactly this).

    raw take (416 x 6 int16)
      -> causal filter: raw | FIR | IIR   (bit-exact models of the hardware,
                                           zero state at the start of every take)
      -> window: frames WIN_START .. WIN_START + WIN_LEN  (after the 1 s still lead-in)
      -> normalisation: per-channel z-score, statistics from the TRAIN takes only

Split: leave-one-user-out (LOUO). Fold k: test = every main take of user k
(b1 + b2), validation = block b2 of the 3 other users, train = block b1 of the
3 other users. Each recording sits in exactly one split, and the split is made
before any windowing or augmentation. Freestyle takes (block 'free') are never
used for training or model selection; they are only evaluated separately.

Quick check, no torch needed:
    python gesture_data.py            # class counts per fold + filter sanity check
"""
from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PY_DIR = Path(__file__).resolve().parent
REC_DIR = PY_DIR / "recordings"
MANIFEST = REC_DIR / "manifest.csv"

# make the existing bit-exact filter models importable (py_code/filters/)
sys.path.insert(0, str(PY_DIR / "filters"))
from iir_model import iir_fixed, quantize  # noqa: E402  (IIR, matches iir.h / iir.cpp)
from tb_fir_check import load_coe  # noqa: E402  (FIR .coe reader)

CLASSES = ["circle", "square", "triangle", "stroke", "idle"]
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}
USERS = ["A", "B", "C", "D"]
CHANNELS = ["gx", "gy", "gz", "ax", "ay", "az"]
FILTERS = ["raw", "fir", "iir"]

FS = 104            # Hz, IMU ODR
TAKE_LEN = 416      # frames per take (4 s)
PREROLL = 104       # 1 s still lead-in
WIN_START = PREROLL # window = everything after the lead-in ...
WIN_LEN = TAKE_LEN - PREROLL  # ... = 312 frames = 3.0 s (gestures last 1.2-2.4 s
                              # and start 0.1-1.6 s after the lead-in)

FIR_COE = PY_DIR / "final_project_fir_norm.coe"
FIR_FRAC = 15       # Q1.15 taps: drop 15 LSBs -> unity DC gain
IIR_SOS = PY_DIR / "final_project_iir.txt"


# ------------------------------------------------------------------ filters
def fir_fixed(x: np.ndarray, hq: np.ndarray) -> np.ndarray:
    """FIR Compiler model: full-precision integer MAC, round half up over 15 LSBs,
    saturate to int16. Zero state at the start (as after a reset).
    If the IP is configured with another rounding mode / output width, check it
    with filters/tb_fir_check.py and adapt this function."""
    acc = np.stack([np.convolve(x[:, c], hq)[: len(x)] for c in range(x.shape[1])], 1)
    y = (acc + (1 << (FIR_FRAC - 1))) >> FIR_FRAC
    return np.clip(y, -32768, 32767)


class Filters:
    def __init__(self):
        self.hq = load_coe(FIR_COE).astype(np.int64)
        self.iir_b, self.iir_a = quantize(np.loadtxt(IIR_SOS))

    def apply(self, x: np.ndarray, kind: str) -> np.ndarray:
        """x: int (T, 6) raw take -> int (T, 6). Filter state never crosses takes."""
        x = x.astype(np.int64)
        if kind == "raw":
            return x
        if kind == "fir":
            return fir_fixed(x, self.hq)
        if kind == "iir":
            return iir_fixed(x, self.iir_b, self.iir_a)
        raise ValueError(kind)


# ------------------------------------------------------------------ takes
@dataclass
class Take:
    file: str
    user: str
    block: str
    take: int
    label: str
    idle_variant: str
    data: np.ndarray  # (416, 6) int raw


def load_takes(manifest: Path = MANIFEST, skip_missing: bool = False) -> list[Take]:
    takes = []
    with open(manifest, newline="") as f:
        for r in csv.DictReader(f):
            path = REC_DIR / r["file"]
            if skip_missing and not path.exists():
                continue
            x = np.loadtxt(path, delimiter=",", comments="#", skiprows=2, dtype=np.int64)
            if x.shape != (TAKE_LEN, 7) or np.any(np.diff(x[:, 0]) != 1):
                raise ValueError(f"{path}: bad shape {x.shape} or frame counter gap")
            takes.append(Take(r["file"], r["user"], r["block"], int(r["take"]),
                              r["label"], r["idle_variant"], x[:, 1:7]))
    return takes


def louo_split(takes: list[Take], test_user: str) -> dict[str, list[Take]]:
    main = [t for t in takes if t.block != "free"]
    return {
        "train": [t for t in main if t.user != test_user and t.block == "b1"],
        "val": [t for t in main if t.user != test_user and t.block == "b2"],
        "test": [t for t in main if t.user == test_user],
        "free": [t for t in takes if t.block == "free" and t.user == test_user],
    }


def all_users_split(takes: list[Take]) -> dict[str, list[Take]]:
    """Deployment model: train on b1 of everybody, select on b2 of everybody.
    No held-out test here: the LOUO folds are the test result to report."""
    main = [t for t in takes if t.block != "free"]
    return {
        "train": [t for t in main if t.block == "b1"],
        "val": [t for t in main if t.block == "b2"],
        "test": [],
        "free": [t for t in takes if t.block == "free"],
    }


# ------------------------------------------------------------------ arrays
def make_arrays(takes: list[Take], filt: Filters, kind: str):
    """-> X float32 (N, 6, WIN_LEN) filtered, NOT normalised; y int64 (N,)"""
    X = np.empty((len(takes), 6, WIN_LEN), np.float32)
    y = np.empty(len(takes), np.int64)
    for i, t in enumerate(takes):
        f = filt.apply(t.data, kind)           # filter the WHOLE take (transient in lead-in)
        X[i] = f[WIN_START:WIN_START + WIN_LEN].T
        y[i] = CLASS_IDX[t.label]
    return X, y


def norm_stats(X_train: np.ndarray):
    """Per-channel mean / std over all train windows and time steps."""
    mean = X_train.mean(axis=(0, 2))
    std = X_train.std(axis=(0, 2)) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


def normalise(X, mean, std):
    return (X - mean[None, :, None]) / std[None, :, None]


# ------------------------------------------------------------------ self-check
if __name__ == "__main__":
    takes = load_takes(skip_missing="--sample" in sys.argv)
    print(f"{len(takes)} takes loaded")
    for u in USERS:
        s = louo_split(takes, u)
        print(f"fold test={u}: " + ", ".join(
            f"{k} {len(v)} " + str({c: sum(t.label == c for t in v) for c in CLASSES})
            for k, v in s.items() if k != "free"))
    filt = Filters()
    x = takes[0].data
    for k in FILTERS:
        y = filt.apply(x, k)
        print(f"{k}: az still mean {y[60:100, 5].mean():8.1f} (raw {x[60:100, 5].mean():8.1f}), "
              f"gx std in lead-in {y[30:100, 0].std():6.2f}")
