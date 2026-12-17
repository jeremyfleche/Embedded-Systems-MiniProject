"""Bit-exact Python model of the HLS IIR (vitis_part/iir_filter) + test vectors.

Filter: MATLAB elliptic low-pass, 2 biquads (py_code/final_project_iir.txt),
Direct-Form I, MATLAB section order (the shrinking section first).

Fixed point (must match iir.h):
    coefficients : Q2.16, 18 bit           (ap_fixed<18,2>)
    internal data: input << 8, 26 bit      (ap_fixed<26,18,AP_RND,AP_SAT>)
    per section  : full-precision sum of the 5 products,
                   round half up to 8 fraction bits, saturate to 26 bit
    output       : round half up to integer, saturate to int16
State starts at zero (same as the hardware after reset).

    python iir_model.py   -> writes the HLS testbench files to
                             vitis_part/iir_filter/tb/
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = HERE.parent
SOS_FILE = PY / "final_project_iir.txt"
REC = PY / "dataset/circle/circle_000.csv"
TB_DIR = PY.parent / "vitis_part/iir_filter/tb"

COEF_FRAC = 16
GUARD = 8
DATA_BITS = 26


def quantize(sos):
    b = np.round(sos[:, :3] * 2**COEF_FRAC).astype(np.int64)
    a = np.round(sos[:, 4:6] * 2**COEF_FRAC).astype(np.int64)
    return b, a


def iir_fixed(x, b, a):
    """x: int array (T, 6) -> int16-range array (T, 6). Zero initial state."""
    lo, hi = -(1 << (DATA_BITS - 1)), (1 << (DATA_BITS - 1)) - 1
    T, C = x.shape
    out = np.empty((T, C), np.int64)
    for c in range(C):
        st = [[0, 0, 0, 0] for _ in range(len(b))]      # x1 x2 y1 y2 per section
        for t in range(T):
            v = int(x[t, c]) << GUARD
            for s in range(len(b)):
                x1, x2, y1, y2 = st[s]
                acc = (int(b[s, 0]) * v + int(b[s, 1]) * x1 + int(b[s, 2]) * x2
                       - int(a[s, 0]) * y1 - int(a[s, 1]) * y2)
                y = (acc + (1 << (COEF_FRAC - 1))) >> COEF_FRAC   # round half up
                y = min(max(y, lo), hi)                            # saturate
                st[s] = [v, x1, y, y1]
                v = y
            o = (v + (1 << (GUARD - 1))) >> GUARD
            out[t, c] = min(max(o, -32768), 32767)
    return out


if __name__ == "__main__":
    sos = np.loadtxt(SOS_FILE)
    b, a = quantize(sos)
    x = np.loadtxt(REC, delimiter=",", comments="#", skiprows=2, dtype=np.int64)[:, 1:7]
    y = iir_fixed(x, b, a)
    TB_DIR.mkdir(parents=True, exist_ok=True)
    np.savetxt(TB_DIR / "iir_in.txt", x, fmt="%d")
    np.savetxt(TB_DIR / "iir_expected.txt", y, fmt="%d")
    print("Q2.16 coefficients for iir.h  [b0 b1 b2 a1 a2]:")
    print(np.column_stack([b, a]))
    print(f"{len(x)} frames -> {TB_DIR / 'iir_in.txt'} and iir_expected.txt")
