"""Stimulus + checker for vivado_part/.../sim_1/new/tb_fir.vhd (FIR Compiler IP).

    python tb_fir_check.py gen   [recording.csv]   -> tb/tb_fir_in.txt
    (run tb_fir in Vivado: "run all")
    python tb_fir_check.py check [recording.csv]   -> compares tb/tb_fir_out.txt

The expected output is computed bit-exactly the way FIR Compiler does it:
full-precision integer accumulation of the .coe taps, then the configured
rounding mode removes (FULL_W - Output_Width) LSBs (no saturation, wraps).
Rounding mode and Output_Width are read from the IP's .xci, so the model always
matches what is configured in Vivado.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = HERE.parent
PROJECT = PY.parent
COE = PY / "final_project_fir_norm.coe"
XCI = (PROJECT / "vivado_part/project_imu_spi_uart.srcs/sources_1/bd/data_capture_fir/ip/"
       "data_capture_fir_fir_compiler_0_0/data_capture_fir_fir_compiler_0_0.xci")
DEFAULT_REC = PY / "dataset/circle/circle_000.csv"
TB = HERE / "tb"
IN_FILE = TB / "tb_fir_in.txt"
OUT_FILE = TB / "tb_fir_out.txt"
CH = ["gx", "gy", "gz", "ax", "ay", "az"]


def load_coe(path):
    text = "\n".join(l for l in Path(path).read_text().splitlines()
                     if not l.strip().startswith(";"))
    radix = int(re.search(r"radix\s*=\s*(\d+)", text, re.I).group(1))
    m = re.search(r"coefficient_width\s*=\s*(\d+)", text, re.I)
    width = int(m.group(1)) if m else 16
    data = re.search(r"coefdata\s*=\s*(.*?);", text, re.I | re.S).group(1)
    vals = []
    for t in (t for t in re.split(r"[,\s]+", data) if t):
        v = int(t, radix)
        if radix != 10 and v >= 1 << (width - 1):
            v -= 1 << width
        vals.append(v)
    return np.array(vals, dtype=np.int64)


def ip_settings():
    p = json.loads(XCI.read_text())["ip_inst"]["parameters"]["component_parameters"]
    get = lambda k: p[k][0]["value"]
    return get("Output_Rounding_Mode"), int(get("Output_Width"))


def full_precision_width(hq, in_w=16):
    """Bits needed for sum(h*x) over all int16 inputs (signed)."""
    max_mag = (1 << (in_w - 1)) * int(np.abs(hq).sum())
    return int(np.ceil(np.log2(max_mag + 1))) + 1


def round_drop(acc, s, mode):
    """Remove s LSBs from integer array acc with FIR Compiler's rounding modes."""
    if s <= 0:
        return acc << (-s)
    half = 1 << (s - 1)
    sign = np.where(acc < 0, -1, 1)
    mag = np.abs(acc)
    if mode == "Truncate_LSBs":
        return acc >> s
    if mode == "Non_Symmetric_Rounding_Up":
        return (acc + half) >> s
    if mode == "Non_Symmetric_Rounding_Down":
        return (acc + half - 1) >> s
    if mode == "Symmetric_Rounding_to_Infinity":
        return sign * ((mag + half) >> s)
    if mode == "Symmetric_Rounding_to_Zero":
        return sign * ((mag + half - 1) >> s)
    if mode in ("Convergent_Rounding_to_Even", "Convergent_Rounding_to_Odd"):
        q, r = acc >> s, acc & ((1 << s) - 1)
        tie_up = (q & 1) == (1 if mode.endswith("Even") else 0)
        return q + (r > half) + ((r == half) & tie_up)
    raise ValueError(f"unknown rounding mode {mode}")


def wrap(v, bits):
    m = 1 << bits
    return ((v + (m >> 1)) % m) - (m >> 1)


def load_rec(path):
    return np.loadtxt(path, delimiter=",", comments="#", skiprows=2, dtype=np.int64)[:, 1:7]


def expected(x, hq, mode, out_w):
    full_w = full_precision_width(hq)
    acc = np.stack([np.convolve(x[:, c], hq)[: len(x)] for c in range(6)], axis=1)
    if mode == "Full_Precision":
        return acc, full_w, 0
    s = full_w - out_w
    return wrap(round_drop(acc, s, mode), out_w), full_w, s


def gen(rec):
    TB.mkdir(exist_ok=True)
    x = load_rec(rec)
    np.savetxt(IN_FILE, x, fmt="%d")
    print(f"{len(x)} frames from {rec.name} -> {IN_FILE}")


def check(rec):
    hq = load_coe(COE)
    mode, out_w = ip_settings()
    x = load_rec(rec)
    exp, full_w, s = expected(x, hq, mode, out_w)
    print(f"IP: {mode}, Output_Width {out_w}; full precision {full_w} bits "
          f"-> drops {s} LSBs (correct scaling needs 15)")

    got = np.loadtxt(OUT_FILE, dtype=np.int64).reshape(-1)
    n = len(got) // 6
    if len(got) % 6:
        print(f"WARNING: {len(got)} outputs is not a multiple of 6 (dropped words?)")
    got = got[: n * 6].reshape(n, 6)
    exp = exp[:n]
    print(f"frames: in {len(x)}, out {n}")

    diff = got != exp
    if not diff.any():
        print(f"BIT-EXACT: all {got.size} samples match the model")
    else:
        idx = np.argwhere(diff)
        print(f"MISMATCH: {len(idx)} of {got.size} samples differ, first ones:")
        for f, c in idx[:10]:
            print(f"  frame {f:4d} {CH[c]}: hw {got[f, c]:7d}  model {exp[f, c]:7d}")

    # scale check against the ideal filter (acc / 2^15)
    ideal = np.round(np.stack([np.convolve(x[:, c], hq)[: len(x)] for c in range(6)], 1)[:n] / 2**15)
    big = np.abs(ideal) > 1000
    if big.any():
        ratio = np.median(got[big] / ideal[big])
        print(f"hw / ideal filter output: {ratio:.4f}  (1.0 = correct scale)")
    print(f"az at rest: raw {x[-20:, 5].mean():.0f}, hw {got[-20:, 5].mean():.0f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    rec = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_REC
    {"gen": gen, "check": check}[cmd](rec)
