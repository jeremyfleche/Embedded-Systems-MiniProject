"""PC side of the gesture demo (talks to vitis_part/gesture_app over the PYNQ-Z2 UART).

    pip install pyserial          (once)

Live demo: press the capture button on the board, draw a shape, read the result.
    python gesture_client.py live --port /dev/ttyUSB1
    python gesture_client.py live --port /dev/ttyUSB1 --dump    # + save every window,
          and check that Python (bit-exact model) gives the same prediction as the board
    python gesture_client.py live --port /dev/ttyUSB1 --dump --guided 10   # guided test:
          asks for 10 captures of each class in turn; after each one Enter = keep, r = redo,
          q = stop; prints accuracy + confusion per model at the end (kept captures only)

Replay: send recorded takes (filtered here with the bit-exact filter models) to the
board and compare the board's answers with the Python fixed-point models.
    python gesture_client.py replay --port /dev/ttyUSB1 --filter iir --set free
    python gesture_client.py replay --port /dev/ttyUSB1 --filter iir --set main --n 100
  --set free : the 80 freestyle takes, never used for training (a real unseen test)
  --set main : the 400 main takes; the deployed "all" model was trained on them, so only
               the board/Python agreement and the timings mean something here.
The --filter must be the filter of the bitstream on the board (it is checked).

Every result line is appended to a CSV log (runs/board/<mode>_<filter>_<date>.csv).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import gesture_data as gd

try:
    import serial  # pyserial
except ImportError:
    sys.exit("pyserial missing: pip install pyserial")

try:
    import termios
    SERIAL_ERRORS = (serial.SerialException, OSError, termios.error)
except ImportError:                                   # Windows
    SERIAL_ERRORS = (serial.SerialException, OSError)

P_RE = re.compile(r"^P (.*)$")
FIELDS = ["seq", "src", "filter", "model", "pred", "name", "t_ms", "lat_us", "copy_us", "logits", "spikes"]
LOG_COLS = ["pc_time", "label", "take"] + FIELDS + ["py_pred", "py_logits", "match", "kept"]


def parse_p(line: str) -> dict | None:
    m = P_RE.match(line)
    if not m:
        return None
    d = dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)
    d.setdefault("spikes", "")
    return d


def load_fixed_models(kind: str, tag: str = ""):
    """Fixed-point models of the weights that are in the bitstream (the 'all' models).
    tag: models trained with --tag <tag> (runs/cnn1d_<tag>/, runs/snn_<tag>/)."""
    import torch
    from export_cnn_hls import FixedCNN
    from export_snn_hls import FixedSNN
    out = {}
    for name, sub, cls in (("CNN", "cnn1d", FixedCNN), ("SNN", "snn", FixedSNN)):
        p = gd.PY_DIR / "runs" / (f"{sub}_{tag}" if tag else sub) / kind / "all" / "model.pt"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck["filter"] != kind:
            sys.exit(f"{p} was trained with filter {ck['filter']}, not {kind}")
        out[name] = cls(ck)
    return out


def py_predict(models, win: np.ndarray) -> dict:
    """win (312, 6) int -> {'CNN': (pred, logits), 'SNN': (pred, logits)}"""
    lc, pc = models["CNN"](win)
    ls, ps, _ = models["SNN"](win[None])
    return {"CNN": (int(pc), ",".join(map(str, lc))), "SNN": (int(ps[0]), ",".join(map(str, ls[0])))}


class Board:
    def __init__(self, port: str, baud: int = 115200):
        self.s = serial.Serial(port, baud, timeout=0.1)
        time.sleep(0.2)
        self.s.reset_input_buffer()

    def readline(self, timeout: float) -> str | None:
        end = time.time() + timeout
        buf = b""
        while time.time() < end:
            c = self.s.readline()
            if c:
                buf += c
                if buf.endswith(b"\n"):
                    return buf.decode(errors="replace").strip()
        return buf.decode(errors="replace").strip() if buf else None

    def ping(self) -> bool:
        self.s.reset_input_buffer()
        self.s.write(b"p")
        for _ in range(20):
            line = self.readline(0.5)
            if line == "# pong":
                return True
        return False

    def send_window(self, win: np.ndarray):
        assert win.shape == (gd.WIN_LEN, 6)
        self.s.write(b"r" + win.astype("<i2").tobytes())


def open_log(mode: str, kind: str):
    d = gd.PY_DIR / "runs" / "board"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{mode}_{kind}_{dt.datetime.now():%Y%m%d_%H%M%S}.csv"
    f = open(p, "w", newline="")
    w = csv.DictWriter(f, LOG_COLS, extrasaction="ignore")
    w.writeheader()
    return p, f, w


def stats(name, vals):
    if vals:
        a = np.array(vals, float)
        print(f"  {name}: mean {a.mean():.0f} us, min {a.min():.0f}, max {a.max():.0f}, n={len(a)}")


# ------------------------------------------------------------------ live
def guided_summary(kept_rows):
    """Accuracy and confusion per model over the kept guided captures."""
    if not kept_rows:
        return
    print("\n=== guided live test: kept captures only ===")
    for m in ("CNN", "SNN"):
        rs = [r for r in kept_rows if r["model"] == m]
        if not rs:
            continue
        cm = np.zeros((len(gd.CLASSES), len(gd.CLASSES)), int)
        for r in rs:
            cm[gd.CLASSES.index(r["label"]), int(r["pred"])] += 1
        print(f"{m}: {np.trace(cm)}/{cm.sum()} correct = {np.trace(cm) / cm.sum():.3f}")
        print("  true \\ pred " + " ".join(f"{c[:5]:>6}" for c in gd.CLASSES))
        for i, c in enumerate(gd.CLASSES):
            print(f"  {c:<11} " + " ".join(f"{v:>6}" for v in cm[i]))


def cmd_live(args):
    b = Board(args.port)
    if not b.ping():
        sys.exit("no answer from the board ('p' -> '# pong'): wrong port, or the app is not running")
    kind = args.filter
    models = load_fixed_models(kind, args.tag) if args.dump else None
    logp, f, log = open_log("live", kind)
    win_dir = None
    if args.dump:
        b.s.write(b"d")
        win_dir = logp.with_suffix("")
        win_dir.mkdir(exist_ok=True)
    # guided mode: N captures per class, in CLASSES order; after each one keep it or redo it
    plan = [c for c in gd.CLASSES for _ in range(args.guided)] if args.guided else []
    k = 0
    kept_rows: list[dict] = []
    if args.resume:                                   # continue an interrupted guided test
        with open(args.resume, newline="") as fr:
            kept_rows = [r for r in csv.DictReader(fr) if r.get("kept") == "1"]
        k = max((int(r["take"]) for r in kept_rows), default=0)
        print(f"resuming {args.resume}: {k} captures already kept, continuing at {k + 1}")
        for r in kept_rows:                           # copy them into the new log: it is complete on its own
            log.writerow(r)
        f.flush()
    print(f"board OK. Log: {logp}")

    def prompt():
        if plan:
            n_cls = plan[:k + 1].count(plan[k])
            print(f"\n>>> Capture {k + 1}/{len(plan)}: {plan[k].upper()} ({n_cls}/{args.guided})"
                  f" -> press BTN2, then {'keep the board still' if plan[k] == 'idle' else 'draw the shape'}")

    if plan:
        print("Guided test. After each result: Enter = keep, r = redo, q = stop.")
        prompt()
    else:
        print("Press the capture button on the board, then draw the shape. Ctrl-C to stop.\n")

    def capture_done(rows):
        nonlocal k, frames, pending
        keep = True
        if plan:
            ans = input("    Enter = keep | r = redo | q = stop : ").strip().lower()
            if ans == "q":
                raise KeyboardInterrupt
            keep = ans != "r"
            for r in rows:
                r["label"], r["take"] = plan[k], k + 1
            if keep:
                kept_rows.extend(rows)
                k += 1
            else:
                print("    -> discarded, do it again")
            frames, pending = [], {}
        for r in rows:
            log.writerow({**r, "kept": int(keep)})
        f.flush()
        if plan:
            b.s.reset_input_buffer()            # ignore anything captured during the question
        if plan and k >= len(plan):
            print("\nall captures done")
            raise KeyboardInterrupt
        prompt()

    def recover(e):
        """USB link lost (the short cable powers the board): wait for the port, reprogram, reconnect."""
        print(f"\n[link lost: {e}]\n  -> replug the USB cable if it came out; the board is reprogrammed automatically...")
        try:
            b.s.close()
        except Exception:
            pass
        while True:
            while not Path(args.port).exists():
                time.sleep(0.5)
            time.sleep(2)
            try:
                r = subprocess.run(["xsdb", "gesture_app/run_board.tcl", kind], cwd=gd.PY_DIR.parent / "vitis_part",
                                   capture_output=True, text=True, timeout=120)
            except FileNotFoundError:
                sys.exit("xsdb not found: run  export PATH=/tools/2026.1/Vitis/bin:/tools/2026.1/Vivado/bin:$PATH"
                         f"  then continue with  --resume {logp}")
            except subprocess.TimeoutExpired:
                r = None
            if r is not None and r.returncode == 0:
                try:
                    nb = Board(args.port)
                    if nb.ping():
                        break
                except SERIAL_ERRORS:
                    pass
            elif r is not None:
                print("  xsdb: " + " | ".join((r.stdout + r.stderr).strip().splitlines()[-3:]))
            print("  board not ready, retrying in 3 s (replug the USB cable if needed)")
            time.sleep(3)
        if args.dump:
            nb.s.write(b"d")
        print("  board reprogrammed, continuing")
        return nb

    pending: dict[str, dict] = {}
    frames: list[list[int]] = []
    try:
        while True:
          try:
            line = b.readline(1.0)
            if not line:
                continue
            if line.startswith("# gesture app ready") and f"filter={kind.upper()}" not in line:
                print(f"[WARNING] board says {line!r} but --filter is {kind}")
            p = parse_p(line)
            if p:
                if p["filter"].lower() != kind:
                    print(f"[WARNING] board filter {p['filter']} != --filter {kind}")
                pending[p["model"]] = p
                print(f"#{p['seq']:>3} {p['model']}: {p['name']:<8} (accelerator {int(p['lat_us']) / 1000:.2f} ms)"
                      + (f"  spikes {p['spikes']}" if p["spikes"] else ""))
                if not args.dump and len(pending) == 2:
                    rows = [{"pc_time": time.time(), **q} for q in pending.values()]
                    pending = {}
                    capture_done(rows)
                continue
            if line.startswith("W "):
                frames.append([int(v) for v in line.split()[2:8]])
            elif line == "# END" and frames:
                take = np.array(frames, np.int64)
                frames = []
                seq = next(iter(pending.values()))["seq"] if pending else "x"
                np.savetxt(win_dir / f"window_{seq}.csv", np.column_stack([np.arange(len(take)), take]),
                           fmt="%d", delimiter=",", header="frame,gx,gy,gz,ax,ay,az (as stored in BRAM, after the PL filter)")
                rows = []
                py = py_predict(models, take[gd.WIN_START:gd.WIN_START + gd.WIN_LEN]) if len(take) == gd.TAKE_LEN else None
                if py is None:
                    print(f"[WARNING] window has {len(take)} frames, expected {gd.TAKE_LEN}")
                for m, p in pending.items():
                    r = {"pc_time": time.time(), **p}
                    if py:
                        ok = int(p["pred"]) == py[m][0] and p["logits"] == py[m][1]
                        r.update(py_pred=py[m][0], py_logits=py[m][1], match=int(ok))
                        print(f"     {m}: Python bit-exact model {'AGREES' if ok else 'DIFFERS: ' + py[m][1]}")
                    rows.append(r)
                pending = {}
                capture_done(rows)
            elif line.startswith("#"):
                print(line)
          except SERIAL_ERRORS as e:
            if args.no_auto:
                raise
            b = recover(e)
            frames, pending = [], {}
            prompt()
    except KeyboardInterrupt:
        pass
    except SERIAL_ERRORS as e:
        print(f"\n[ERROR] serial link lost ({e}). Replug the USB cable, reprogram the board, then continue with"
              f"\n  --resume {logp}")
    finally:
        if args.dump:
            try:
                b.s.write(b"d")
            except Exception:
                pass
        f.close()
        guided_summary(kept_rows)
        print(f"\nlog saved in {logp}")


# ------------------------------------------------------------------ replay
def cmd_replay(args):
    kind = args.filter
    takes = gd.load_takes(skip_missing=args.sample)
    takes = [t for t in takes if (t.block == "free") == (args.set == "free")]
    if args.n and args.n < len(takes):
        takes = [takes[i] for i in np.linspace(0, len(takes) - 1, args.n).round().astype(int)]
    filt = gd.Filters()
    X, y = gd.make_arrays(takes, filt, kind)
    wins = np.round(X).astype(np.int64).transpose(0, 2, 1)           # (N, 312, 6)
    print(f"computing the Python bit-exact predictions for {len(takes)} takes ...")
    models = load_fixed_models(kind, args.tag)
    py = [py_predict(models, w) for w in wins]

    b = Board(args.port)
    if not b.ping():
        sys.exit("no answer from the board ('p' -> '# pong'): wrong port, or the app is not running")
    logp, f, log = open_log(f"replay_{args.set}", kind)
    res = {"CNN": [], "SNN": []}
    lat = {"CNN": [], "SNN": []}
    for i, (t, w) in enumerate(zip(takes, wins)):
        b.s.reset_input_buffer()
        b.send_window(w)
        got = {}
        end = time.time() + 5
        while len(got) < 2 and time.time() < end:
            line = b.readline(1.0)
            if line and line.startswith("# replay error"):
                print(line)
                break
            p = parse_p(line or "")
            if p and p["src"] == "replay":
                got[p["model"]] = p
        if len(got) < 2:
            print(f"[{i}] {t.file}: no answer from the board, skipped")
            continue
        if got["CNN"]["filter"].lower() != kind:
            sys.exit(f"the board runs the {got['CNN']['filter']} bitstream, not {kind}: wrong --filter")
        msg = []
        for m in ("CNN", "SNN"):
            p = got[m]
            ok = int(p["pred"]) == py[i][m][0] and p["logits"] == py[i][m][1]
            res[m].append((int(p["pred"]), py[i][m][0], int(y[i]), ok))
            lat[m].append(int(p["lat_us"]))
            log.writerow({"pc_time": time.time(), "label": t.label, "take": t.file, **p,
                          "py_pred": py[i][m][0], "py_logits": py[i][m][1], "match": int(ok)})
            msg.append(f"{m} {p['name']:<8}{'' if ok else ' (!= Python)'}")
        f.flush()
        print(f"[{i + 1:>3}/{len(takes)}] {t.label:<8} {t.file:<40} " + "  ".join(msg))
    f.close()

    print(f"\n=== replay {args.set}, filter {kind}, {len(res['CNN'])} windows ===")
    for m in ("CNN", "SNN"):
        r = np.array(res[m], dtype=object)
        if not len(r):
            continue
        agree = np.mean([x[3] for x in r])
        acc = np.mean([x[0] == x[2] for x in r])
        print(f"{m}: board == Python bit-exact model (pred + logits): {agree:.3f}   "
              f"board accuracy: {acc:.3f}" + ("  (training data, not a test score)" if args.set == "main" else ""))
        stats(f"{m} accelerator latency", lat[m])
        cm = np.zeros((5, 5), int)
        for bp, _, yt, _ in r:
            cm[yt, bp] += 1
        print("  confusion (rows = true, cols = board pred): " + " ".join(c[:4] for c in gd.CLASSES))
        for k, c in enumerate(gd.CLASSES):
            print(f"    {c:<8} " + " ".join(f"{v:4d}" for v in cm[k]))
    print(f"log: {logp}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("live", "replay"):
        s = sub.add_parser(name)
        s.add_argument("--port", required=True, help="e.g. /dev/ttyUSB1 (Linux) or COM5 (Windows)")
        s.add_argument("--filter", choices=gd.FILTERS, default="iir", help="filter of the bitstream on the board")
        s.add_argument("--tag", default="", help="weights in the bitstream come from runs/cnn1d_<tag> and runs/snn_<tag>")
    sub.choices["live"].add_argument("--dump", action="store_true",
                                     help="also receive every 416-frame window, save it and check it in Python")
    sub.choices["live"].add_argument("--guided", type=int, default=0, metavar="N",
                                     help="guided test: N captures per class (circle, square, triangle, stroke, idle), "
                                          "keep or redo each one, accuracy at the end")
    sub.choices["live"].add_argument("--resume", metavar="LOG.csv",
                                     help="continue an interrupted --guided test from its log (kept captures are copied)")
    sub.choices["live"].add_argument("--no-auto", action="store_true",
                                     help="do not reprogram the board automatically when the USB link is lost")
    sub.choices["replay"].add_argument("--set", choices=["free", "main"], default="free")
    sub.choices["replay"].add_argument("--n", type=int, default=0, help="only N takes (evenly spread)")
    sub.choices["replay"].add_argument("--sample", action="store_true", help="skip takes missing on disk")
    args = ap.parse_args()
    {"live": cmd_live, "replay": cmd_replay}[args.mode](args)


if __name__ == "__main__":
    main()
