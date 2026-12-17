"""
Record the gesture dataset from the PYNQ-Z2 board, following the fixed recording order.

  python capture_data.py --user A --block b1 --hand R    # record one block
  python capture_data.py --user A --block free           # freestyle block
  python capture_data.py --monitor                       # just print what the board sends
  python capture_data.py --rebuild-manifest              # rescan files -> manifest.csv

Protocol: ../docs/recording/recording_protocol.md
Order:    ../docs/recording/recording_order.csv   (made by make_recording_order.py)

The board decides when to record (IMU_capture firmware + BRAM_IMU_con2):
  press the capture button -> the PL stores a 4 s window (416 frames at 104 Hz)
  -> the CPU dumps it over UART:
       # START frames=416
       0 Gx Gy Gz Ax Ay Az
       ...
       415 Gx Gy Gz Ax Ay Az
       # END
Each received window is saved as the take the screen asked for, and the script moves
on to the next take of the sheet. If the script is restarted it picks up at the
first take that has no file yet, so a crash or a quit loses nothing.

Controls (in this console window, no Enter needed):
  x       delete the previous take (asks y/n) - the script then asks for it again
  n       add a note to the previous take ("sneezed", "cable caught", ...)
  q       quit

One take: read the label aloud -> press capture -> "still" (1 s) -> "draw" -> stop dead
-> hold still until the window ends -> wait ~2 s for the transfer -> read the checks.

Output: recordings/raw/<user>_<block>/<take>_<label>.csv, raw IMU integers:

  # label=circle user=A block=b1 take=17 split=train idle_variant= hand=R preroll=104 sample_rate_hz=104 dropped=0 captured=2026-12-05T10:03:12 note=
  n,gx,gy,gz,ax,ay,az
  0,-12,40,7,-230,15,8140
  ...
plus recordings/manifest.csv (one row per take, rebuilt from the files after every change).

Works with:  python plot_imu.py file recordings/raw/A_b1/017_circle.csv
             python plot_imu_3d.py file recordings/raw/A_b1/017_circle.csv
"""

import argparse
import csv
import datetime
import queue
import sys
import threading
import time
from pathlib import Path

import serial

SERIAL_PORT = "COM7"
BAUD_RATE = 115200
SAMPLE_RATE_HZ = 104  # frames come straight from the IMU ODR (104 Hz), not a CPU timer
PREROLL_S = 1.0  # first second of each 4 s window is still (gyro bias); 3 s left to draw

PY_DIR = Path(__file__).resolve().parent
REC_DIR = PY_DIR / "recordings"
RAW_DIR = REC_DIR / "raw"
MANIFEST = REC_DIR / "manifest.csv"
ORDER_CSV = PY_DIR.parent / "docs" / "recording" / "recording_order.csv"

# ---- take checks (warnings only - the operator decides whether to press x)
SATURATION = 31000  # |raw| above this on any channel ~ full scale (+-32767)
GYRO_LSB_PER_DPS = 1000 / 8.75  # +-250 dps range
PREROLL_MOVE_DPS = 15  # gyro deviation allowed during the still lead-in
END_MOVE_DPS = 40  # gyro still turning this fast in the last 0.15 s -> shape cut off?
END_FRAMES = 16

HEADER_KEYS = ["label", "user", "block", "take", "split", "idle_variant", "hand",
               "preroll", "sample_rate_hz", "dropped", "captured", "note"]
MANIFEST_COLS = ["file", "user", "block", "take", "label", "idle_variant", "split",
                 "hand", "dropped", "captured", "note"]

# ---------------------------------------------------------------- serial


def parse_line(raw: bytes):
    """Return ("msg", text) for '#' lines, ("sample", (n, gx..az)) for data, or None."""
    try:
        text = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        return None
    if not text:
        return None
    if text.startswith("#"):
        return ("msg", text)
    parts = text.split()
    if len(parts) != 7:
        return None
    try:
        return ("sample", tuple(int(p) for p in parts))
    except ValueError:
        return None


def open_port(port):
    ser = serial.Serial(port=port, baudrate=BAUD_RATE, timeout=1, write_timeout=5)
    time.sleep(0.5)
    ser.reset_input_buffer()
    ser.reset_output_buffer()
    return ser


class Reader(threading.Thread):
    """Reads the port in the background so key handling / file writing never drops lines."""

    def __init__(self, ser):
        super().__init__(daemon=True)
        self.ser = ser
        self.q = queue.Queue()
        self.running = True

    def run(self):
        while self.running:
            ev = parse_line(self.ser.readline())
            if ev is not None:
                self.q.put(ev)


# ---------------------------------------------------------------- keyboard


def get_key():
    """Non-blocking single key press, or None. Windows console (msvcrt)."""
    try:
        import msvcrt
    except ImportError:
        return None
    if msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):  # arrow/function keys send two codes; ignore
            msvcrt.getwch()
            return None
        return ch.lower()
    return None


# ---------------------------------------------------------------- order + files


def load_order(user, block):
    """The takes of one block, in sheet order, from recording_order.csv."""
    if not ORDER_CSV.exists():
        raise SystemExit(f"{ORDER_CSV} not found - run make_recording_order.py first")
    with ORDER_CSV.open(newline="") as f:
        takes = [r for r in csv.DictReader(f) if r["user"] == user and r["block"] == block]
    if not takes:
        raise SystemExit(f"no takes for user={user} block={block} in {ORDER_CSV.name}")
    for r in takes:
        r["take"] = int(r["take"])
    return sorted(takes, key=lambda r: r["take"])


def take_path(user, block, take):
    return RAW_DIR / f"{user}_{block}" / f"{take['take']:03d}_{take['label']}.csv"


def read_header(path):
    with path.open() as f:
        first = f.readline()
    meta = {}
    for tok in first.lstrip("#").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            meta[k] = v
    return meta


def write_take(path, meta, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    note = meta.get("note", "").replace(" ", "_")  # header tokens are space-separated
    head = " ".join(f"{k}={note if k == 'note' else meta.get(k, '')}" for k in HEADER_KEYS)
    with path.open("w", newline="") as f:
        f.write(f"# {head}\n")
        f.write("n,gx,gy,gz,ax,ay,az\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")


def read_rows(path):
    with path.open() as f:
        lines = f.read().splitlines()[2:]
    return [tuple(int(v) for v in line.split(",")) for line in lines if line]


def set_note(path, note):
    meta, rows = read_header(path), read_rows(path)
    meta["note"] = note
    write_take(path, meta, rows)


def rebuild_manifest():
    """manifest.csv is always derived from the files, so it can never drift from them."""
    rows = []
    for p in sorted(RAW_DIR.glob("*/*.csv")):
        m = read_header(p)
        m["file"] = p.relative_to(REC_DIR).as_posix()
        m["note"] = m.get("note", "").replace("_", " ")
        rows.append({k: m.get(k, "") for k in MANIFEST_COLS})
    REC_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------- checks


def count_dropped(rows, expected):
    """Lines lost on the UART: missing head + gaps in n + missing tail."""
    if not rows:
        return expected
    gaps = sum(max(0, b[0] - a[0] - 1) for a, b in zip(rows, rows[1:]))
    tail = max(0, expected - (rows[-1][0] + 1)) if expected else 0
    return rows[0][0] + gaps + tail


def check_take(rows, label):
    """Heuristic warnings. Thresholds are guesses - tune them on the test block."""
    warns = []
    peak = max(abs(v) for r in rows for v in r[1:7])
    if peak > SATURATION:
        warns.append(f"near full scale (|max|={peak}) - saturated?")
    pre = int(PREROLL_S * SAMPLE_RATE_HZ)
    if len(rows) <= pre + END_FRAMES:
        return warns
    # gyro bias = median of the still part, per axis
    bias = [sorted(r[1 + i] for r in rows[:pre])[pre // 2] for i in range(3)]

    def dev_dps(r):
        return max(abs(r[1 + i] - bias[i]) for i in range(3)) / GYRO_LSB_PER_DPS

    if label != "idle":  # idle variants (pick up, wobble) are allowed to move early
        moved = max(dev_dps(r) for r in rows[: pre - 10])
        if moved > PREROLL_MOVE_DPS:
            warns.append(f"moved during the still lead-in ({moved:.0f} dps)")
        end = max(dev_dps(r) for r in rows[-END_FRAMES:])
        if end > END_MOVE_DPS:
            warns.append(f"still moving at window end ({end:.0f} dps) - shape cut off?")
    return warns


# ---------------------------------------------------------------- modes


def monitor(port):
    ser = open_port(port)
    while True:
        ev = parse_line(ser.readline())
        if ev is None:
            continue
        kind, val = ev
        print(val if kind == "msg" else " ".join(str(v) for v in val))


def pretty(take):
    s = take["label"].upper() if take["label"] != "idle" else "IDLE"
    if take.get("idle_variant"):
        s += f" ({take['idle_variant'].replace('_', ' ')})"
    return s


def record(port, user, block, hand):
    try:
        import msvcrt  # noqa: F401
    except ImportError:
        raise SystemExit("Recording uses msvcrt (Windows console). Run it in cmd/PowerShell.")

    order = load_order(user, block)

    def next_index():
        for i, t in enumerate(order):
            if not take_path(user, block, t).exists():
                return i
        return len(order)

    def show_prompt():
        i = next_index()
        done = i
        if i >= len(order):
            print(f"\n  === block {user}_{block} COMPLETE ({done}/{len(order)}) - press q ===")
            return
        t = order[i]
        nxt = f"   (then: {pretty(order[i + 1])})" if i + 1 < len(order) else ""
        print(f"\n  [{done}/{len(order)} done]  NEXT -> take {t['take']}:  {pretty(t)}{nxt}")

    ser = open_port(port)
    reader = Reader(ser)
    reader.start()

    state = "ready"  # ready | capturing | receiving | confirm_delete
    rows, expected, cur_take = [], 0, None
    print(__doc__.split("Output:")[0])
    print(f"  user {user}  block {block}  hand {hand or '?'}  ->  {RAW_DIR / f'{user}_{block}'}")
    i0 = next_index()
    if 0 < i0 < len(order):
        print(f"  resuming: {i0} take(s) of this block already on disk")
    show_prompt()

    try:
        while True:
            while True:
                try:
                    kind, val = reader.q.get_nowait()
                except queue.Empty:
                    break
                if kind == "sample":
                    if state == "receiving":
                        rows.append(val)
                    continue
                if val.startswith("# capturing"):
                    state = "capturing"
                    print("  capturing... still 1 s, then draw")
                elif val.startswith("# START"):
                    expected = 0
                    for tok in val.split():
                        if tok.startswith("frames="):
                            expected = int(tok.split("=", 1)[1])
                    i = next_index()
                    cur_take = order[i] if i < len(order) else None
                    rows, state = [], "receiving"
                    print("  receiving...", end="", flush=True)
                elif val.startswith("# END") and state == "receiving":
                    state = "ready"
                    if cur_take is None:
                        print("\n  block already complete - window NOT saved")
                        continue
                    if not rows:
                        print("\n  empty window - nothing saved")
                        show_prompt()
                        continue
                    dropped = count_dropped(rows, expected)
                    path = take_path(user, block, cur_take)
                    meta = dict(
                        label=cur_take["label"], user=user, block=block,
                        take=cur_take["take"], split=cur_take["split"],
                        idle_variant=cur_take["idle_variant"], hand=hand,
                        preroll=int(PREROLL_S * SAMPLE_RATE_HZ),
                        sample_rate_hz=SAMPLE_RATE_HZ, dropped=dropped,
                        captured=datetime.datetime.now().isoformat(timespec="seconds"),
                        note="",
                    )
                    write_take(path, meta, rows)
                    rebuild_manifest()
                    warns = check_take(rows, cur_take["label"])
                    if dropped:
                        warns.insert(0, f"{dropped} frame(s) lost on UART")
                    if expected and len(rows) != expected:
                        warns.insert(0, f"got {len(rows)} frames, expected {expected}")
                    print(f"\r  saved {path.relative_to(REC_DIR)}  ({len(rows)} frames)")
                    for w in warns:
                        print(f"    !! {w}")
                    if warns:
                        print("    -> press x to delete and redo, or carry on if it looked fine")
                    show_prompt()
                else:
                    print(f"\n  board: {val}")

            key = get_key()
            if not key:
                time.sleep(0.005)
                continue
            if state == "confirm_delete":
                i = next_index()
                prev = take_path(user, block, order[i - 1])
                if key == "y":
                    prev.unlink(missing_ok=True)
                    rebuild_manifest()
                    print(f"  deleted {prev.relative_to(REC_DIR)}")
                else:
                    print("  kept")
                state = "ready"
                show_prompt()
            elif state in ("receiving", "capturing"):
                pass  # no file actions while a window is on its way
            elif key == "x":
                i = next_index()
                if i == 0:
                    print("  nothing to delete in this block")
                else:
                    prev = take_path(user, block, order[i - 1])
                    print(f"  delete {prev.relative_to(REC_DIR)}? y/n")
                    state = "confirm_delete"
            elif key == "n":
                i = next_index()
                if i == 0:
                    print("  no take yet to add a note to")
                else:
                    prev = take_path(user, block, order[i - 1])
                    note = input(f"  note for {prev.name}: ").strip()
                    if note:
                        set_note(prev, note)
                        rebuild_manifest()
                        print("  note saved")
                    show_prompt()
            elif key == "q":
                break
    except KeyboardInterrupt:
        pass
    finally:
        reader.running = False
        ser.close()
        print(f"\n  {user}_{block}: {next_index()}/{len(order)} takes on disk; "
              f"manifest has {rebuild_manifest()} takes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--port", default=SERIAL_PORT)
    p.add_argument("--user", help="A, B, C or D")
    p.add_argument("--block", help="b1..b4 or free")
    p.add_argument("--hand", default="", choices=["", "L", "R"], help="handedness")
    p.add_argument("--monitor", action="store_true", help="only print what the board sends")
    p.add_argument("--rebuild-manifest", action="store_true",
                   help="rescan recordings/raw and rewrite manifest.csv")
    args = p.parse_args()
    if args.monitor:
        monitor(args.port)
    elif args.rebuild_manifest:
        print(f"manifest: {rebuild_manifest()} takes -> {MANIFEST}")
    elif args.user and args.block:
        record(args.port, args.user.upper(), args.block.lower(), args.hand)
    else:
        p.error("give --user and --block (or --monitor / --rebuild-manifest)")
