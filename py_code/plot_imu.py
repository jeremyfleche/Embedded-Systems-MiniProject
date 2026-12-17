"""
Visualize IMU samples from the PYNQ-Z2 board.

  Live, rolling plot from the serial port:
      python plot_imu.py live            [--port COM7] [--seconds 5] [--units]

  Plot a saved recording (CSV with columns n,gx,gy,gz,ax,ay,az; header optional):
      python plot_imu.py file circle_001.csv  [--units]

Board line format (helloworld.c):  n Gx Gy Gz Ax Ay Az\r\n  at 100 Hz.
"""

import argparse
import collections
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import re

import numpy as np
from matplotlib.animation import FuncAnimation

SERIAL_PORT = "COM7"
BAUD_RATE = 115200
SAMPLE_RATE_HZ = 100

# Raw LSB -> physical units (keep in sync with the comment in helloworld.c / your IMU's datasheet)
GYRO_DPS_PER_LSB = (
    8.75 / 1000.0
)  # measured from yaw/pitch/roll.csv: fits a +-4000 dps range, not 8.75 (+-250)
ACCEL_MS2_PER_LSB = (
    0.122 / 1000.0 * 9.80665
)  # set to 0.061 if your range is +-2 g on LSM6DS3/DSL

# Fixed categorical order: x, y, z always get the same color in every plot.
AXIS_COLORS = {"x": "#2a78d6", "y": "#eb6834", "z": "#1baf7a"}
INK_PRIMARY, INK_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ---------------------------------------------------------------- serial


def parse_line(line: bytes):
    """Return (n, gx, gy, gz, ax, ay, az) or None for a partial/garbled line."""
    try:
        parts = line.decode("ascii").split()
        if len(parts) != 7:
            return None
        return tuple(int(p) for p in parts)
    except (UnicodeDecodeError, ValueError):
        return None


class SerialReader(threading.Thread):
    """Reads the port in the background so plotting never causes dropped samples."""

    def __init__(self, port, maxlen):
        super().__init__(daemon=True)
        import serial

        self.ser = serial.Serial(port, BAUD_RATE, timeout=1)
        time.sleep(2)
        self.ser.reset_input_buffer()
        self.ser.readline()  # first line is usually partial
        self.buf = collections.deque(maxlen=maxlen)
        self.lock = threading.Lock()
        self.dropped = 0
        self._last_n = None

    def run(self):
        while True:
            s = parse_line(self.ser.readline())
            if s is None:
                continue
            if self._last_n is not None and s[0] != self._last_n + 1:
                self.dropped += max(0, s[0] - self._last_n - 1)
            self._last_n = s[0]
            with self.lock:
                self.buf.append(s)

    def snapshot(self):
        with self.lock:
            return np.array(self.buf, dtype=float) if self.buf else np.empty((0, 7))


# ---------------------------------------------------------------- plotting


def make_figure(units: bool):
    """Two stacked panels sharing time - gyro and accel have different units,
    so they get separate y-axes in separate panels (never one dual-axis chart)."""
    fig, (ax_g, ax_a) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    fig.patch.set_facecolor("#fcfcfb")
    labels = [
        ("Gyroscope", "deg/s" if units else "raw LSB"),
        ("Accelerometer", "m/s^2" if units else "raw LSB"),
    ]
    lines = {}
    for ax, (title, unit), key in zip((ax_g, ax_a), labels, ("g", "a")):
        ax.set_facecolor("#fcfcfb")
        ax.set_title(title, loc="left", color=INK_PRIMARY, fontsize=11)
        ax.set_ylabel(unit, color=INK_SECONDARY)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9)
        for axis, color in AXIS_COLORS.items():
            (lines[key + axis],) = ax.plot(
                [], [], color=color, linewidth=2, label=axis.upper()
            )
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.0),
            frameon=False,
            ncol=3,
            labelcolor=INK_SECONDARY,
            borderaxespad=0.2,
        )
    ax_a.set_xlabel("time (s)", color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig, ax_g, ax_a, lines


def file_sample_rate(path, default=SAMPLE_RATE_HZ):
    """sample_rate_hz=... from the '# label=...' header line (104 for board-captured
    windows, 100 for older CPU-timed recordings); default if absent."""
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            m = re.search(r"sample_rate_hz=([0-9.]+)", line)
            if m:
                return float(m.group(1))
    return default


def to_series(data: np.ndarray, units: bool, rate=SAMPLE_RATE_HZ):
    """data columns: n gx gy gz ax ay az -> (t, gyro[3,N], accel[3,N])."""
    t = (
        data[:, 0] - data[0, 0]
    ) / rate  # time from sample counter, not PC clock
    g, a = data[:, 1:4].T, data[:, 4:7].T
    if units:
        g, a = g * GYRO_DPS_PER_LSB, a * ACCEL_MS2_PER_LSB
    return t, g, a


def set_lines(lines, t, g, a):
    for i, axis in enumerate("xyz"):
        lines["g" + axis].set_data(t, g[i])
        lines["a" + axis].set_data(t, a[i])


def live(port, seconds, units):
    reader = SerialReader(port, maxlen=seconds * SAMPLE_RATE_HZ)
    reader.start()
    fig, ax_g, ax_a, lines = make_figure(units)

    def update(_):
        data = reader.snapshot()
        if len(data) < 2:
            return list(lines.values())
        t, g, a = to_series(data, units)
        t = t - t[-1]  # newest sample at 0, history negative
        set_lines(lines, t, g, a)
        ax_a.set_xlim(-seconds, 0)
        for ax, v in ((ax_g, g), (ax_a, a)):
            lo, hi = v.min(), v.max()
            pad = 0.1 * (hi - lo or 1)
            ax.set_ylim(lo - pad, hi + pad)
        fig.suptitle(
            f"Live IMU  |  dropped samples: {reader.dropped}",
            x=0.01,
            ha="left",
            color=INK_SECONDARY,
            fontsize=9,
        )
        return list(lines.values())

    _anim = FuncAnimation(
        fig, update, interval=50, cache_frame_data=False
    )  # ~20 fps redraw
    plt.show()


def from_file(path, units):
    data = np.genfromtxt(path, delimiter=",", comments="#")
    data = data[~np.isnan(data).any(axis=1)]  # drops a header row if present
    fig, ax_g, ax_a, lines = make_figure(units)
    rate = file_sample_rate(path)
    t, g, a = to_series(data, units, rate)
    set_lines(lines, t, g, a)
    for ax in (ax_g, ax_a):
        ax.relim()
        ax.autoscale_view()
    fig.suptitle(
        f"{Path(path).name}  |  {len(data)} samples @ {rate:g} Hz  |  {t[-1]:.2f} s",
        x=0.01,
        ha="left",
        color=INK_SECONDARY,
        fontsize=9,
    )
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="mode", required=True)
    pl = sub.add_parser("live")
    pl.add_argument("--port", default=SERIAL_PORT)
    pl.add_argument("--seconds", type=int, default=5)
    pl.add_argument("--units", action="store_true", help="convert to deg/s and m/s^2")
    pf = sub.add_parser("file")
    pf.add_argument("path")
    pf.add_argument("--units", action="store_true")
    args = p.parse_args()
    if args.mode == "live":
        live(args.port, args.seconds, args.units)
    else:
        from_file(args.path, args.units)
