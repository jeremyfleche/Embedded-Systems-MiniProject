"""
3D visualization of the IMU: board orientation + the "pen" trace you draw in the air.

  Live from the board:   python plot_imu_3d.py live [--port COM7] [--pen x|y|z|-x|-y|-z]
  Replay a recording:    python plot_imu_3d.py file circle_001.csv [--pen x]

Why a pen trace and not a 3D position path:
  Position needs accelerometer data integrated twice; with a consumer IMU the error
  grows with t^2 and the path is garbage after ~0.5 s. Orientation only needs the gyro
  integrated once, corrected for tilt by gravity, so it stays accurate for a gesture.
  The tip of a pointer sticking out of the board then traces the shape you draw -
  like a laser pointer on a sphere. That trace is also a good input for the neural net.

Keys (live window):  c = clear trace   r = re-zero orientation (recalibrate gyro bias)
                     1 top view   2 front   3 side   0 default
Hold the board still for ~1 s at start (and after 'r') so the gyro bias is measured.
"""

import argparse
import queue
import threading
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from plot_imu import (
    AXIS_COLORS,
    BAUD_RATE,
    GYRO_DPS_PER_LSB,
    INK_SECONDARY,
    SAMPLE_RATE_HZ,
    SERIAL_PORT,
    file_sample_rate,
    parse_line,
)

DT = 1.0 / SAMPLE_RATE_HZ
GYRO_RAD_PER_LSB = np.deg2rad(GYRO_DPS_PER_LSB)
KP = 1.0  # how strongly gravity corrects tilt drift (Mahony filter gain)
BIAS_SAMPLES = SAMPLE_RATE_HZ  # 1 s of stillness to estimate gyro bias
TRAIL_SECONDS = 4
PEN_COLOR = "#6250d6"  # violet - next palette slot, distinct from the x/y/z axis colors
BOARD_FACE, BOARD_EDGE = "#d9d8d2", "#52514e"


# ---------------------------------------------------------------- orientation filter


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _exp_so3(w):
    """Rotation matrix for rotation vector w (Rodrigues)."""
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + _skew(w)
    k = _skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * (k @ k)


class Orientation:
    """Mahony complementary filter: gyro integration + gravity tilt correction.
    R maps board coordinates -> world coordinates (world z = up). Yaw is not
    corrected (no magnetometer), so it drifts slowly - fine for gesture-length windows."""

    def __init__(self, rate_hz=SAMPLE_RATE_HZ):
        self.dt = 1.0 / rate_hz
        self.bias_samples = int(round(rate_hz))  # 1 s of stillness
        self.reset()

    def reset(self):
        self.R = np.eye(3)
        self.bias = np.zeros(3)
        self._bias_acc = []
        self.calibrated = False
        self.R0 = np.eye(3)
        self.heading_deg = 0.0  # accumulated turn about world vertical (gimbal-lock free)

    def update(self, gyro_raw, accel_raw):
        g = np.asarray(gyro_raw, float)
        a = np.asarray(accel_raw, float)
        if not self.calibrated:
            self._bias_acc.append(g)
            if len(self._bias_acc) >= self.bias_samples:
                self.bias = np.mean(self._bias_acc, axis=0)
                # start level with gravity so the board isn't shown tilted
                self.R = self._level_from_accel(np.mean(a, axis=0) if a.ndim > 1 else a)
                self.R0 = self.R.copy()
                self.calibrated = True
            return
        # heading: gyro rate rotated into world frame, vertical component integrated
        w_world = self.R @ ((g - self.bias) * GYRO_RAD_PER_LSB)
        self.heading_deg += np.degrees(w_world[2] * self.dt)
        w = (g - self.bias) * GYRO_RAD_PER_LSB
        n = np.linalg.norm(a)
        if n > 0:
            up_meas = a / n  # accelerometer at rest reads "up"
            up_est = self.R.T @ np.array([0.0, 0.0, 1.0])
            w = w + KP * np.cross(up_meas, up_est)
        self.R = self.R @ _exp_so3(w * self.dt)
        u, _, vt = np.linalg.svd(self.R)  # keep R a clean rotation
        self.R = u @ vt

    @staticmethod
    def _level_from_accel(a):
        z = a / (np.linalg.norm(a) or 1)  # board-frame up
        x = np.cross([0, 1, 0], z)
        if np.linalg.norm(x) < 1e-6:
            x = np.cross([1, 0, 0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return np.vstack([x, y, z])  # rows = world axes in board frame -> board->world


# ---------------------------------------------------------------- axis mapping

# How IMU axes map onto board axes. "y,x,-z" means: board X = IMU Y, board Y = IMU X,
# board Z = -IMU Z. Swapping two axes alone would mirror the coordinate system (rotations
# would turn the wrong way), so a swap always needs one sign flip; flipping Z also makes
# the upside-down IMU (Z pointing down) show the board level and right side up.
DEFAULT_AXES = "y,x,-z"


def axis_matrix(spec: str) -> np.ndarray:
    """'y,x,-z' -> 3x3 signed permutation M with board = M @ imu. Must be a rotation."""
    parts = [t.strip().lower() for t in spec.split(",")]
    if len(parts) != 3:
        raise SystemExit(f"--axes needs 3 entries like 'y,x,-z', got {spec!r}")
    M = np.zeros((3, 3))
    for row, t in enumerate(parts):
        sign = -1.0 if t.startswith("-") else 1.0
        name = t.lstrip("+-")
        if name not in ("x", "y", "z"):
            raise SystemExit(f"--axes: bad axis {t!r}")
        M[row, "xyz".index(name)] = sign
    if sorted(np.abs(M).argmax(axis=1)) != [0, 1, 2]:
        raise SystemExit(f"--axes {spec!r}: each of x, y, z must be used exactly once")
    if np.linalg.det(M) < 0:
        raise SystemExit(f"--axes {spec!r} is a mirror image (rotations would turn backwards); "
                         "flip the sign of one axis, e.g. 'y,x,-z'")
    return M


# ---------------------------------------------------------------- drawing

PEN_AXES = {
    "x": [1, 0, 0],
    "y": [0, 1, 0],
    "z": [0, 0, 1],
    "-x": [-1, 0, 0],
    "-y": [0, -1, 0],
    "-z": [0, 0, -1],
}

# PYNQ-sized flat box in board coordinates (arbitrary units)
_BX, _BY, _BZ = 0.45, 0.3, 0.03
_CORNERS = np.array(
    [
        [sx * _BX, sy * _BY, sz * _BZ]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]
)
_FACES = [
    [0, 1, 3, 2],
    [4, 5, 7, 6],
    [0, 1, 5, 4],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 3, 7, 5],
]


class Scene:
    def __init__(self, pen_axis, title):
        self.pen = np.array(PEN_AXES[pen_axis], float)
        self.trail = []
        self.fig = plt.figure(figsize=(8, 8))
        self.fig.patch.set_facecolor("#fcfcfb")
        # computed_zorder=False: draw in zorder (axes on top) instead of matplotlib's
        # depth sorting, which hides lines behind the board box
        self.ax = self.fig.add_subplot(projection="3d", computed_zorder=False)
        ax = self.ax
        ax.set_facecolor("#fcfcfb")
        lim = 1.1
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("world X", color=INK_SECONDARY)
        ax.set_ylabel("world Y", color=INK_SECONDARY)
        ax.set_zlabel("world Z (up)", color=INK_SECONDARY)
        ax.tick_params(colors=INK_SECONDARY, labelsize=8)
        self.title = self.fig.suptitle(
            title, x=0.02, ha="left", color=INK_SECONDARY, fontsize=10
        )

        self.board = Poly3DCollection(
            [], facecolor=BOARD_FACE, edgecolor=BOARD_EDGE, linewidths=0.8, alpha=0.35,
            zorder=1,  # semi-transparent and drawn first, so axes show through it
        )
        ax.add_collection3d(self.board)
        # board's own x/y/z axes (same colors as the 2D plot)
        self.axis_lines = {
            k: ax.plot([], [], [], color=c, linewidth=2.5, label=f"board {k.upper()}",
                       zorder=10)[0]
            for k, c in AXIS_COLORS.items()
        }
        (self.pen_line,) = ax.plot(
            [], [], [], color=INK_SECONDARY, linewidth=1, linestyle="--", zorder=9
        )
        (self.trail_line,) = ax.plot(
            [], [], [], color=PEN_COLOR, linewidth=2, label="pen trace", zorder=11
        )
        (self.tip,) = ax.plot([], [], [], "o", color=PEN_COLOR, markersize=8, zorder=12)
        ax.legend(
            loc="upper right", frameon=False, labelcolor=INK_SECONDARY, fontsize=9
        )

    def push(self, R):
        self.trail.append(R @ self.pen)
        max_len = TRAIL_SECONDS * SAMPLE_RATE_HZ
        if len(self.trail) > max_len:
            del self.trail[:-max_len]

    def draw(self, R):
        pts = _CORNERS @ R.T
        self.board.set_verts([pts[f] for f in _FACES])
        for i, k in enumerate("xyz"):
            e = R[:, i] * 0.6
            self.axis_lines[k].set_data_3d([0, e[0]], [0, e[1]], [0, e[2]])
        tip = R @ self.pen
        self.pen_line.set_data_3d([0, tip[0]], [0, tip[1]], [0, tip[2]])
        self.tip.set_data_3d([tip[0]], [tip[1]], [tip[2]])
        if self.trail:
            t = np.array(self.trail)
            self.trail_line.set_data_3d(t[:, 0], t[:, 1], t[:, 2])
        else:
            self.trail_line.set_data_3d([], [], [])


# ---------------------------------------------------------------- live / replay


class QueueReader(threading.Thread):
    """Background serial reader; every sample goes to the filter (none skipped)."""

    def __init__(self, port):
        super().__init__(daemon=True)
        import serial

        self.ser = serial.Serial(port, BAUD_RATE, timeout=1)
        time.sleep(2)
        self.ser.reset_input_buffer()
        self.ser.readline()
        self.q = queue.Queue()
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
            self.q.put(s)


VIEWS = {"1": (90, -90), "2": (0, -90), "3": (0, 0), "0": (30, -60)}  # (elev, azim)


def attitude_text(filt):
    """Mounting-independent readout (Euler yaw/pitch/roll gimbal-locks when the
    IMU's X axis is vertical, e.g. an upright Pmod - so it is not used here)."""
    heading = (filt.heading_deg + 180.0) % 360.0 - 180.0
    up_now = filt.R.T @ np.array([0.0, 0.0, 1.0])      # world up in IMU coordinates
    up_start = filt.R0.T @ np.array([0.0, 0.0, 1.0])
    tilt = np.degrees(np.arccos(np.clip(up_now @ up_start, -1, 1)))
    i = int(np.argmax(np.abs(up_now)))
    down_axis = ("-" if up_now[i] > 0 else "+") + "XYZ"[i]
    return f"heading {heading:7.1f}°   tilt {tilt:5.1f}°   board {down_axis} points down"


def live(port, pen, M):
    reader = QueueReader(port)
    reader.start()
    filt = Orientation()
    scene = Scene(pen, "Hold still to calibrate gyro bias...")

    def on_key(ev):
        if ev.key == "c":
            scene.trail.clear()
        elif ev.key == "r":
            filt.reset()
            scene.trail.clear()
        elif ev.key in VIEWS:
            scene.ax.view_init(*VIEWS[ev.key])

    scene.fig.canvas.mpl_connect("key_press_event", on_key)
    rate = {"t0": time.time(), "count": 0, "hz": 0.0}

    def update(_):
        while True:
            try:
                s = reader.q.get_nowait()
            except queue.Empty:
                break
            rate["count"] += 1
            filt.update(M @ np.array(s[1:4]), M @ np.array(s[4:7]))
            if filt.calibrated:
                scene.push(filt.R)
        dt = time.time() - rate["t0"]
        if dt >= 1.0:                                  # measured samples/s actually arriving
            rate["hz"], rate["t0"], rate["count"] = rate["count"] / dt, time.time(), 0
        if filt.calibrated:
            scene.title.set_text(
                attitude_text(filt) + "\n"
                f"pen = board {pen}  |  axes {a.axes}  |  {rate['hz']:.0f} samples/s (expect {SAMPLE_RATE_HZ})"
                f"  |  dropped: {reader.dropped}\n"
                "keys: c clear · r re-zero · 1 top · 2 front · 3 side · 0 default view"
            )
        scene.draw(filt.R)

    _anim = FuncAnimation(scene.fig, update, interval=40, cache_frame_data=False)
    plt.show()


def file_preroll(path):
    """preroll=N (still frames at the start) from the '# label=...' header, or None."""
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            for tok in line.lstrip("#").split():
                if tok.startswith("preroll=") and tok[8:].isdigit():
                    return int(tok[8:])
    return None


def replay(path, pen, M):
    data = np.genfromtxt(path, delimiter=",", comments="#")
    data = data[~np.isnan(data).any(axis=1)].astype(int)
    rate = file_sample_rate(path)  # 104 Hz for board-captured windows
    filt = Orientation(rate)
    pre = file_preroll(path)  # still lead-in length written by capture_data.py (52 or 104)
    if pre:
        filt.bias_samples = pre
    # use the first samples as the still period for bias, then run the filter over the rest
    Rs = []
    for row in data:
        filt.update(M @ row[1:4], M @ row[4:7])
        if filt.calibrated:
            Rs.append(filt.R.copy())
    if not Rs:
        raise SystemExit(
            f"{path}: need more than {filt.bias_samples} samples (still lead-in + gesture)"
        )
    scene = Scene(pen, f"{path}  |  replay @ {rate:g} Hz")
    frame_step = max(1, round(rate / 25))  # ~25 fps animation, real-time playback

    def update(i):
        k = min(i * frame_step, len(Rs) - 1)
        scene.trail = [R @ scene.pen for R in Rs[: k + 1]]
        scene.draw(Rs[k])

    _anim = FuncAnimation(
        scene.fig,
        update,
        frames=len(Rs) // frame_step + 1,
        interval=40,
        repeat=True,
        cache_frame_data=False,
    )
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="mode", required=True)
    pl = sub.add_parser("live")
    pl.add_argument("--port", default=SERIAL_PORT)
    pl.add_argument("--pen", default="x", choices=PEN_AXES)
    pl.add_argument("--axes", default=DEFAULT_AXES, help="IMU->board axis map, e.g. 'y,x,-z' or 'x,y,z'")
    pf = sub.add_parser("file")
    pf.add_argument("path")
    pf.add_argument("--pen", default="x", choices=PEN_AXES)
    pf.add_argument("--axes", default=DEFAULT_AXES, help="IMU->board axis map, e.g. 'y,x,-z' or 'x,y,z'")
    a = p.parse_args()
    M = axis_matrix(a.axes)
    live(a.port, a.pen, M) if a.mode == "live" else replay(a.path, a.pen, M)
