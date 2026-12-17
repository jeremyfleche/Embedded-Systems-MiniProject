"""filter_figs.py - FIR / IIR filter figures and metrics for the report (procedure 1.1-1.2).

    python3 filter_figs.py                 # ~1 min, needs numpy + matplotlib (no scipy)

Uses the exact coefficients and bit-exact fixed-point models of the hardware
(gesture_data.Filters: FIR Compiler Q1.15, HLS IIR 2 biquads Q?.16).

Output:
  results/figs/filter_response.{pdf,png}   |H(f)| and group delay, FIR vs IIR (float and quantized)
  results/figs/filter_traces.{pdf,png}     raw / FIR / IIR on the same recording (gyro z, accel z)
  results/figs/filter_psd.{pdf,png}        average spectrum of raw / FIR / IIR on the train takes (b1)
  results/filters/filter_metrics.md        Table 2 numbers: cut-off, attenuation, delay, noise RMS,
                                           pole radii, start-up transient, saturations
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import gesture_data as gd

FS = gd.FS
OUT = gd.PY_DIR.parent / "results"
STILL = slice(60, 104)        # frames >= 60: after the start-up transient of both filters (FIR 17, IIR 52)


# ------------------------------------------------------------------ frequency responses
def freq_resp(b, a, f):
    z = np.exp(-2j * np.pi * f / FS)
    return np.polyval(b[::-1], z) / np.polyval(a[::-1], z)


def sos_resp(sos, f):
    h = np.ones_like(f, complex)
    for s in sos:
        h *= freq_resp(s[:3], s[3:], f)
    return h


def group_delay(h, f):
    ph = np.unwrap(np.angle(h))
    return -np.gradient(ph, 2 * np.pi * f / FS)     # samples


def psd(x, nseg=128):
    """Welch-like average periodogram, Hann window, 50 % overlap; x (T,) -> (f, P)."""
    w = np.hanning(nseg)
    segs = [x[i:i + nseg] for i in range(0, len(x) - nseg + 1, nseg // 2)]
    P = np.mean([np.abs(np.fft.rfft((s - s.mean()) * w)) ** 2 for s in segs], 0) / (w ** 2).sum() / FS
    return np.fft.rfftfreq(nseg, 1 / FS), P


def main():
    filt = gd.Filters()
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    (OUT / "filters").mkdir(parents=True, exist_ok=True)

    # ---- coefficients
    h_fir = filt.hq / 2 ** gd.FIR_FRAC
    sos_f = np.loadtxt(gd.IIR_SOS)                                   # [b0 b1 b2 1 a1 a2]
    bq, aq = filt.iir_b, filt.iir_a                                  # ints at 2^16
    sos_q = np.column_stack([bq / 2 ** 16, np.ones(len(bq)), aq / 2 ** 16])
    f = np.linspace(0.01, FS / 2, 2000)
    H = {"FIR (Q1.15)": freq_resp(h_fir, np.array([1.0]), f),
         "IIR float": sos_resp(sos_f, f),
         "IIR quantized (2^-16)": sos_resp(sos_q, f)}
    poles = np.concatenate([np.roots([1, s[4], s[5]]) for s in sos_q])
    poles_f = np.concatenate([np.roots([1, s[4], s[5]]) for s in sos_f])

    def at(hh, fx):
        return hh[np.argmin(np.abs(f - fx))]

    def f_at_db(hh, db):
        mag = 20 * np.log10(np.abs(hh) / np.abs(hh[0]))
        i = np.argmax(mag < db)
        return float(f[i]) if i else float("nan")

    met = {"fs_hz": FS, "fir_taps": len(h_fir), "fir_dc_gain": float(h_fir.sum()),
           "iir_dc_gain_quant": float(abs(H["IIR quantized (2^-16)"][0]))}
    for name, hh in H.items():
        gd_ = group_delay(hh, f)
        met[name] = {"f_-3dB_hz": f_at_db(hh, -3), "f_-20dB_hz": f_at_db(hh, -20),
                     "gain_db_at_10hz": float(20 * np.log10(abs(at(hh, 10)))),
                     "gain_db_at_20hz": float(20 * np.log10(abs(at(hh, 20)))),
                     "min_stopband_atten_db_above_20hz": float(-20 * np.log10(np.abs(hh[f > 20]).max())),
                     "passband_ripple_db_below_5hz": float(np.abs(20 * np.log10(np.abs(hh[f < 5]))).max()),
                     "group_delay_samples_1hz": float(at(gd_, 1)), "group_delay_samples_5hz": float(at(gd_, 5)),
                     "group_delay_ms_1hz": float(at(gd_, 1) / FS * 1000), "group_delay_ms_5hz": float(at(gd_, 5) / FS * 1000)}
    met["iir_pole_radius_float"] = sorted(float(r) for r in np.abs(poles_f))
    met["iir_pole_radius_quant"] = sorted(float(r) for r in np.abs(poles))
    met["iir_stable_after_quantization"] = bool(np.all(np.abs(poles) < 1))

    # ---- data: train takes (block b1), all users
    takes = [t for t in gd.load_takes() if t.block == "b1"]
    out = {k: [filt.apply(t.data, k) for t in takes] for k in gd.FILTERS}
    # noise = power above 15 Hz (no gesture content there), signal band = below 5 Hz, from the mean PSD
    bands = {}
    for k in gd.FILTERS:
        hi, lo = [], []
        for c in range(6):
            fr = psd(out[k][0][STILL.start:, c].astype(float))[0]        # skip the start-up transient
            P = np.mean([psd(y[STILL.start:, c].astype(float))[1] for y in out[k]], 0)
            df = fr[1] - fr[0]
            hi.append(P[fr > 15].sum() * df)
            lo.append(P[(fr > 0.2) & (fr < 5)].sum() * df)
        bands[k] = (np.sqrt(hi), np.sqrt(lo))
    met["noise_rms_above_15hz_lsb"] = {k: dict(zip(gd.CHANNELS, map(float, bands[k][0]))) for k in gd.FILTERS}
    met["noise_atten_db_above_15hz"] = {k: dict(zip(gd.CHANNELS, map(float, 20 * np.log10(bands[k][0] / bands["raw"][0]))))
                                        for k in ("fir", "iir")}
    met["signal_change_db_below_5hz"] = {k: dict(zip(gd.CHANNELS, map(float, 20 * np.log10(bands[k][1] / bands["raw"][1]))))
                                         for k in ("fir", "iir")}
    # start-up transient: zero state + constant input (gravity offset, az ~ -8000 LSB) -> frames to stay within 1 %
    step = np.full((gd.TAKE_LEN, 6), -8000, np.int64)
    trans = {}
    for k in ("fir", "iir"):
        y = filt.apply(step, k)[:, 5]
        bad = np.where(np.abs(y + 8000) > 80)[0]
        n = int(bad.max()) + 1 if len(bad) else 0
        trans[k] = {"frames": n, "ms": float(n / FS * 1000), "before_window_start": bool(n <= gd.WIN_START)}
    met["startup_transient"] = trans
    # gesture distortion: relative RMS error vs raw after the best integer delay (0..15), gesture window
    dist, lag = {}, {}
    for k in ("fir", "iir"):
        best = None
        for d in range(16):
            e = s_ = 0.0
            for y, t in zip(out[k], takes):
                x = t.data[gd.WIN_START - d: gd.TAKE_LEN - d].astype(float)
                yy = y[gd.WIN_START:].astype(float)
                x, yy = x - x.mean(0), yy - yy.mean(0)
                e, s_ = e + ((yy - x) ** 2).sum(0), s_ + (x ** 2).sum(0)
            r = np.sqrt(e / s_)
            if best is None or r.mean() < best[1].mean():
                best = (d, r)
        lag[k], dist[k] = best[0], dict(zip(gd.CHANNELS, map(float, best[1])))
    met["gesture_distortion_rel_rms"] = dist
    met["gesture_best_lag_samples"] = lag
    (OUT / "filters/filter_metrics.json").write_text(json.dumps(met, indent=1))

    # ---- markdown table
    fq, iq = met["FIR (Q1.15)"], met["IIR quantized (2^-16)"]
    md = ["# Filter metrics (generated by py_code/filter_figs.py, fs = 104 Hz)\n",
          "| | FIR (19 taps, Q1.15, FIR Compiler) | IIR (2 biquads, 2^-16 coef, HLS) |", "|---|---|---|",
          f"| -3 dB cut-off | {fq['f_-3dB_hz']:.2f} Hz | {iq['f_-3dB_hz']:.2f} Hz |",
          f"| -20 dB frequency | {fq['f_-20dB_hz']:.2f} Hz | {iq['f_-20dB_hz']:.2f} Hz |",
          f"| min. attenuation above 20 Hz | {fq['min_stopband_atten_db_above_20hz']:.1f} dB | {iq['min_stopband_atten_db_above_20hz']:.1f} dB |",
          f"| passband ripple below 5 Hz | {fq['passband_ripple_db_below_5hz']:.2f} dB | {iq['passband_ripple_db_below_5hz']:.2f} dB |",
          f"| group delay 1 Hz / 5 Hz | {fq['group_delay_ms_1hz']:.1f} / {fq['group_delay_ms_5hz']:.1f} ms "
          f"({fq['group_delay_samples_1hz']:.1f} / {fq['group_delay_samples_5hz']:.1f} samples) | "
          f"{iq['group_delay_ms_1hz']:.1f} / {iq['group_delay_ms_5hz']:.1f} ms "
          f"({iq['group_delay_samples_1hz']:.1f} / {iq['group_delay_samples_5hz']:.1f} samples) |",
          f"| DC gain | {met['fir_dc_gain']:.4f} | {met['iir_dc_gain_quant']:.4f} |",
          f"| start-up transient (zero state, -8000 LSB step, 1 %) | {trans['fir']['frames']} frames = {trans['fir']['ms']:.0f} ms | "
          f"{trans['iir']['frames']} frames = {trans['iir']['ms']:.0f} ms (window starts at frame {gd.WIN_START}) |",
          f"| best alignment delay on gestures | {lag['fir']} samples | {lag['iir']} samples |",
          f"| IIR pole radii float -> quantized | – | {', '.join(f'{r:.4f}' for r in met['iir_pole_radius_float'])} -> "
          f"{', '.join(f'{r:.4f}' for r in met['iir_pole_radius_quant'])} (stable: {met['iir_stable_after_quantization']}) |",
          "", "Noise = RMS above 15 Hz (no gesture content), signal = RMS 0.2-5 Hz, b1 takes, LSB:", "",
          "| channel | noise raw | noise FIR | noise IIR | FIR noise dB | IIR noise dB | FIR signal dB | IIR signal dB | FIR distortion | IIR distortion |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    nz, sg = met["noise_rms_above_15hz_lsb"], met["signal_change_db_below_5hz"]
    for c in gd.CHANNELS:
        md.append(f"| {c} | {nz['raw'][c]:.1f} | {nz['fir'][c]:.2f} | {nz['iir'][c]:.2f} | "
                  f"{met['noise_atten_db_above_15hz']['fir'][c]:.1f} | {met['noise_atten_db_above_15hz']['iir'][c]:.1f} | "
                  f"{sg['fir'][c]:+.2f} | {sg['iir'][c]:+.2f} | {100 * dist['fir'][c]:.1f} % | {100 * dist['iir'][c]:.1f} % |")
    md.append("\nDistortion = RMS(filtered - raw shifted by the best delay) / RMS(raw) on the 3 s gesture window; "
              "it includes the removed > 10 Hz content (hand tremor, sensor noise).")
    (OUT / "filters/filter_metrics.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"raw": "0.55", "fir": "tab:blue", "iir": "tab:orange"}

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for name, hh in H.items():
        c = col["fir"] if name.startswith("FIR") else col["iir"]
        ls = "--" if "float" in name else "-"
        ax[0].plot(f, 20 * np.log10(np.abs(hh) + 1e-12), ls, color=c, label=name)
        g = group_delay(hh, f) / FS * 1000
        g[np.abs(hh) < 0.1] = np.nan                     # meaningless where |H| < -20 dB
        ax[1].plot(f, g, ls, color=c, label=name)
    ax[0].set(xlabel="frequency (Hz)", ylabel="|H| (dB)", ylim=(-80, 5), title="Magnitude response")
    ax[1].set(xlabel="frequency (Hz)", ylabel="group delay (ms)", xlim=(0, 15), title="Group delay (where |H| > -20 dB)")
    ax[0].axvspan(0, 5, color="0.9", zorder=0, label="gesture band (< 5 Hz)")
    for a in ax:
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"figs/filter_response.{e}", dpi=160)

    t0 = next(t for t in takes if t.label == "circle")
    tt = np.arange(gd.TAKE_LEN) / FS
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, constrained_layout=True)
    for i, ch in enumerate(("gz", "az")):
        c = gd.CHANNELS.index(ch)
        for k in gd.FILTERS:
            ax[i].plot(tt, filt.apply(t0.data, k)[:, c], color=col[k], lw=1.4 if k != "raw" else 0.9, label=k.upper())
        ax[i].axvline(gd.WIN_START / FS, color="k", ls=":", lw=1)
        ax[i].set(ylabel=f"{ch} (LSB)")
        ax[i].grid(alpha=.3)
    ax[0].legend(ncol=3, fontsize=8)
    ax[0].set_title(f"Same recording ({t0.file}), raw vs FIR vs IIR; dotted line = start of the model window")
    ax[1].set_xlabel("time (s)")
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"figs/filter_traces.{e}", dpi=160)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for i, ch in enumerate(("gz", "az")):
        c = gd.CHANNELS.index(ch)
        for k in gd.FILTERS:
            P = np.mean([psd(y[:, c].astype(float))[1] for y in out[k]], 0)
            fr = psd(out[k][0][:, c].astype(float))[0]
            ax[i].semilogy(fr, P, color=col[k], label=k.upper())
        ax[i].set(xlabel="frequency (Hz)", ylabel="PSD (LSB²/Hz)", title=f"{ch}, mean over {len(takes)} train takes")
        ax[i].grid(alpha=.3, which="both")
        ax[i].legend(fontsize=8)
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"figs/filter_psd.{e}", dpi=160)
    print(f"\nwrote {OUT / 'figs'} (filter_response, filter_traces, filter_psd) and {OUT / 'filters'}")


if __name__ == "__main__":
    main()
