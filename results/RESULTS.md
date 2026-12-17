# MiniProject E26 – gesture recognition on PYNQ-Z2: all results (17/12/2026)

Shared results of the group work. Every number below has a file behind it in this `results/` folder
(or in the code folders named). Tools: Vivado / Vitis / Vitis HLS 2026.1. Board: PYNQ-Z2 (xc7z020), PL clock 100 MHz.

## 1. Setup
- **Data**: 4 users (A, B, C, D), blocks b1 + b2 = 400 main takes (5 classes × 80: circle, square, triangle,
  stroke, idle) + 80 freestyle takes (no idle, free direction/start/grip). Takes = 416 frames at 104 Hz (4 s),
  6 channels (gx gy gz ax ay az, int16). Recorded in raw; filtering applied with the bit-exact filter models.
- **Window**: frames 104..415 (312 frames = 3 s), after a 1 s still lead-in. Filter state = 0 at the start of each take.
- **Split**: leave-one-user-out, 4 folds, identical for all 6 configurations. Fold k: test = b1 + b2 of user k (100),
  val = b2 of the 3 others, train = b1 of the 3 others. Split by recording, before windowing.
  Freestyle = separate robustness set, never used for training or selection.
- **Training**: augmentation = random 3D rotation ±30° (same rotation on gyro and accel), tag `rot`.
  Time-reversal augmentation was tested and rejected (hurts the main test set).
- **CNN**: 1D CNN, 3 conv layers (8/16/32 ch, k = 5) + global average pooling + FC, 3 661 parameters, fixed point in HLS.
- **SNN**: signed delta encoding (12 spike lines, θ = 0.2 chosen on validation), LIF 64-64 (β = 0.9),
  non-spiking integrating read-out (β = 0.95), surrogate gradient training; event-driven synapses in HLS.
- **Deployed models** = trained on all 400 main takes ("all" models). Held-out numbers come from the LOUO folds.

## 2. Recognition, held-out test (LOUO, 400 windows, fixed-point = what the board computes)
`results/sw/summary.csv`, `per_fold.csv`, `S*_*.json`, figure `confusion_fixed.pdf`

| Config | Float acc | Fixed acc | Macro-F1 | Idle P / R | Std over 4 users | Freestyle acc | Spikes/window |
|---|---|---|---|---|---|---|---|
| S1 CNN raw | 88.8 % | 88.8 % | 0.887 | 0.80 / 0.83 | 4.6 % | 43.8 % | – |
| S2 CNN FIR | 89.5 % | 89.5 % | 0.895 | 0.76 / 0.84 | 5.6 % | 32.5 % | – |
| S3 CNN IIR | 90.0 % | 90.0 % | 0.900 | 0.80 / 0.83 | 4.9 % | 38.8 % | – |
| S4 SNN raw | 74.8 % | 74.0 % | 0.736 | 0.76 / 0.79 | 4.6 % | 36.3 % | 4 854 |
| S5 SNN FIR | 74.0 % | 73.3 % | 0.727 | 0.76 / 0.76 | 4.5 % | 37.5 % | 4 863 |
| S6 SNN IIR | 74.5 % | 74.0 % | 0.736 | 0.78 / 0.79 | 6.9 % | 38.8 % | 4 794 |

- CNN fixed point = float on 100 % of windows; SNN fixed vs float agreement 98.3–99.0 %.
- Main confusions: CNN square→triangle and stroke→idle; SNN square↔triangle (triangle recall 0.45–0.47).
- Filter effect ≈ ±1 point, smaller than the spread between users (±5 points).
- Freestyle (other direction/start/grip) drops to 33–44 %: the models learned the protocol's way of drawing.
- SNN spikes per window (mean): input ≈ 500–560, hidden 1 ≈ 1 900, hidden 2 ≈ 2 400 (std of total ≈ 1 550).

## 3. Filters
`results/filters/filter_metrics.md|json`, figures `figs/filter_response.pdf`, `filter_traces.pdf`, `filter_psd.pdf`

| | FIR (19 taps, Q1.15, FIR Compiler) | IIR (2 biquads, coef 2^-16, HLS) |
|---|---|---|
| −3 dB / −20 dB | 12.8 Hz / 18.0 Hz | 10.5 Hz / 12.6 Hz |
| Attenuation above 20 Hz | ≥ 41.2 dB | ≥ 39.0 dB |
| Passband ripple < 5 Hz | 0.64 dB | 1.00 dB |
| Group delay 1 Hz / 5 Hz | 86.5 / 86.5 ms (9 samples, linear phase) | 35.7 / 55.7 ms |
| DC gain | 1.0000 | 0.9996 |
| Start-up transient (zero state, gravity step) | 163 ms | 500 ms (both end before the window at 1 s) |
| IIR pole radii float → quantized | – | 0.800, 0.942 → unchanged, stable |
| Noise above 15 Hz (real data) | −10 to −17 dB | −41 dB (gy only −13 dB) |
| Gesture band < 5 Hz | unchanged (±0.1 dB) | unchanged (±0.2 dB) |
| PL resources | 118 LUT, 155 FF, 1 DSP, 0.001 W | 720 LUT, 2 149 FF, 4 DSP, 0.009 W |

## 4. Hardware (placed, 100 MHz)
`results/build/build_summary.md`, Vivado reports in `vivado_part/reports/<filter>/`

| Block | LUT | FF | BRAM36 / BRAM18 | DSP | Power (Vivado estimate) |
|---|---|---|---|---|---|
| CNN accelerator (cnn1d) | 3 050 | 2 573 | 4 / 22 | 50 | 0.075 W |
| SNN accelerator (snn1d) | 8 490 | 8 210 | 4 / 8 | 4 | 0.100 W |
| Whole system raw / FIR / IIR | 17 896 / 18 018 / 18 610 | 18 467 / 18 623 / 20 598 | 16 / 30 | 54 / 55 / 58 | 1.664 / 1.662 / 1.672 W |

- Timing met: WNS raw 0.392 ns, FIR 0.293 ns, IIR 0.939 ns (critical path = SNN argmax).
- Power = Vivado tool estimate (no USB power meter); PS7 = 1.263 W of the total, static 0.147 W.
- One bitstream per filter, each with both accelerators; the PS runs CNN then SNN on the same window.

## 5. Verification
- **C simulation** (HLS testbench vs Python bit-exact model, 100 windows): CNN and SNN 100/100 bit-exact for raw, FIR and IIR.
- **C/RTL co-simulation** (Verilog, xsim, 100 windows): CNN PASS 100/100 bit-exact, latency 93 024 cycles (constant);
  SNN PASS 100/100 bit-exact, 57 483–62 799 cycles (mean 59 405). `results/sim/*/…_cosim.rpt`
- **Board replay** (windows sent over UART, board vs Python): 100 % identical predictions and logits,
  freestyle 80/80 × 6 configs (14/12) and main N = 100 per bitstream (17/12).
- **Board live** (`--dump`): every captured window re-checked in Python → 100 % identical.
- **Bug found on the board**: in the original IIR capture design `iir_filter_0/ap_rst_n` was unconnected →
  the IIR stayed in reset and the BRAM stayed at 0. Found with `gesture_app/probe.tcl`, fixed in
  `build_gesture.tcl` (reset tied to 1), verified live (flat az ≈ −8055 LSB = same DC as raw).

## 6. Timing on the board (`results/board/board_summary.md`)
| | raw | FIR | IIR |
|---|---|---|---|
| CNN latency (N = 100) | 931 µs, std 0 | 931 µs, std 0 | 931 µs, std 0 |
| SNN latency (N = 100) | 597.7 ± 14.0 µs [575–635] | 596.7 ± 13.9 µs [575–634] | 594.8 ± 13.0 µs [576–629] |
| BRAM → DDR copy | 798 µs | 798 µs | 798 µs |
- RTL co-sim predicts the board latency to ≤ 5 µs (CNN 930 vs 931 µs).
- One prediction per button press: 4 s capture (416 frames at 104 Hz) + ≈ 2.3 ms processing (copy + CNN + SNN).
  The 4 s window, not the inference, limits the prediction rate. Filter delay (86.5 ms FIR, 36–56 ms IIR) is
  signal delay, not compute time.

## 7. Live tests (17/12, guided: 10 per class, board held as in the protocol)
| Bitstream | Performer | CNN | SNN | Note |
|---|---|---|---|---|
| raw | user C | 42/50 | 37/50 | |
| raw | user B | 39/50 | 37/50 | |
| raw | user D | 56/63 | 41/63 | all attempts counted (13 were redone after a wrong prediction) |
| raw | user C (2nd series) | 37/43 | 31/43 | done by mistake before reprogramming FIR |
| FIR | user C | 32/50 | 38/50 | |
| IIR | user B | 38/50 | 26/50 | |
- Raw total (C, B, D): CNN 137/163 = 84 %, SNN 115/163 = 71 % (close to the offline 89 % / 74 %).
- All performers are in the training data of the deployed models: live = supporting result, not a held-out test.
- FIR and IIR were done by different people (C and B) with 50 captures each: ±10 points is within noise.
- Main live errors: CNN stroke→idle, triangle→square; SNN square↔triangle, stroke→idle.
- The short USB cable (it powers the board) disconnected several times during gestures; the client
  reprograms the board automatically and resumes.

## 8. Files
- Code: `py_code/` (gesture_data, train_cnn1d, train_snn, export_*_hls, eval_all, filter_figs, gesture_client),
  `hls/cnn1d`, `hls/snn1d`, `vivado_part/scripts/build_gesture.tcl`, `vitis_part/gesture_app/`, `build_all.sh`.
- Procedure followed: `docs/testing_procedure_v2.md`.
- Board logs: `py_code/runs/board/` (one CSV per session, one row per prediction).
