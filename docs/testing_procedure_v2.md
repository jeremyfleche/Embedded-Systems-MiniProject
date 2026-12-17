# Testing procedure v2: simulations → builds → board → filming

Goes with `report_and_video_outline.md` (report sections §1–§7, Tables 1–7, Fig. 1–5, video
segments 1–10) and `capture_list.md` (item IDs D*, G*, T*, L*, P*, V*). Every step below says
**what to run**, **what counts as a pass**, and **what to save → where it is used**.

**v2 (17/12):** adapted to what is already built. Changed steps are marked **[CHANGED]**, steps
already completed **[DONE]**, steps that no longer apply **[DROPPED]**. Unmarked steps are as in v1.

Scenario IDs everywhere: **S1** CNN-raw · **S2** CNN-FIR · **S3** CNN-IIR · **S4** SNN-raw ·
**S5** SNN-FIR · **S6** SNN-IIR.

### Current system (facts the steps below rely on)
- **Three bitstreams**, one per filter: `gesture_raw`, `gesture_fir`, `gesture_iir`. Each contains
  **both** accelerators (`cnn1d_0` at 0x40010000, `snn1d_0` at 0x40020000). Every capture runs the
  CNN and then the SNN on the same window, so one bitstream covers two scenarios:
  raw = S1+S4, FIR = S2+S5, IIR = S3+S6. The filter is in PL and fixed per bitstream.
- **Normalization and SNN spike encoding are inside the PL IPs**, not in the PS. The PS only copies
  the BRAM window to DDR, starts the IPs and prints the result over UART.
- **Deployed weights:** tag `rot` (3D rotation augmentation ±30°), trained on all 400 main takes
  ("all" models). Held-out numbers come from the leave-one-user-out folds (see 0.1).
- **Build everything:** `zsh build_all.sh rot iir fir raw` (export → HLS csim/synth/package →
  Vivado → Vitis), logs in `build_logs/`, Vivado reports in `vivado_part/reports/<filter>/`.
- **Program the board:** `cd vitis_part && xsdb gesture_app/run_board.tcl <raw|fir|iir>` (the
  Vitis IDE "Run" does not work: `ps7_init` error). Serial port `/dev/ttyUSB1`, 115200 baud.
- **Board I/O:** `python py_code/gesture_client.py live|replay …`, one CSV row per prediction in
  `runs/board/`. Buttons: capture = BTN2, reset = BTN0, capture LED = LD2.
- **Toolchain:** Vivado / Vitis / Vitis HLS 2026.1.

Work top to bottom. A phase only starts when the previous phase's gate is green: a wrong number
found on the board is much cheaper to fix if the simulation already proved the block is bit-exact.

| Phase | What | Where | Status |
|---|---|---|---|
| 0 | Freeze inputs, folders | PC | split **[DONE]**; folders to create |
| 1 | Python golden models, datasets, training, quantization (×6) | PC | **[DONE]**; filter figures + test metrics to do |
| 2 | Block simulations: FIR, IIR, CNN, SNN, edge cases | Vivado / Vitis HLS | csim **[DONE]**; cosim, FIR sim, edge cases to do |
| 3 | Three builds + reports | Vivado | builds **[DONE]**; hierarchical + power reports to do |
| 4 | Board tests per bitstream (timing, power, live) | PYNQ-Z2 | replay + live check **[DONE]**; N=100 timing, live 10×5, power to do |
| 5 | Robustness runs | PC + PYNQ-Z2 | freestyle + LOUO **[DONE]**; idle counts, filter choice to do |
| 6 | Compile tables and figures | PC | to do |
| 7 | Filming day | PYNQ-Z2 + OBS | to do |

> **Both models are in one bitstream [CHANGED: this is our case]**: three builds (raw / FIR / IIR)
> instead of six. Everything below still applies per scenario; in phase 3 use
> `report_utilization -hierarchical` so Table 4 can still split CNN vs SNN resources, and every
> UART line already names the model. Say this in report §5.

---

## Phase 0. Freeze the inputs (do once, before anything else)

- [x] **0.1 Fix the split [CHANGED, DONE]**: **leave-one-user-out**, 4 folds, identical for all six
      scenarios. Fold k: **test** = b1 + b2 of user k (100 takes, 20 per class), **val** = b2 of the
      other three users (selection, θ sweep, early stopping), **train** = b1 of the other three.
      Reported test numbers = mean over the 4 folds (every main take is tested exactly once, by a
      model that never saw that person). Freestyle (80 takes, 5 per shape per user, no idle) is a
      separate robustness set, never used for training or selection. Window = frames 104..415
      (312 frames = 3 s at 104 Hz); the filter runs over the whole 416-frame take, state reset to 0.
      Code: `py_code/gesture_data.py` (shared by CNN and SNN).
      **To do:** write the split to `results/split.csv` (file, user, block, take, label, fold role)
      and print class counts per split. → **L1, Table 1**
      *Why not b2 takes 1–25 / 26–50:* all six models, weights and bitstreams are already built on
      this split, and testing on an unseen person is the stronger claim.
- [ ] **0.2 Create the results tree** (on the PC, inside the repo) **[CHANGED: one build folder per bitstream]**:
      ```
      results/
        split.csv
        sim/     fir/  iir/  cnn/  snn/  edge/
        build/   raw/  fir/  iir/   (utilization, timing, power .rpt, .bit, .xsa — shared by the CNN and SNN scenario of that filter)
        S1/ … S6/
          sw/      (LOUO metrics: confusion matrix, per-class P/R)
          replay/  (board replay CSV, agreement)
          timing/  (CSV of the N-run timing test)
          live/    (CSV of live gestures, notes.txt)
          power/   (meter readings or photo of the meter)
        robustness/
        figs/      (pdf for the report, png 1920×1080 for the video)
      summary.csv  (one row per scenario, filled as you go; columns at the end of this file)
      ```
      Since one bitstream serves two scenarios, the replay / timing / live CSV of the raw build is
      split into S1 (CNN rows) and S4 (SNN rows), etc.
- [x] **0.3 UART result line [DROPPED]**: keep the current `main.c` output. Each capture already
      prints the active filter, the CNN and SNN predictions and their latencies, and
      `gesture_client.py` adds the timestamp / sequence number and writes it as CSV. No app rebuild.
- [x] **0.4 Parser [DROPPED]**: the CSV files written by `gesture_client.py` in `runs/board/` are
      the parsed logs. Every phase-4 number comes from them, not from reading the terminal by eye.
- [ ] **0.5 Note the tool versions (2026.1) and the commit hash** in `results/README.md`.

**Gate 0:** split file exists, counts are balanced.

---

## Phase 1. Python golden models and training [DONE except 1.1, 1.2, 1.7]

Order matters: the filtered datasets must come from the **bit-exact** filter models, so training
data matches what the PL will produce.

- [ ] **1.1 Filter design figures** from `filter.ipynb`, PSD re-run on the **train split only**.
      → **G1, G2 (float + quantized), G3, G4, G6**, numbers for **Table 2** (Fpass/Fstop/Astop,
      group delay at 1 Hz and 5 Hz for the IIR, pole radii after quantization)
- [ ] **1.2 Filter metrics on still segments** (first 1 s of every train take): noise RMS raw vs FIR
      vs IIR → attenuation in dB; in-band distortion on gesture segments. → **L7, Table 2**
- [x] **1.3 Generate the three datasets [CHANGED, DONE]**: done on the fly in
      `gesture_data.py` with the bit-exact FIR (19 taps Q1.15) and IIR (2 biquads) models, state
      reset per take. No separate `.npz` needed.
- [x] **1.4 Normalization stats [CHANGED, DONE]**: per preprocessing, fitted on train; they are
      compiled **into the CNN and SNN IPs** by `export_cnn_hls.py` / `export_snn_hls.py` (no PS header).
- [x] **1.5 Train six models [DONE]**: `train_cnn1d.py` / `train_snn.py`, same architecture per family,
      selection on val, `--aug-rot 30 --tag rot`. To do: save training curves + selected epoch. → **G10, Table 3**
- [x] **1.6 SNN encoder threshold [DONE]**: delta encoding, θ swept on val (IIR):
      0.05→0.895 / 0.1→0.877 / 0.2→0.892 / 0.4→0.862 / 0.8→0.798, synops 256k→80k; θ = 0.2 kept.
      → **G12, G11**
- [ ] **1.7 Test metrics per scenario (script to write: `py_code/eval_all.py`)**: for each of the six
      scenarios and each LOUO fold, float accuracy vs fixed-point accuracy, macro-F1, per-class P/R
      (idle included), confusion matrix summed over the 4 folds, SNN spike count per window.
      → **L2 (software), L3, L6, Table 5 "software" and "deployed" columns**.
      The "deployed" column = fixed-point Python, justified by board == Python bit-exact (4.3).
      Known float means (rot): CNN raw .887 / FIR .895 / IIR .900; SNN .748 / .740 / .745.
- [x] **1.8 Golden test vectors [DONE]**: `tb_data` written by `export_cnn_hls.py` /
      `export_snn_hls.py` (inputs, expected logits / spike counts, predicted class), weights as
      C headers in the HLS projects.

**Gate 1:** six fixed-point models with test accuracy, and golden vector sets saved.

---

## Phase 2. Block simulations (each block proven bit-exact before integration)

### 2A. FIR (Vivado sim of the FIR Compiler) → T4, G7, Table 2
- [ ] `python py_code/filters/tb_fir_check.py gen` (writes `tb/tb_fir_in.txt`)
- [ ] Vivado Tcl console: `source vivado_part/scripts/sim_fir_tb.tcl`, run all.
      For the screenshot, temporarily set `xsim.elaborate.debug_level` to `typical` so waveforms
      are kept (the script turns them off for speed).
- [ ] `python py_code/filters/tb_fir_check.py check`
- **Pass:** `BIT-EXACT: all … samples match the model`, ratio hw/ideal ≈ 1.0000, frames in = out,
  no "not a multiple of 6" warning.
- **Save:** console output → `results/sim/fir/check.txt`; waveform screenshot showing input,
  output, TLAST/TUSER channel framing (zoom so 6 channels of 2 frames are readable) → **T4**;
  error plot (hw − model, all zero) → **G7**.
- Note: the FIR Compiler is configured with Output_Width 17 and symmetric rounding; check that
  the Python model's rounding matches (it did on the board: live FIR captures == Python).

### 2B. IIR (Vitis HLS) → T5, G7, Table 2
- [ ] `python py_code/filters/iir_model.py` (writes `iir_in.txt`, `iir_expected.txt`)
- [x] C simulation **[DONE]** → **pass:** `416 frames, 2496 samples, 0 mismatches -> PASS`
- [ ] C synthesis → save latency, II, LUT/FF/DSP/BRAM from the synthesis report
- [ ] **C/RTL co-simulation** with the same testbench → PASS (this is the RTL proof, not only C)
- [ ] Extra stimulus: run the model and csim on a **full-scale step / max-amplitude take** and check
      for saturation events (count them in the model; expect 0 for real data). → overflow events,
      Table 2
- **Save:** `.hlsrun_csim_summary`, cosim report, synthesis report, screenshots → `results/sim/iir/`
  → **T5**; Python plot of HLS output vs float IIR (shows the quantization error in LSB) → **G7**

### 2C. CNN accelerator (HLS, `hls/cnn1d`) → T6, Table 4
- [x] **[DONE]** Testbench reads the `tb_data` vectors, runs 100 test windows, compares with the
      expected logits. Done for raw, FIR and IIR weights (`build_all.sh` re-exports and re-runs csim).
      Result: **100/100 bit-exact** for all three.
- [x] C synthesis report **[DONE]**: 101 676 cycles = 1.017 ms at 100 MHz; 35 BRAM18, 54 DSP,
      4 887 FF, 7 879 LUT. Keep the `.rpt`.
- [ ] **C/RTL co-sim on one filter (IIR)** with the same testbench.
- **Pass:** predicted class identical for 100 % of windows; logits identical (bit-exact).
- **Save:** match count ("100/100 identical"), reports → `results/sim/cnn/` → **T6, Table 4**

### 2D. SNN accelerator (HLS, `hls/snn1d`) → T6, Table 4
- [x] **[DONE]** Same as 2C: output spike counts and predicted class, **100/100 bit-exact** for all
      three filters. Float vs fixed agreement ≈ 98–99 %.
- [x] Cycles per inference **[DONE]**: 58 376 (0 spike) to 102 992 cycles (HLS estimate); 16 BRAM,
      4 DSP, 9 550 FF, 13 138 LUT; estimated Fmax 131 MHz. Event-driven synapses, so latency
      depends on spike count; on the board 579–625 µs.
- [ ] **C/RTL co-sim on one filter (IIR).**
- [ ] One trace of a few LIF neurons over the time steps (membrane rise, threshold, reset), from
      the Python model: great for video segment 6 and proves the neuron works. → **D7 support**
- **Save:** → `results/sim/snn/` → **T6, Table 4**

### 2E. PS-side software blocks [DROPPED]
Normalization, spike encoding and argmax are **inside the PL IPs**, so they are already covered
by the bit-exact csims of 2C/2D and by the board check in 4.3. Say this in report §5.

### 2F. Edge-case simulations (PDF task 5) → T7, Table 4 "edge cases" column
Run each on the filter testbenches and on the accelerator testbenches where it applies; one
line pass/fail each in `results/sim/edge/edge_cases.md`.
- [ ] **Reset mid-window**: assert reset after ~200 frames → filter state returns to zero, next
      output equals the model started from zero; accelerator returns to idle and accepts a new window.
- [ ] **Buffer boundary**: window that ends exactly at frame 415 / BRAM word 2495, and a capture
      triggered again immediately after `frame_complete`.
- [ ] **Channel framing**: FIR TLAST/TUSER: start the stream on a channel other than gx (or drop
      one word) → check that the misalignment is detected (or document that it is not).
- [ ] **Missing / malformed sample**: there is no `dropped` counter in our design; check instead
      that every capture has exactly 416 frames (count in the dump), and that a malformed replay
      packet is rejected by the app (or document that it is not).
- [ ] **Saturation**: max-amplitude input through FIR and IIR (from 2B).
- [ ] **Back-to-back inferences**: two windows with no idle cycles → second result correct.
- [x] **Board-found bug [DONE, add to the table]**: in the group design `data_capture_iir.bd`,
      `iir_filter_0/ap_rst_n` was unconnected, so the IIR stayed in reset and the BRAM stayed at 0.
      Found with `gesture_app/probe.tcl`; fixed in `build_gesture.tcl` (tied to constant 1);
      live IIR verified afterwards. Report it in §5 as a verification finding.
- **Save:** waveform screenshots of at least reset and buffer boundary → **T7**

**Gate 2:** every block bit-exact against Python; edge-case table filled.

---

## Phase 3. The three builds [CHANGED: 3 instead of 6; builds DONE]

Same clock (100 MHz), same constraints, same acquisition logic in all three; `build_gesture.tcl`
copies the group capture design and adds `cnn1d_0` + `snn1d_0`.

For each bitstream (raw, FIR, IIR):
- [x] Bitstream, `.xsa` and Vitis app **[DONE]** (`build_all.sh rot iir fir raw`).
- [ ] Save reports into `results/build/<filter>/` (open the implemented design in Vivado, or
      take them from `vivado_part/reports/<filter>/`):
      - `report_utilization` (placed) **and** `report_utilization -hierarchical` (to get the
        filter's, the CNN's and the SNN's own share) → **T2, Table 4, Table 2 resources, G16**
      - `report_timing_summary` (WNS, TNS, WHS; clock) → **T3, Table 4**
      - `report_power` (routed) → **L8 estimate, Table 6**
      - DRC / methodology summary (should be clean; note any critical warning)
- [x] **Pass [DONE]:** WNS ≥ 0. IIR 0.555 ns (before the reset fix; re-read after rebuild),
      FIR 0.293 ns, raw 0.392 ns. Critical path = SNN argmax.
      Full system ≈ 17.8–18.0k LUT, 18.3–18.6k FF, 31 BRAM, 55–57 DSP, ≈ 1.66 W (tool estimate).
- [ ] Screenshot of the block design for the FIR build and the IIR build → **T1**
- [ ] Fill `summary.csv`: LUT, FF, BRAM, DSP, WNS, clock, filter LUT/DSP share, CNN share, SNN share,
      power estimate (dynamic + static). The two scenarios of one bitstream share the totals.

**Gate 3:** three bitstreams with timing met; resource columns of Table 4 filled.

---

## Phase 4. Board tests, one bitstream at a time [CHANGED: 3 sittings cover 6 scenarios]

**Recommended order:** raw (S1+S4) → FIR (S2+S5) → IIR (S3+S6). Do **all of 4.1–4.6 in one sitting
per bitstream**, so each build is programmed once. If you already know the selected live filter,
do that bitstream with extra care because it is the final system.

Setup, same every time: PYNQ-Z2 on the same USB port (`/dev/ttyUSB1`; the cable is short, use
an extension for live gestures), 115200 baud, board idle on the table for 1 min after programming.

For each bitstream `<f>` in raw, fir, iir:

- [ ] **4.1 Program and boot.** `cd vitis_part && xsdb gesture_app/run_board.tcl <f>`. Check the
      boot line names the right filter. Short screen recording of programming for **V6** (once is enough).
- [x] **4.2 Acquisition / filter check [DONE 16/12]**: live captures on all three bitstreams,
      every window identical to the Python model ("AGREES"); flat az ≈ −8055 LSB on raw, FIR and IIR
      (DC gain 1), filtered traces smoothed. → **L5, L9**. Redo a few captures with `--dump` for
      raw vs filtered figures if needed.
- [x] **4.3 Replay = SW/HW agreement [CHANGED, DONE]**:
      `python py_code/gesture_client.py replay --set free --tag rot` → **board == Python 80/80 for all
      six scenarios** (CNN and SNN, raw/FIR/IIR). Terminal screenshot of the agreement line → **T9**.
      Because the board weights are trained on all 400 main takes, the main set is not held-out
      for them: the held-out deployed accuracy, per-class P/R and confusion matrices come from 1.7
      (fixed-point Python = board, proven here). Replay injects the window into DDR **after** the
      PL filter, so the filter itself is verified by 4.2 and 2A/2B.
- [ ] **4.4 Timing, N = 100 runs** (same N for all three bitstreams):
      `python py_code/gesture_client.py replay --set main --n 100 --tag rot` → mean ± std and run
      count of BRAM→DDR copy, CNN inference, SNN inference, UART output, end-to-end.
      Known values: CNN 931 µs (constant), SNN 579–625 µs (depends on spikes).
      Note: `copy_us` in replay ≈ 325 ms is the UART reception time, not the copy; take the copy
      time from live captures.
      **[CHANGED]** No continuous mode: one prediction per button-triggered 4 s capture (416 frames
      at 104 Hz, count checked) + ≈ 1.5 ms compute, so prediction rate ≈ 0.25/s limited by the
      window, not by inference. Add the filter **signal delay** separately (FIR 9 samples =
      86.5 ms; IIR group delay from 1.1), it is not compute time. → **L4, L5, Table 7, G15, Fig. 5**
- [ ] **4.5 Power** (if you have a USB power meter on the board's 5 V input):
      a) bitstream loaded, CPU idle loop, 30 s average; b) continuous inference loop (replay), 30 s average.
      Energy per classification = (P_b − P_a) × t_inference. Photo of the meter in both states.
      Without a meter: use the Vivado `report_power` estimate and label it "tool estimate".
      → **L8, Table 6**
- [ ] **4.6 Live test, one performer, 10 repetitions per shape + 10 idle** (idle variants mixed),
      board held as in the protocol:
      `python py_code/gesture_client.py live --port /dev/ttyUSB1 --filter <f> --tag rot --dump`.
      CNN and SNN both answer on each capture, so this one session gives S(CNN) and S(SNN).
      Live accuracy is a supporting number (Table 5 optional column / text). Note any
      misclassification in `notes.txt` with the reason (abandoned start, too fast, ...).
      → **L9**, source material for **V3–V5**
- [ ] Update `summary.csv` for both scenarios of this bitstream before moving on.

**Gate 4:** six rows of summary.csv complete: deployed accuracy, agreement, timing, power (or
"estimate"), live accuracy.

---

## Phase 5. Robustness (separate from the main results)

- [x] **5.1 Freestyle takes [DONE]** through the replay path for all six scenarios: CNN 0.33–0.34,
      SNN 0.34–0.40 ("all" models); in software LOUO, CNN base .338 vs rot30 .325–.425. Many
      freestyle takes are predicted idle; some are held differently (gravity on ax instead of az).
      → **G17, §6 text**
- [ ] **5.2 Idle false detections**: from the 1.7 confusion matrices + live logs, count idle windows
      predicted as a gesture and gestures predicted as idle, plus abandoned starts. Also mention the
      ≈ 6 % of recorded gestures cut at the end of the window. → **Table 5 idle P/R, §6 text**
- [x] **5.3 Leave-one-user-out [DONE, it is the main protocol]**. Per-user results show user B is
      the hardest (square → triangle). → **G17, §6/§7**
- [ ] **5.4 Pick the deployment filter** from Tables 2, 5 and 7 and write down the one-paragraph
      reason now, while the numbers are fresh. This decides which bitstream gets the long demo.
- Also report in §6: augmentation ablation (rotation ±30° helps the CNN, time reversal hurts the
  main test set and was rejected).

---

## Phase 6. Compile results

- [ ] Tables from `summary.csv` + the logs: **Table 2** (filters), **Table 4** (builds +
      verification), **Table 5** (recognition), **Table 6** (CNN vs SNN at the selected filter),
      **Table 7** (timing).
- [ ] Figures: **G13** confusion 2×3 grid, **G14 / Fig. 5** effect plot (accuracy bars + latency
      dots, raw/FIR/IIR × CNN/SNN), **G15** timing stacked bars, **G16** resource bars.
      Colours: raw grey, FIR blue, IIR orange; CNN solid, SNN hatched. Export PDF + PNG 1920×1080.
- [ ] Colour the **D3** 2×3 grid by result for the video title and conclusion slides.
- [ ] Cross-check: every Table 5 "deployed" number has a log file behind it; every resource
      number has an `.rpt` behind it.

---

## Phase 7. Filming day (last, everything already measured)

Setup: OBS with two sources (camera on the hand + terminal, font ≥ 20 pt), caption with the
scenario ID ("S2 – CNN + FIR"). One continuous take per bitstream (it shows two scenarios at once);
cut only the reprogramming.

- [ ] **V1** board close-up pan, **V2** each shape + 2–3 idle variants from the performer's side,
      **P1–P3** photos (if not done yet)
- [ ] **V7** raw vs filtered trace while moving the board (FIR and IIR builds, from `--dump` captures)
- [ ] **V3/V4** selected-filter bitstream: all 4 shapes + idle, continuous, CNN and SNN results
      visible on each line, sequence visibly advancing (**V9**)
- [ ] **V5** the other two bitstreams: program (cut), 2–3 gestures each, UART line visible
- [ ] **V6** a few seconds of bitstream programming (xsdb)
- [ ] **V8** one failure case (abandoned start or freestyle gesture)
- [ ] Tool screenshots not yet taken: T1, T4, T5, T6, T7, T9 (for segments 5 and 7)

---

## Quick map: step → report / video

| Step | Report | Video |
|---|---|---|
| 0.1 split | Table 1, §2 | seg 4 |
| 1.1–1.2 filter design + metrics | §3, Fig. 2a, Table 2 | seg 5 |
| 1.5–1.7 training, sweep, quantization, test metrics | §4, Table 3, Table 5 (SW + deployed) | seg 6 |
| 2A–2B filter sims | §3 verification, Table 2 | seg 5 |
| 2C–2D accelerator sims | §5, Table 4 | seg 7 |
| 2F edge cases + IIR reset bug | Table 4, §5 | seg 7 (one shot) |
| 3 builds | Table 4, Table 2 resources, Table 6 | seg 7, 9 |
| 4.2 board filter check | §3 / §5 text | seg 5 |
| 4.3 replay agreement | Table 4 agreement, §5 | seg 9 |
| 4.4 timing | Table 7, Fig. 5 | seg 9 |
| 4.5 power | Table 6 | seg 9 |
| 4.6 live | §6 text | seg 8 |
| 5 robustness | §6, §7 | seg 9 |
| 7 filming | — | seg 1–2, 8 |

---

## `summary.csv` columns (one row per scenario)

```
scenario,model,filter,bitstream,
lut,ff,bram,dsp,wns_ns,clk_mhz,filter_lut,filter_dsp,acc_lut,acc_dsp,power_est_w,
acc_float,acc_quant_sw,acc_deployed,macro_f1,idle_prec,idle_rec,agreement_pct,max_dev,
spikes_per_window,
t_copy_us,t_inf_us,t_uart_us,t_total_us,t_total_std_us,n_runs,
filter_delay_ms,pred_per_s,frames_per_capture,
p_idle_w,p_active_w,energy_per_inf_uj,
live_acc,freestyle_acc,edge_cases_passed
```
[CHANGED] `t_acq/t_filt/t_norm/t_xfer` → `t_copy` + `t_inf` (filter is in the sample stream,
normalization/encoding inside the IP); `dropped` → `frames_per_capture` (must be 416).
`lut…wns_ns`, `power_est_w` are identical for the two scenarios of one bitstream.

## Things that commonly go wrong (check before blaming the model)

- Weights in the IP not the ones of **that** filter (FIR weights in an IIR build gives a quiet
  accuracy drop): always rebuild with `build_all.sh <tag> <filter>`, which re-exports and re-packages.
- Filter state not reset between takes → first take fine, next ones drift. Reset per take as in training.
- `(s16)` cast missing when reading BRAM words → negative values become large positives.
- `XTime_GetTime()` reads 0 until the first `usleep()` (see progress report §3.1).
- Timing stamps include the UART print of the previous line: stamp before printing.
- SNN accuracy on the board lower than in Python: compare spike counts with the csim vectors first;
  encoder threshold rounding is the usual cause.
- Nothing captured on a build: run `xsdb gesture_app/probe.tcl <f>` (GPIO bit + BRAM for 20 s);
  all-zero BRAM = a block held in reset (that was the IIR bug).
- Serial "device disconnected" / no answer: replug the USB, reprogram with `run_board.tcl`.
