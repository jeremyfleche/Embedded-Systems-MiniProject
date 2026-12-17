# Board tests 17/12 (PYNQ-Z2, 100 MHz, rot weights, "all" models)

Board == Python bit-exact model on 100 % of predictions (replay and live, all filters).

## Timing (replay N = 100 main takes per bitstream, + live captures)
| Bitstream | CNN latency (µs) | SNN latency (µs) mean ± std [min–max] | BRAM→DDR copy (µs, live) |
|---|---|---|---|
| raw | 931 ± 0 | 597.7 ± 14.0 [575–635] | 798 |
| FIR | 931 ± 0 | 596.7 ± 13.9 [575–634] | 798 |
| IIR | 931 ± 0 | 594.8 ± 13.0 [576–629] | 798 |
Compute per capture ≈ 2.3 ms (copy + CNN + SNN) vs 4 s capture window → 1 prediction per button press.
Replay `copy_us` (~325 ms) = UART reception of the window, not a board cost.

## Live guided tests (10 per class, board held as in protocol; "r" = gesture badly performed)
| Session | Bitstream | Performer | CNN | SNN | Redone |
|---|---|---|---|---|---|
| live_raw_20261217_145217 | raw | P1 = user C | 42/50 | 37/50 | 0 |
| live_raw_20261217_150838 | raw | P2 = user B | 39/50 | 37/50 | 1 |
| live_raw_20261217_152652 | raw | P3 = user D | 56/63 (all attempts) | 41/63 (all attempts) | 13, redone because of wrong predictions → all 63 attempts counted |
| live_fir_20261217_154055 | raw (by mistake, bitstream not reprogrammed) | P1 = user C | 37/43 | 31/43 | – |
| live_fir_20261217_155024 | FIR | P1 = user C | 32/50 | 38/50 | 2 |
| live_iir_20261217_155958 | IIR | P2 = user B | 38/50 | 26/50 | 0 |
Raw total (users C, B, D; all attempts, 163): CNN 137/163 = 84 %, SNN 115/163 = 71 %.
All three performers are in the training data of the deployed "all" models (not a held-out test).
FIR (user C) and IIR (user B) were done by different performers: do not compare them directly.
Main live errors: CNN stroke→idle, triangle→square; SNN square↔triangle, stroke→idle.
Per-filter live numbers are one performer × 50 captures: ±10 points is within noise; the filter
comparison comes from the offline LOUO test (400 windows).
