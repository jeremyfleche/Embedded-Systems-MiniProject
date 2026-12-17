# Build results (from vivado_part/reports/<filter>/, rot weights, 100 MHz, PYNQ-Z2 xc7z020)

## Hierarchical utilization (placed)
| Block | LUT | FF | BRAM36 | BRAM18 | DSP | Power (W, tool estimate) |
|---|---|---|---|---|---|---|
| cnn1d_0 (CNN accelerator) | 3 048–3 055 | 2 572–2 574 | 4 | 22 | 50 | 0.074–0.075 |
| snn1d_0 (SNN accelerator) | 8 488–8 494 | 8 199–8 217 | 4 | 8 | 4 | 0.099–0.100 |
| fir_compiler_0 (FIR, 19 taps) | 118 | 155 | 0 | 0 | 1 | 0.001 |
| iir_filter_0 (IIR, 2 biquads, HLS) | 720 | 2 149 | 0 | 0 | 4 | 0.009 |
| smartconnect_0 (GP0 control) | ~4 482 | 5 150 | 0 | 0 | 0 | |
| axi_smc (HP0 data) | ~1 561 | 2 101 | 0 | 0 | 0 | |

## Whole system per bitstream
| Bitstream | LUT | FF | BRAM36 / BRAM18 | DSP | WNS (ns) | Total power (W) | PS7 (W) |
|---|---|---|---|---|---|---|---|
| raw | 17 896 | 18 467 | 16 / 30 | 54 | 0.392 | 1.664 | 1.263 |
| FIR | 18 018 | 18 623 | 16 / 30 | 55 | 0.293 | 1.662 | 1.263 |
| IIR (after reset fix) | 18 610 | 20 598 | 16 / 30 | 58 | 0.939 | 1.672 | 1.263 |

Static power 0.147 W. The PS7 dominates (≈ 76 % of the estimate); CNN + SNN ≈ 0.175 W.
Note: the HLS synthesis estimates (CNN 54 DSP, SNN 13k LUT) differ from the placed numbers above; use these.
