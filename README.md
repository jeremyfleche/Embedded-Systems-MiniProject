# Embedded Systems MiniProject E26 – IMU gesture recognition on PYNQ-Z2 (CNN vs SNN, raw / FIR / IIR)

Gestures (circle, square, triangle, stroke, idle) drawn by moving the board are captured by an IMU
(LSM6DSO32, SPI, 104 Hz) in the PL, optionally filtered in the PL (FIR Compiler or HLS IIR), stored in BRAM,
then classified by a 1D CNN and a spiking neural network, both as HLS accelerators in the PL.
Results go out over UART. **All results: [`results/RESULTS.md`](results/RESULTS.md).**

## Layout
| Folder | Content |
|---|---|
| `py_code/` | data pipeline (`gesture_data.py`), training (`train_cnn1d.py`, `train_snn.py`), bit-exact export to HLS (`export_cnn_hls.py`, `export_snn_hls.py`), evaluation (`eval_all.py`), filter figures (`filter_figs.py`), board client (`gesture_client.py`), recordings (`recordings/`), trained models (`runs/`) and board logs (`runs/board/`) |
| `py_code/filters/` | bit-exact FIR / IIR models and FIR testbench check |
| `hls/cnn1d`, `hls/snn1d` | HLS accelerators + C testbench (`tb_data/` from the export scripts) |
| `vivado_part/` | Vivado project (capture design by the group), `scripts/build_gesture.tcl` (adds CNN + SNN, builds `gesture_<filter>.xsa`), reports |
| `vitis_part/gesture_app/` | bare-metal app (`main.c`), build script, `run_board.tcl` (program the board), `probe.tcl` (debug) |
| `vitis_part/iir_filter/` | HLS IIR filter |
| `docs/` | recording protocol, testing procedure |
| `results/` | all numbers, figures and reports used in the report |

## Quick start (Linux, Vivado/Vitis 2026.1)
```sh
export PATH=/tools/2026.1/Vitis/bin:/tools/2026.1/Vivado/bin:$PATH
pip install numpy torch matplotlib pyserial

# train: 4 LOUO folds + the deployment model ("all") for the 3 filters
cd py_code && python3 train_cnn1d.py --final --aug-rot 30 --tag rot && python3 train_snn.py --final --aug-rot 30 --tag rot
# held-out results for the 6 configurations
python3 eval_all.py --tag rot

# export -> HLS -> Vivado -> Vitis for each filter (bitstream contains both accelerators)
cd .. && zsh build_all.sh rot iir fir raw

# program the board and run
cd vitis_part && xsdb gesture_app/run_board.tcl iir
cd ../py_code && python3 gesture_client.py live --port /dev/ttyUSB1 --filter iir --tag rot --dump --guided 10
```
Board buttons: BTN2 = capture, BTN0 = reset; LED LD2 = capturing.
