# gesture_app: capture → CNN + SNN (PL) → UART

Bare-metal app for the `gesture_<filter>` block design (`vivado_part/scripts/build_gesture.tcl`).
After every press of the capture button it copies frames 104..415 (3 s) of the BRAM to DDR,
runs the CNN then the SNN accelerator on the same window and prints one line per model:

```
P seq=3 src=live filter=IIR model=CNN pred=1 name=square t_ms=81234 lat_us=1017 copy_us=95 logits=...
P seq=3 src=live filter=IIR model=SNN pred=1 name=square t_ms=81234 lat_us=702 copy_us=95 logits=... spikes=685,2111,3163
```
`logits` are the raw `feat_t` values (value × 256). Commands from the PC: `p` ping, `d` dump of the
whole 416-frame window on/off, `r` + 312×6 int16 LE = replay of a recorded window.
`py_code/gesture_client.py` does all of this for you.

## Build (zsh)
```zsh
export PATH=/tools/2026.1/Vitis/bin:/tools/2026.1/Vivado/bin:$PATH
cd ~/sdu/Embedded_Systems/MiniProject/vitis_part
vitis -s gesture_app/build_app.py iir          # needs vivado_part/gesture_iir.xsa
```
It creates the workspace `vitis_part/gesture_ws` (your existing components are not touched).

Without the script (GUI): new platform component from `vivado_part/gesture_iir.xsa`
(standalone, ps7_cortexa9_0), build; new empty application on it, add `main.c`, build.
The filter name printed is then "IIR" (edit `FILTER_NAME` at the top of main.c for FIR/raw).

## Run
1. Board in JTAG mode, USB connected, powered.
2. `vitis -w gesture_ws` → select `gesture_iir_app` → **Run** (programs the bitstream and starts the app).
3. On the PC: `cd ../py_code && python3 gesture_client.py live --port /dev/ttyUSB1`
   (close any other serial terminal first; the port is often `/dev/ttyUSB1`, check with `ls /dev/ttyUSB*`).

If the build stops at `#error CNN base address not found`, search `CNN1D` in the platform's
`xparameters.h` and set `CNN_BASE` (same for `SNN1D`).
