# Progress Report — IMU-Based Shape Recognition on the PYNQ-Z2

**Date:** 15 November 2026
**Platform:** PYNQ-Z2 (Xilinx Zynq-7020), LSM6DSO32 6-axis IMU (SPI, PMOD JB)
**Tools:** Vivado / Vitis 2026.1, Python 3 (NumPy, Matplotlib, pySerial)

---

## 1. Introduction

The goal of the project is a system that recognises shapes drawn in the air with an inertial measurement unit (IMU). The IMU is read by custom logic in the programmable logic (PL) of the Zynq device. The measurements are then filtered by a FIR filter, designed in MATLAB Filter Designer and implemented with the Vivado FIR Compiler IP, and classified by a neural network implemented as HLS logic in the PL.

This report documents the work done on 15 November 2026: building the data acquisition chain, developing visualisation and recording tools, finding and fixing several hardware and configuration faults, and preparing the data path for the filter and the neural network.

---

## 2. System Overview

### 2.1 Initial architecture

At the start of the day, the data path was as follows:

```
IMU ──SPI──► CTRL ──► Addr_ctrl / Addr_Counter ──► BRAM_IMU_controler ──► AXI BRAM ──► ARM (helloworld.c) ──► UART ──► PC
```

| Module | Function |
|---|---|
| `CTRL.vhd` | SPI master FSM. Configures the IMU, then reads one register per transaction. |
| `Addr_ctrl.vhd` | ROM containing the IMU register addresses to be read. |
| `Addr_Counter.vhd` | Selects the next ROM entry after each byte. |
| `BRAM_IMU_controler.vhd` | Combines low and high bytes into 16-bit words and writes them to BRAM. |
| `helloworld.c` | Reads the six BRAM words and sends them to the PC over UART. |

### 2.2 IMU configuration

| Register | Value | Meaning |
|---|---|---|
| `CTRL1_XL` (0x10) | 0x40 | Accelerometer: ODR 104 Hz, ±4 g, 0.122 mg/LSB |
| `CTRL2_G` (0x11) | 0x40 | Gyroscope: ODR 104 Hz, ±250 dps, 8.75 mdps/LSB |

---

## 3. Work Performed

### 3.1 Embedded application (`helloworld.c`)

| Change | Reason |
|---|---|
| Sampling loop changed from `usleep(100 ms)` (≈10 Hz) to a fixed-rate 100 Hz schedule based on `XTime_GetTime()` | 10 Hz is too coarse for gestures; scheduling against absolute time prevents drift |
| `usleep(1)` added before the first `XTime_GetTime()` call | In the `xiltimer` library the Cortex-A9 global timer is only started by the first `sleep()`/`usleep()` call; without it the timer read stays at zero |
| `(s16)` cast on BRAM values | BRAM words hold 16-bit two's-complement data in the lower half, so without the cast negative values print as large positive numbers |
| Sample counter added to each line | Lets the PC detect dropped or duplicated samples |

Output format: `n Gx Gy Gz Ax Ay Az\r\n` at 100 Hz over 115200-baud UART.

### 3.2 PC software (`py_code/`)

| Tool | Description |
|---|---|
| `capture_data.py` | Line-based serial reader (the previous version read fixed-length chunks and cleared the input buffer on every read, which split lines and discarded data). Records labelled gestures to `dataset/<label>/<label>_NNN.csv`, including a 1 s still period before each gesture. Provides keyboard control (start/stop, label selection, delete last take) and dropped-sample detection. |
| `plot_imu.py` | Live rolling plot and offline viewer. Gyroscope and accelerometer are shown in separate panels because they have different units. |
| `plot_imu_3d.py` | 3D orientation viewer. Orientation is estimated with a Mahony complementary filter (gyroscope integration with gravity-based tilt correction). The tip of a virtual pointer fixed to the board traces the drawn shape. It shows heading and tilt (no gimbal lock), measured sample rate, and a configurable IMU-to-board axis mapping (default `y,x,-z`, with mirror-image mappings rejected). |

Absolute 3D position was deliberately not computed. It requires integrating accelerometer data twice, so the error grows with t² and becomes unusable within about 0.5 s. Orientation needs only one integration of the gyroscope and stays accurate for the length of a gesture.

---

## 4. Faults Identified and Resolved

### 4.1 Gyroscope sensitivity and output rate incorrect

**Symptom.** In the 3D view, rotations appeared much smaller than the actual movement.

**Analysis.** Three test recordings (90° about each axis) were analysed:

| Recording | Tilt from accelerometer | Gyroscope-integrated angle (8.75 mdps/LSB) |
|---|---|---|
| pitch | 79° | 4.6° |
| roll | 102° | 5.7° |

Fitting the gyroscope scale to the accelerometer-derived tilt gave a best fit of **140 mdps/LSB = 16 × 8.75 mdps/LSB**. The recordings also showed that the gyroscope value changed only every 8th sample (≈12.5 Hz), while the accelerometer changed every sample, and that a still gyroscope output only two distinct values (expected noise is several LSB).

**Root cause.** In `CTRL.vhd`, chip select (CS) was not raised between the two configuration writes. The IMU treated them as a single multi-byte write with address auto-increment:

| Intended | Actually written |
|---|---|
| 0x10 ← 0x40 | 0x10 ← 0x40 |
| 0x11 ← 0x40 | 0x11 ← **0x11** (ODR 12.5 Hz; bit 0 set, matching the ±4000 dps behaviour of related devices) |
| — | 0x12 ← 0x40 |

**Fix.** CS is driven high at the end of each configuration frame (states `s_conf_3` and `s_conf_6`). In the same revision, default output assignments were added (removing inferred latches), `conf_flag` was moved into the clocked process, and the IMU is configured once after each reset.

### 4.2 BRAM port B clock domain mismatch

`BRAM_IMU_controler` was clocked by the divided clock, while BRAM port B (`clkb`) was clocked directly by the 125 MHz system clock. Port B signals could therefore be sampled while changing. **Fix:** `clkb` was connected to `clk_divider/clk_div`.

### 4.3 Build errors

| Error | Cause | Fix |
|---|---|---|
| `[Common 17-180] Spawn failed` | Vivado session unable to start run processes | Restarting Vivado |
| `[Synth 8-428] missing elements in aggregate` (`Addr_ctrl.vhd`) | ROM declared with 16 entries but only 13 values listed | Unused entries filled |
| `[Synth 8-3493] no matching formal port 'sout'` | Hand-written `design_3_wrapper.vhd` still declared the removed debug UART output | `sout` removed from the wrapper; XDC constraint commented out |

---

## 5. Sampling-Rate Analysis and Data-Path Redesign

### 5.1 Problem

`CTRL` reads the IMU in a free-running loop. Each byte takes 28 cycles of the divided clock (125 MHz / 68 ≈ 1.84 MHz), so one frame of 12 bytes takes 336 cycles:

f_frame = 1.84 MHz / 336 ≈ 5.5 kHz

The IMU produces new data at only 104 Hz, so every sample was read about 53 times. A filter or neural network fed from this stream would see a sample rate of about 5.5 kHz made of repeated values. A low-pass FIR (5 Hz pass band, 15 Hz stop band, 50 dB) designed for that rate would need about 1,600 taps per channel.

The `data_ready` signal of `CTRL` indicates the completion of a single SPI byte transfer, not the availability of new IMU data, so it cannot be used to remove the duplicates.

### 5.2 Alternatives considered

| Alternative | Assessment |
|---|---|
| Remove the clock divider | Not possible: `CTRL` derives SCLK from its clock, giving a 125 MHz SPI clock (the device maximum is 10 MHz) |
| IMU INT1 data-ready pin | Not possible on the available hardware |
| Read STATUS_REG and data in every frame, discard frames without new data | Rejected: reading the data registers clears the data-ready flags, so an update occurring during a frame would be lost (≈2 % of samples) |
| **Wait at STATUS_REG, then read data once** | **Selected**, requires no change to the `CTRL` read logic |

### 5.3 Implemented solution

```
IMU ──SPI──► CTRL ──► IMU_new_data_gate ──► IMU_LH_combine ──► BRAM_IMU_controler ──► BRAM
                           ▲        │
            Addr_Counter ◄─┘ (plus_count)
```

- `Addr_ctrl`: STATUS_REG (0x1E) is placed at ROM address 0, followed by the 12 output registers (0x22–0x2D).
- `Addr_Counter`: frame length increased to 13 bytes (`MAX_ADDR = 12`); its enable is now driven by the gate.
- `IMU_new_data_gate` (new): at address 0 the counter advances only when the status byte reports new gyroscope **and** accelerometer data (bits 1:0 = "11"); otherwise STATUS_REG is read again. Data bytes are forwarded; the status byte is not.
- `IMU_LH_combine` (new): combines low and high bytes into 16-bit samples, separated from the BRAM writer to allow a filter to be inserted between them.

Expected result: every IMU sample is read exactly once, within about 0.2 ms of its availability, giving a uniform 104 Hz stream. A frame-consistency mechanism (sequence lock) was also implemented, then removed at the project owner's request.

---

## 6. Planned Signal Processing and Classification

### 6.1 FIR filter

- **Design:** MATLAB Filter Designer, equiripple low-pass FIR, 16-bit fixed-point coefficients, exported as a `.coe` file.
- **Option A:** Fs = 104 Hz, Fpass ≈ 6–10 Hz, Fstop ≈ 15 Hz, Astop = 50 dB, about 30–35 taps.
- **Option B:** IMU ODR 416 Hz, FIR as a decimate-by-4 anti-aliasing filter (Fpass 10 Hz, Fstop 52 Hz), about 30 taps. This also suppresses aliasing from vibration above 52 Hz.
- **FIR Compiler:** 6 interleaved channels (one per axis) sharing one datapath, TLAST at the end of each 6-axis frame (alignment check), TUSER carrying the channel ID (used as the BRAM address).

### 6.2 Neural network (HLS)

- **Input:** the FIR output stream, with a push-button marking the start and end of a gesture.
- **Pre-processing in HLS:** buffering, resampling to a fixed length (e.g. 64 × 6 values) and normalisation.
- **Model:** small quantised 1D-CNN (two Conv1D layers and one dense layer), estimated at 10–20k MAC operations per gesture.
- **Consistency:** training data must be recorded through the same FIR path, using the same segmentation and resampling as the hardware.

---

## 7. Status and Open Items

| Item | Status |
|---|---|
| UART streaming at 100 Hz with sample counter | Completed |
| PC recording and visualisation tools | Completed |
| Gyroscope configuration fault (CS) | Fixed; to be verified on the current build |
| BRAM port B clock domain | Fixed |
| STATUS_REG-gated data path | Implemented; the last build returned all-zero data, so this must be investigated |
| FIR filter (MATLAB + FIR Compiler) | Planned; choice of Option A or B pending |
| HLS neural network | Planned |

**Next steps**
1. Rebuild with the restored `CTRL.vhd` and confirm non-zero data and correct gyroscope scaling. If the output stays zero, temporarily bypass the status check to separate an IMU fault from a gate fault.
2. Repeat the 90° rotation tests. Recordings made before the CS fix are invalid and must be discarded.
3. Choose the sampling option, design the FIR in MATLAB and integrate the FIR Compiler IP.
4. Record the gesture dataset through the filtered path and train the network.

**Process notes.** `CTRL.vhd` was overwritten twice by an older version, most likely from an open editor buffer in Vivado. Introducing version control (git, excluding generated Vivado directories) and letting Vivado manage the HDL wrapper are recommended.
