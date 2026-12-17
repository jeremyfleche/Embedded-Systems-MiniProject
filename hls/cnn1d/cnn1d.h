// ============================================================================
// cnn1d.h - configuration and fixed-point types of the 1D gesture CNN (MiniProject)
// Network = py_code/train_cnn1d.py (CNN1D), weights from py_code/export_cnn_hls.py
// ============================================================================
#ifndef CNN1D_H
#define CNN1D_H

#include "ap_fixed.h"
#include "ap_int.h"

// ---------------- sizes (must match train_cnn1d.py / gesture_data.py)
static const int T0 = 312;         // input frames (3 s at 104 Hz, after the 1 s lead-in)
static const int N_CH = 6;         // gx gy gz ax ay az
static const int K = 5;            // kernel size, same padding (2 on each side)
static const int C1 = 8, T1 = 78;  // conv1 + ReLU + maxpool4
static const int C2 = 16, T2 = 19; // conv2 + ReLU + maxpool4 (78/4 -> 19, floor)
static const int C3 = 32;          // conv3 + ReLU + global average over T2
static const int N_CLASSES = 5;    // circle square triangle stroke idle

// ---------------- fixed-point types (see export_cnn_hls.py)
typedef ap_int<16>                         raw_t;   // filtered IMU sample, as in the BRAM
typedef ap_int<16>                         mean_t;  // per-channel mean (train set)
typedef ap_ufixed<18, -6>                  inv_t;   // per-channel 1/std
typedef ap_fixed<16, 6, AP_RND, AP_SAT>    in_t;    // normalised input
typedef ap_fixed<16, 8, AP_RND, AP_SAT>    feat_t;  // feature maps, logits
typedef ap_fixed<18, 6, AP_RND, AP_SAT>    wgt_t;   // weights / biases (18 bit = DSP48 input)
typedef ap_ufixed<18, 0>                   gapk_t;  // 1/T2 for the global average
typedef ap_fixed<48, 20>                   acc_t;   // MAC accumulator: exact, 28 fraction bits
typedef ap_fixed<24, 14>                   sum_t;   // global-average sum (19 x < 128)

// ---------------- top level
// window    : T0 x N_CH raw int16 samples in DDR, frame-major (gx gy gz ax ay az, gx ...)
// pred_out  : predicted class            (AXI-Lite)
// logits_out: 5 class scores, feat_t     (AXI-Lite)
void cnn1d(const raw_t *window, int *pred_out, feat_t logits_out[N_CLASSES]);

#endif
