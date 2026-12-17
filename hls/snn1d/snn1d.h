// ============================================================================
// snn1d.h - configuration and fixed-point types of the gesture SNN (MiniProject)
// Network = py_code/train_snn.py (SNN), weights from py_code/export_snn_hls.py
// ============================================================================
#ifndef SNN1D_H
#define SNN1D_H

#include "ap_fixed.h"
#include "ap_int.h"

static const int T0 = 312;          // time steps = input frames (3 s at 104 Hz)
static const int N_CH = 6;          // gx gy gz ax ay az
static const int N_IN = 2 * N_CH;   // delta encoding: '+' and '-' line per channel
static const int H = 64;            // neurons per hidden LIF layer
static const int N_CLASSES = 5;

typedef ap_int<16>                         raw_t;   // filtered IMU sample
typedef ap_int<16>                         mean_t;
typedef ap_ufixed<18, -6>                  inv_t;   // 1/std
typedef ap_fixed<16, 6, AP_RND, AP_SAT>    in_t;    // normalised input, threshold
typedef ap_fixed<18, 8>                    ref_t;   // delta-encoder reference level
typedef ap_fixed<18, 6, AP_RND, AP_SAT>    wgt_t;   // weights / biases
typedef ap_fixed<28, 14>                   cur_t;   // synaptic current: exact sum of weights
typedef ap_fixed<24, 8, AP_RND, AP_SAT>    v_t;     // membrane potential
typedef ap_ufixed<18, 0>                   beta_t;  // membrane decay
typedef ap_fixed<48, 24>                   acc_t;   // read-out accumulator over time
typedef ap_fixed<16, 8, AP_RND, AP_SAT>    feat_t;  // logits (value * 256)

// window      : T0 x N_CH raw int16 frames in DDR (frame-major), m_axi
// pred_out    : predicted class
// logits_out  : time-averaged read-out membranes
// spikes_out  : spike counts of the window [input, hidden1, hidden2] (activity metric)
void snn1d(const raw_t *window, int *pred_out, feat_t logits_out[N_CLASSES], int spikes_out[3]);

#endif
