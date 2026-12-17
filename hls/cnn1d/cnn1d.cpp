// ============================================================================
// cnn1d.cpp - Vitis HLS accelerator of the 1D gesture CNN (MiniProject)
//
//   raw int16 window (312 x 6) --normalise--> conv1 6->8  k5 + ReLU + maxpool4  (78)
//                                         --> conv2 8->16 k5 + ReLU + maxpool4  (19)
//                                         --> conv3 16->32 k5 + ReLU + global average
//                                         --> dense 32->5 -> logits, argmax
//
// Same structure as the assignment 2 accelerator (ds_cnn): window read from DDR
// through m_axi, all feature maps on chip, control and results over AXI-Lite.
// Every convolution output is computed with the K=5 taps in parallel (5 MACs per
// cycle, one input channel per cycle); ReLU and max pooling are fused into the
// write-back. Bit-exact reference: py_code/export_cnn_hls.py (FixedCNN).
// ============================================================================
#include "cnn1d.h"
#include "cnn1d_weights.h"

static inline feat_t relu(acc_t a) {
#pragma HLS INLINE
    return (a > 0) ? (feat_t)a : (feat_t)0;
}

// conv (same padding) + ReLU + maxpool P (P = 1: no pooling). in[C][T], out[O][T/P]
template <typename IN_T, int C, int T, int O, int P>
static void conv_relu_pool(const IN_T in[C][T], feat_t out[O][T / P],
                           const wgt_t W[O][C][K], const wgt_t B[O]) {
#pragma HLS INLINE off
CV_T:
    for (int t = 0; t < (T / P) * P; t++) {          // positions dropped by the pool are skipped
    CV_O:
        for (int o = 0; o < O; o++) {
            acc_t acc = B[o];
        CV_C:
            for (int c = 0; c < C; c++) {
#pragma HLS PIPELINE II=1
                acc_t s = 0;
                for (int k = 0; k < K; k++) {        // 5 taps in parallel
                    int ti = t + k - K / 2;
                    IN_T x = (ti >= 0 && ti < T) ? in[c][(ti >= 0 && ti < T) ? ti : 0] : (IN_T)0;
                    s += x * W[o][c][k];
                }
                acc += s;
            }
            feat_t v = relu(acc);
            if (t % P == 0 || v > out[o][t / P]) out[o][t / P] = v;
        }
    }
}

void cnn1d(const raw_t *window, int *pred_out, feat_t logits_out[N_CLASSES]) {
#pragma HLS INTERFACE m_axi     port=window offset=slave bundle=gmem depth=1872 max_read_burst_length=256
#pragma HLS INTERFACE s_axilite port=window     bundle=control
#pragma HLS INTERFACE s_axilite port=pred_out   bundle=control
#pragma HLS INTERFACE s_axilite port=logits_out bundle=control
#pragma HLS INTERFACE s_axilite port=return     bundle=control

    static in_t   x[N_CH][T0];
    static feat_t f1[C1][T1];
    static feat_t f2[C2][T2];
    static feat_t f3[C3][T2];
    // the 5 taps read in the same cycle are 5 consecutive time steps -> cyclic banks
#pragma HLS ARRAY_PARTITION variable=x  type=cyclic factor=5 dim=2
#pragma HLS ARRAY_PARTITION variable=f1 type=cyclic factor=5 dim=2
#pragma HLS ARRAY_PARTITION variable=f2 type=cyclic factor=5 dim=2
#pragma HLS ARRAY_PARTITION variable=C1_W complete dim=3
#pragma HLS ARRAY_PARTITION variable=C2_W complete dim=3
#pragma HLS ARRAY_PARTITION variable=C3_W complete dim=3

    // 1) read the window and normalise: x = (raw - mean) / std
READ:
    for (int i = 0; i < T0 * N_CH; i++) {
#pragma HLS PIPELINE II=1
        int t = i / N_CH, c = i % N_CH;
        ap_int<17> d = (ap_int<17>)window[i] - NORM_MEAN[c];
        x[c][t] = (in_t)(d * NORM_INV[c]);           // exact product, then round + saturate
    }

    // 2) features
    conv_relu_pool<in_t,   N_CH, T0, C1, 4>(x,  f1, C1_W, C1_B);
    conv_relu_pool<feat_t, C1,   T1, C2, 4>(f1, f2, C2_W, C2_B);
    conv_relu_pool<feat_t, C2,   T2, C3, 1>(f2, f3, C3_W, C3_B);

    // 3) global average + dense + argmax
    feat_t gap[C3];
GAP:
    for (int o = 0; o < C3; o++) {
        sum_t s = 0;
        for (int t = 0; t < T2; t++) {
#pragma HLS PIPELINE II=1
            s += f3[o][t];
        }
        gap[o] = (feat_t)(s * GAP_K);
    }
    int best = 0;
    acc_t best_v = 0;
FC:
    for (int o = 0; o < N_CLASSES; o++) {
        acc_t acc = FC_B[o];
        for (int i = 0; i < C3; i++) {
#pragma HLS PIPELINE II=1
            acc += gap[i] * FC_W[o][i];
        }
        logits_out[o] = (feat_t)acc;
        if (o == 0 || acc > best_v) {                // first maximum wins (numpy argmax)
            best_v = acc;
            best = o;
        }
    }
    *pred_out = best;
}
