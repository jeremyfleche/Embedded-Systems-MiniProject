// ============================================================================
// snn1d.cpp - Vitis HLS accelerator of the gesture SNN (MiniProject)
//
// For every time step t (one IMU frame):
//   1) delta encoding: 6 normalised channels -> up to 12 input spikes
//   2) hidden layer 1 (64 LIF), 3) hidden layer 2 (64 LIF), 4) 5 leaky read-out neurons
//   LIF: v = beta*v + I; spike if v >= 1; v -= 1 (reset by subtraction)
//
// Event-driven synapses: a layer's input current starts at the bias and, for
// every neuron that spiked in the layer below, one weight row (all 64 targets
// in parallel) is added. No multiplications in the synapses; the work per step
// grows with the number of spikes. The neuron updates are pipelined (II=1, one
// decay multiplier per layer). Neuron state lives in registers/LUTRAM.
// Bit-exact reference: py_code/export_snn_hls.py (FixedSNN).
// ============================================================================
#include "snn1d.h"
#include "snn1d_weights.h"

// one LIF layer step: current from the spike list of the layer below, then update.
// Writes the indices of the neurons that spiked into out_list, returns their number.
template <int NPRE, int NPOST>
static int lif_step(const ap_uint<7> in_list[], int n_in,
                    const wgt_t W[NPRE][NPOST], const wgt_t B[NPOST],
                    v_t v[NPOST], ap_uint<7> out_list[NPOST]) {
#pragma HLS INLINE
    cur_t cur[NPOST];
#pragma HLS ARRAY_PARTITION variable=cur complete
    for (int n = 0; n < NPOST; n++) {
#pragma HLS UNROLL
        cur[n] = B[n];
    }
EVENTS:
    for (int e = 0; e < n_in; e++) {             // one cycle per input spike
#pragma HLS LOOP_TRIPCOUNT min=0 max=NPRE avg=8
#pragma HLS PIPELINE II=1
        int j = in_list[e];
        for (int n = 0; n < NPOST; n++) {
#pragma HLS UNROLL
            cur[n] += W[j][n];
        }
    }
    int n_out = 0;
UPDATE:
    for (int n = 0; n < NPOST; n++) {
#pragma HLS PIPELINE II=1
        v_t nv = BETA * v[n] + cur[n];           // one rounding + saturation
        if (nv >= 1) {
            nv -= 1;
            out_list[n_out++] = n;
        }
        v[n] = nv;
    }
    return n_out;
}

void snn1d(const raw_t *window, int *pred_out, feat_t logits_out[N_CLASSES], int spikes_out[3]) {
#pragma HLS INTERFACE m_axi     port=window offset=slave bundle=gmem depth=1872 max_read_burst_length=256
#pragma HLS INTERFACE s_axilite port=window     bundle=control
#pragma HLS INTERFACE s_axilite port=pred_out   bundle=control
#pragma HLS INTERFACE s_axilite port=logits_out bundle=control
#pragma HLS INTERFACE s_axilite port=spikes_out bundle=control
#pragma HLS INTERFACE s_axilite port=return     bundle=control

    static in_t x[T0][N_CH];
#pragma HLS ARRAY_PARTITION variable=x complete dim=2
#pragma HLS ARRAY_PARTITION variable=W1 complete dim=2
#pragma HLS ARRAY_PARTITION variable=W2 complete dim=2
#pragma HLS ARRAY_PARTITION variable=WO complete dim=2
#pragma HLS ARRAY_PARTITION variable=B1 complete
#pragma HLS ARRAY_PARTITION variable=B2 complete
#pragma HLS ARRAY_PARTITION variable=BO complete

    // 1) read + normalise (same as the CNN)
READ:
    for (int i = 0; i < T0 * N_CH; i++) {
#pragma HLS PIPELINE II=1
        ap_int<17> d = (ap_int<17>)window[i] - NORM_MEAN[i % N_CH];
        x[i / N_CH][i % N_CH] = (in_t)(d * NORM_INV[i % N_CH]);
    }

    // 2) state, reset at the start of every window
    v_t v1[H], v2[H], vo[N_CLASSES];
    acc_t acc[N_CLASSES];
    ref_t ref[N_CH];
#pragma HLS ARRAY_PARTITION variable=vo complete
#pragma HLS ARRAY_PARTITION variable=acc complete
#pragma HLS ARRAY_PARTITION variable=ref complete
    for (int n = 0; n < H; n++) { v1[n] = 0; v2[n] = 0; }
    for (int o = 0; o < N_CLASSES; o++) { vo[o] = 0; acc[o] = 0; }
    for (int c = 0; c < N_CH; c++) {
#pragma HLS UNROLL
        ref[c] = x[0][c];
    }
    int cnt0 = 0, cnt1 = 0, cnt2 = 0;

    ap_uint<7> l0[N_IN], l1[H], l2[H];
STEP:
    for (int t = 0; t < T0; t++) {
        // delta encoding (no spikes at t = 0: the reference starts at x[0])
        int n0 = 0;
        for (int c = 0; c < N_CH; c++) {
            ap_fixed<20, 10> d = x[t][c] - ref[c];
            if (t > 0 && d >= THETA)       { ref[c] += THETA; l0[n0++] = c; }
            else if (t > 0 && d <= -THETA) { ref[c] -= THETA; l0[n0++] = N_CH + c; }
        }
        int n1 = lif_step<N_IN, H>(l0, n0, W1, B1, v1, l1);
        int n2 = lif_step<H, H>(l1, n1, W2, B2, v2, l2);

        // read-out: leaky integrators (no spikes), accumulated over time
        cur_t co[N_CLASSES];
#pragma HLS ARRAY_PARTITION variable=co complete
        for (int o = 0; o < N_CLASSES; o++) {
#pragma HLS UNROLL
            co[o] = BO[o];
        }
    OUT_EVENTS:
        for (int e = 0; e < n2; e++) {
#pragma HLS LOOP_TRIPCOUNT min=0 max=64 avg=8
#pragma HLS PIPELINE II=1
            int j = l2[e];
            for (int o = 0; o < N_CLASSES; o++) {
#pragma HLS UNROLL
                co[o] += WO[j][o];
            }
        }
        for (int o = 0; o < N_CLASSES; o++) {
#pragma HLS PIPELINE II=1
            vo[o] = BETA_OUT * vo[o] + co[o];
            acc[o] += vo[o];
        }
        cnt0 += n0; cnt1 += n1; cnt2 += n2;
    }

    // 3) class = largest time-averaged read-out (first maximum wins)
    int best = 0;
    for (int o = 0; o < N_CLASSES; o++) {
        logits_out[o] = (feat_t)(acc[o] * INV_T);
        if (o == 0 || acc[o] > acc[best]) best = o;
    }
    *pred_out = best;
    spikes_out[0] = cnt0; spikes_out[1] = cnt1; spikes_out[2] = cnt2;
}
