#include "iir.h"

// Q2.16 coefficients = round(MATLAB value * 65536), from iir_model.py.
// Written as integer / 65536 so they are exactly representable.
// Per section: b0 b1 b2   and   a1 a2   (a0 = 1)
static const coef_t B[N_SEC][3] = {
    {  2304 / 65536.0, -2756 / 65536.0,  2304 / 65536.0 },
    { 39360 / 65536.0,  7376 / 65536.0, 39360 / 65536.0 },
};
static const coef_t A[N_SEC][2] = {
    { -101811 / 65536.0, 58138 / 65536.0 },
    { -100199 / 65536.0, 41959 / 65536.0 },
};

// One call = one sample of one channel. The samples arrive as
// gx gy gz ax ay az gx gy ... so a counter tells which channel it is,
// and every channel keeps its own filter memory.
void iir_filter(hls::stream<sample_t> &in, hls::stream<sample_t> &out) {
#pragma HLS INTERFACE mode=axis port=in
#pragma HLS INTERFACE mode=axis port=out
#pragma HLS INTERFACE mode=ap_ctrl_none port=return   // free-running, no start signal

    // filter memory per channel and section (DF-I: past inputs and outputs)
    static data_t x1[N_CH][N_SEC], x2[N_CH][N_SEC];
    static data_t y1[N_CH][N_SEC], y2[N_CH][N_SEC];
    // 6 x 2 x 4 small values -> registers (not BRAM), so the reset can clear them
#pragma HLS ARRAY_PARTITION variable=x1 type=complete dim=0
#pragma HLS ARRAY_PARTITION variable=x2 type=complete dim=0
#pragma HLS ARRAY_PARTITION variable=y1 type=complete dim=0
#pragma HLS ARRAY_PARTITION variable=y2 type=complete dim=0
    static ap_uint<3> ch = 0;               // which channel comes next
#pragma HLS RESET variable=ch              // reset -> next sample is gx again
#pragma HLS RESET variable=x1
#pragma HLS RESET variable=x2
#pragma HLS RESET variable=y1
#pragma HLS RESET variable=y2

    sample_t s = in.read();
    data_t v = s;                           // integer -> internal format (exact)

    for (int k = 0; k < N_SEC; k++) {
        // full-precision multiply-accumulate (no rounding inside the sum)
        ap_fixed<48, 24> acc = B[k][0] * v
                             + B[k][1] * x1[ch][k]
                             + B[k][2] * x2[ch][k]
                             - A[k][0] * y1[ch][k]
                             - A[k][1] * y2[ch][k];
        data_t y = acc;                     // round half up + saturate (data_t)

        // shift the memory
        x2[ch][k] = x1[ch][k];
        x1[ch][k] = v;
        y2[ch][k] = y1[ch][k];
        y1[ch][k] = y;

        v = y;                              // output of this section -> next
    }

    out_t o = v;                            // round + saturate to 16 bit
    out.write(sample_t(o));

    ch = (ch == N_CH - 1) ? ap_uint<3>(0) : ap_uint<3>(ch + 1);
}
