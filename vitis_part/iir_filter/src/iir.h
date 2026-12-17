// IIR low-pass for the 6 IMU channels (gx gy gz ax ay az), HLS.
//
// Filter : MATLAB elliptic low-pass, fs 104 Hz, pass 10 Hz, stop 20 Hz,
//          order 4 = 2 biquads, Direct-Form I, MATLAB section order
//          (py_code/final_project_iir.txt).
// Model  : py_code/filters/iir_model.py is the bit-exact reference.
#pragma once

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_stream.h>

constexpr int N_CH  = 6;   // TDM channels, in this order: gx gy gz ax ay az
constexpr int N_SEC = 2;   // biquad sections

// ---------------------------------------------------------------- types
// raw IMU sample in / filtered sample out
typedef ap_int<16> sample_t;

// coefficients: Q2.16 -> 18 bit, range [-2, 2)  (a1 is about -1.55)
typedef ap_fixed<18, 2> coef_t;

// internal signal: 18 integer bits (16 + 2 headroom) + 8 guard fraction bits.
// The first section shrinks the signal ~12x; the guard bits keep the detail
// (8 guard bits -> < 1 LSB error vs. floating point).
// AP_RND = round half up, AP_SAT = saturate instead of wrapping.
typedef ap_fixed<26, 18, AP_RND, AP_SAT> data_t;

// output: back to 16-bit integer, rounded and saturated
typedef ap_fixed<16, 16, AP_RND, AP_SAT> out_t;

// ---------------------------------------------------------------- top
void iir_filter(hls::stream<sample_t> &in, hls::stream<sample_t> &out);
