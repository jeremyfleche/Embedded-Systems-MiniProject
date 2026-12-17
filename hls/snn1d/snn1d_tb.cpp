// ============================================================================
// snn1d_tb.cpp - C simulation / co-simulation testbench of snn1d
//
// tb_data/ (written by py_code/export_snn_hls.py):
//   inputs_i16.bin        N x 312 x 6 raw filtered frames (exactly what the ARM sends)
//   labels_i32.bin        N true labels
//   expected_i32.bin      N x 5 logits of the bit-exact Python model (feat_t, value*256)
//   expected_spk_i32.bin  N x 3 spike counts of the bit-exact model
//   float_logits_f32.bin  N x 5 logits of the float PyTorch model
// Checks: (a) bit-exact logits + spike counts vs the Python fixed-point model -> must be 100 %
//         (b) prediction agreement with the float model         -> quantisation effect
//         (c) accuracy vs the true labels
// Returns 0 (PASS) only if every logit is bit-exact.
// ============================================================================
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
#include "snn1d.h"

template <typename T>
static bool read_bin(const std::string &p, std::vector<T> &v) {
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    v.resize(n / sizeof(T));
    size_t got = fread(v.data(), sizeof(T), v.size(), f);
    fclose(f);
    return got == v.size();
}

static std::string find_dir(int argc, char **argv) {
    std::vector<std::string> c;
    if (argc > 1) c.push_back(std::string(argv[1]) + "/");
    std::string up;
    for (int i = 0; i < 8; i++, up += "../") c.push_back(up + "tb_data/");
    for (auto &d : c) {
        FILE *f = fopen((d + "inputs_i16.bin").c_str(), "rb");
        if (f) { fclose(f); return d; }
    }
    return "";
}

int main(int argc, char **argv) {
    std::string dir = find_dir(argc, argv);
    std::vector<int16_t> in;
    std::vector<int32_t> lab, exp, spk;
    std::vector<float> flog;
    if (dir.empty() || !read_bin(dir + "inputs_i16.bin", in) || !read_bin(dir + "labels_i32.bin", lab) ||
        !read_bin(dir + "expected_i32.bin", exp) || !read_bin(dir + "expected_spk_i32.bin", spk) || !read_bin(dir + "float_logits_f32.bin", flog)) {
        printf("ERROR: tb_data not found / unreadable\n");
        return 2;
    }
    const int n = (int)lab.size(), FR = T0 * N_CH;
    if ((int)in.size() != n * FR || (int)exp.size() != n * N_CLASSES) {
        printf("ERROR: inconsistent tb_data sizes\n");
        return 2;
    }
    int exact = 0, agree = 0, correct = 0, worst = 0;
    long tot_spk[3] = {0, 0, 0};
    std::vector<raw_t> win(FR);
    for (int s = 0; s < n; s++) {
        for (int i = 0; i < FR; i++) win[i] = in[s * FR + i];
        int pred;
        feat_t lg[N_CLASSES];
        int sc[3];
        snn1d(win.data(), &pred, lg, sc);
        bool ok = true;
        for (int k = 0; k < 3; k++) {
            if (sc[k] != spk[s * 3 + k]) ok = false;
            tot_spk[k] += sc[k];
        }
        int fbest = 0;
        for (int o = 0; o < N_CLASSES; o++) {
            ap_int<16> bits = lg[o].range(15, 0);          // raw two's-complement value*256
            int raw = bits.to_int();
            int e = exp[s * N_CLASSES + o];
            if (raw != e) ok = false;
            if (std::abs(raw - e) > worst) worst = std::abs(raw - e);
            if (flog[s * N_CLASSES + o] > flog[s * N_CLASSES + fbest]) fbest = o;
        }
        exact += ok;
        agree += (pred == fbest);
        correct += (pred == lab[s]);
    }
    printf("windows %d | bit-exact vs Python fixed model %d/%d (worst diff %d LSB)\n", n, exact, n, worst);
    printf("mean spikes per window: input %.1f, hidden1 %.1f, hidden2 %.1f\n",
           (double)tot_spk[0] / n, (double)tot_spk[1] / n, (double)tot_spk[2] / n);
    printf("prediction agreement with float model %.2f %% | accuracy %.2f %%\n",
           100.0 * agree / n, 100.0 * correct / n);
    if (exact == n) { printf("*** TEST PASSED ***\n"); return 0; }
    printf("*** TEST FAILED ***\n");
    return 1;
}
