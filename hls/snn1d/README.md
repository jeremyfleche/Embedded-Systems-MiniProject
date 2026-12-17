# snn1d - HLS accelerator of the gesture SNN

Same flow and interface as `../cnn1d` (window of 312 x 6 int16 in DDR via m_axi,
results over AXI-Lite), plus `spikes_out[3]` = spike counts [input, hidden1, hidden2].

1. `python3 export_snn_hls.py --model runs/snn/iir/D/model.pt` (from `py_code/`)
2. `vitis-run --mode hls --csim --config hls_config.cfg --work_dir snn1d_hls` -> `*** TEST PASSED ***`
3. `v++ -c --mode hls --config hls_config.cfg --work_dir snn1d_hls`
4. `vitis-run --mode hls --package --config hls_config.cfg --work_dir snn1d_hls`

Everything (normalisation, delta encoding, 2 x 64 LIF, read-out, argmax) runs in the PL.
Synapses are event-driven: one weight row is added per spike, no multiplications, so the
latency depends on the spike count (report min / avg / max from the board).
