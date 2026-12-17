# cnn1d - HLS accelerator of the 1D gesture CNN

1. Generate the weights and the testbench data (from `py_code/`):
   `python3 export_cnn_hls.py` (deployment model `runs/cnn1d/iir/all`)
   or `python3 export_cnn_hls.py --model runs/cnn1d/iir/D/model.pt` (fold D: tb data = test user D).
   It prints float vs fixed-point accuracy and agreement (report: "quantisation effect").
2. C simulation (expects `*** TEST PASSED ***`, i.e. bit-exact with the Python model):
   `vitis-run --mode hls --csim --config hls_config.cfg --work_dir cnn1d_hls`
3. Synthesis (latency + LUT/FF/DSP/BRAM for the report):
   `v++ -c --mode hls --config hls_config.cfg --work_dir cnn1d_hls`
4. Export the IP for Vivado:
   `vitis-run --mode hls --package --config hls_config.cfg --work_dir cnn1d_hls`

Interface (same idea as assignment 2's ds_cnn): `window` = 312 x 6 int16 frames in DDR
(m_axi), `pred_out` and `logits_out` (feat_t = value*256) over AXI-Lite, ap_ctrl_hs.
Normalisation is done inside the IP, so the ARM only copies frames 104..415 of the capture.
