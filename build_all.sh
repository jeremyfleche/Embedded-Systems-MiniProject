#!/usr/bin/env zsh
# build_all.sh - from trained models to board files, for one or more filters.
#
#   ./build_all.sh rot iir fir raw     # models from runs/cnn1d_rot + runs/snn_rot
#   ./build_all.sh "" iir              # models from runs/cnn1d + runs/snn (no tag)
#
# For each filter: export the "all" weights -> HLS csim + synthesis + package (CNN, SNN)
# -> Vivado bitstream + .xsa -> Vitis app. Stops at the first error.
# Logs: build_logs/<filter>_*.log (in this folder). The board is not needed.
set -e
export PATH=/tools/2026.1/Vitis/bin:/tools/2026.1/Vivado/bin:$PATH
MP=${0:A:h}
tag=$1; shift
suffix=${tag:+_$tag}
mkdir -p $MP/build_logs

for kind in "$@"; do
  echo "=== $kind (models runs/cnn1d$suffix, runs/snn$suffix) ==="
  L=$MP/build_logs/$kind
  cd $MP/py_code
  python3 export_cnn_hls.py --model runs/cnn1d$suffix/$kind/all/model.pt > ${L}_export.log 2>&1
  python3 export_snn_hls.py --model runs/snn$suffix/$kind/all/model.pt >> ${L}_export.log 2>&1
  for net in cnn1d snn1d; do
    cd $MP/hls/$net
    echo "  $net: csim"
    vitis-run --mode hls --csim --config hls_config.cfg --work_dir ${net}_hls > ${L}_${net}_csim.log 2>&1
    grep -q "TEST PASSED" ${L}_${net}_csim.log || { echo "  $net csim FAILED, see ${L}_${net}_csim.log"; exit 1; }
    grep "bit-exact" ${L}_${net}_csim.log
    echo "  $net: synthesis + package"
    v++ -c --mode hls --config hls_config.cfg --work_dir ${net}_hls > ${L}_${net}_synth.log 2>&1
    vitis-run --mode hls --package --config hls_config.cfg --work_dir ${net}_hls > ${L}_${net}_package.log 2>&1
  done
  echo "  Vivado (20-40 min)"
  cd $MP/vivado_part
  vivado -mode batch -source scripts/build_gesture.tcl -tclargs $kind > ${L}_vivado.log 2>&1
  grep "DONE:" ${L}_vivado.log
  echo "  Vitis app"
  cd $MP/vitis_part
  vitis -s gesture_app/build_app.py $kind > ${L}_vitis.log 2>&1
  grep "== done" ${L}_vitis.log
done
echo "=== all done: $* ==="
