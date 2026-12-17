# Simulate tb_fir against a standalone copy of the FIR Compiler from the
# data_capture_fir block design.
#
# Why a copy: IP that lives inside a block design is only compiled for
# simulation when the block design itself is in the testbench hierarchy, so
# tb_fir saw a black box. A standalone IP is compiled normally.
# The copy (fir_tb_ref) takes every relevant setting from fir_compiler_0 in the
# block design -> re-run this script whenever you change the FIR there.
#
# In the Vivado Tcl console:
#   source C:/Users/Bimbus/Documents/ES/final_project/vivado_part/scripts/sim_fir_tb.tcl

set proj_dir [get_property DIRECTORY [current_project]]
set coe      [file normalize "$proj_dir/../py_code/final_project_fir_norm.coe"]
set tb_src   "$proj_dir/project_imu_spi_uart.srcs/sim_1/new/tb_fir.vhd"
set ref      fir_tb_ref

# --- 1. read the FIR settings from the block design
open_bd_design [get_files data_capture_fir.bd]
set fir [get_bd_cells fir_compiler_0]
set names {Filter_Type CoefficientSource Coefficient_Sets Number_Channels
           RateSpecification SamplePeriod Clock_Frequency Sample_Frequency
           Quantization Coefficient_Width Coefficient_Sign
           Coefficient_Fractional_Bits Coefficient_Structure
           Data_Sign Data_Width Data_Fractional_Bits
           Output_Rounding_Mode Output_Width Filter_Architecture
           DATA_Has_TLAST S_DATA_Has_TUSER M_DATA_Has_TUSER Has_ARESETn}
set cfg [list CONFIG.Coefficient_File $coe]
foreach n $names {
    set v [get_property -quiet CONFIG.$n $fir]
    if {$v ne ""} { lappend cfg CONFIG.$n $v }
}
puts "FIR settings copied from block design:"
foreach {k v} $cfg { puts "  $k = $v" }

# --- 2. create or update the standalone copy
close_sim -force -quiet
if {[llength [get_ips -quiet $ref]] == 0} {
    create_ip -name fir_compiler -vendor xilinx.com -library ip -module_name $ref
}
set_property -dict $cfg [get_ips $ref]
set xci [get_files $ref.xci]
# testbench only: no out-of-context synthesis run for the copy. It is not
# instantiated in the design, so it is never synthesized into the hardware.
# (USED_IN_SYNTHESIS false would make Vivado error on the IP's OOC fileset.)
set_property -quiet USED_IN_SYNTHESIS true $xci   ;# undo the earlier version of this script
set_property generate_synth_checkpoint false $xci
generate_target {instantiation_template simulation} $xci
export_ip_user_files -of_objects $xci -no_script -sync -force -quiet
puts "$ref: Output_Width=[get_property CONFIG.Output_Width [get_ips $ref]]\
      rounding=[get_property CONFIG.Output_Rounding_Mode [get_ips $ref]]"

# --- 3. testbench setup (port width follows Output_Width, padded to bytes)
set ow [get_property CONFIG.Output_Width [get_ips $ref]]
set tdata_w [expr {(($ow + 7) / 8) * 8}]
if {[llength [get_files -quiet -of_objects [get_filesets sim_1] $tb_src]] == 0} {
    add_files -fileset sim_1 -norecurse $tb_src
}
set_property top tb_fir [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
set_property generic "OUT_TDATA_W=$tdata_w" [get_filesets sim_1]
puts "testbench: OUT_TDATA_W=$tdata_w (Output_Width $ow)"
set_property -name {xsim.simulate.runtime} -value {all} -objects [get_filesets sim_1]
# no waveform recording: much faster, the result is the output file anyway.
# (set back to "typical" if you want to look at waveforms)
set_property -name {xsim.elaborate.debug_level} -value {off} -objects [get_filesets sim_1]
update_compile_order -fileset sim_1

# --- 4. fresh simulation
reset_simulation -simset sim_1 -mode behavioral
launch_simulation
