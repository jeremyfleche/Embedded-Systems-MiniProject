# Fix + run the FIR Compiler testbench (tb_fir).
# In the Vivado Tcl console, with project_imu_spi_uart open:
#   source C:/Users/Bimbus/Documents/ES/final_project/vivado_part/scripts/fix_tb_fir.tcl

set proj_dir [get_property DIRECTORY [current_project]]
set tb_src   "$proj_dir/project_imu_spi_uart.srcs/sim_1/new/tb_fir.vhd"
set bd_file  [get_files data_capture_fir.bd]

# 1. FIR output width 17 -> keeps bits 31..15 of the 32-bit full-precision
#    result = shift by 15 = correct scale (16 would halve every value).
#    Rounding mode is left as configured.
open_bd_design $bd_file
set fir [get_bd_cells fir_compiler_0]
set_property CONFIG.Output_Width 17 $fir
puts "FIR: Output_Width=[get_property CONFIG.Output_Width $fir]\
      rounding=[get_property CONFIG.Output_Rounding_Mode $fir]"
validate_bd_design
save_bd_design

# 2. Generate the IP output products (the simulation model was missing ->
#    "black box" in elaboration).
generate_target all $bd_file
export_ip_user_files -of_objects $bd_file -no_script -sync -force -quiet

# 3. Testbench belongs in the simulation set, not the design sources.
set stray [get_files -quiet -of_objects [get_filesets sources_1] *tb_fir.vhd]
if {[llength $stray] > 0} {
    remove_files -fileset sources_1 $stray
    puts "removed tb_fir.vhd from sources_1"
}
if {[llength [get_files -quiet -of_objects [get_filesets sim_1] $tb_src]] == 0} {
    add_files -fileset sim_1 -norecurse $tb_src
}
set_property top tb_fir [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]

# 4. Output_Width 17 -> m_axis_data_tdata is padded to 24 bits.
set_property generic {OUT_TDATA_W=24} [get_filesets sim_1]

# 5. Run until the testbench stops the clock by itself.
set_property -name {xsim.simulate.runtime} -value {all} -objects [get_filesets sim_1]
update_compile_order -fileset sim_1

launch_simulation
