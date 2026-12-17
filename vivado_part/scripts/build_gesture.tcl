# ============================================================================
# build_gesture.tcl - add the CNN and SNN accelerators to a capture design and
#                     build the bitstream + .xsa
#
#   vivado -mode batch -source scripts/build_gesture.tcl -tclargs iir    (or raw / fir)
#   (run from MiniProject/vivado_part, with the Vivado GUI closed)
#
# What it does, without touching the existing block designs:
#   1. opens project_imu_spi_uart.xpr and adds the two HLS IPs to the IP catalog
#      (../hls/cnn1d/cnn1d_hls and ../hls/snn1d/snn1d_hls, run the HLS package step first)
#   2. copies data_capture{,_fir,_iir}.bd to a NEW block design gesture_<filter>
#      (via write_bd_tcl, because the original IPs are locked: older Vivado)
#   3. adds cnn1d_0 and snn1d_0:
#        control : PS M_AXI_GP0 -> smartconnect_0 -> s_axi_control (AXI-Lite)
#        data    : m_axi_gmem -> new SmartConnect -> PS S_AXI_HP0 -> DDR
#      everything on FCLK_CLK0 = 100 MHz (the IMU chain keeps its own divided clock)
#   4. wrapper, synthesis, implementation, bitstream, reports, gesture_<filter>.xsa
#
# PS/PL partition: IMU SPI, filter, 4 s capture in BRAM, both accelerators = PL;
# ARM = copies the 312-frame window BRAM -> DDR, starts the IPs, UART output.
# ============================================================================
set kind [expr {[llength $argv] > 0 ? [lindex $argv 0] : "iir"}]
set src_of {raw data_capture fir data_capture_fir iir data_capture_iir}
if {![dict exists $src_of $kind]} { error "argument must be raw, fir or iir" }
set src_bd [dict get $src_of $kind]
set new_bd gesture_$kind

set here [file normalize [file join [file dirname [info script]] ..]]
cd $here
open_project project_imu_spi_uart.xpr

# ---- 1) HLS IPs
proc find_ip {dir depth} {
    if {$depth < 0 || ![file isdirectory $dir]} { return "" }
    if {[file exists [file join $dir component.xml]]} { return $dir }
    foreach d [glob -nocomplain -type d -directory $dir *] {
        set r [find_ip $d [expr {$depth - 1}]]
        if {$r ne ""} { return $r }
    }
    return ""
}
set repos [get_property ip_repo_paths [current_project]]
foreach net {cnn1d snn1d} {
    set d [find_ip [file normalize [file join $here .. hls $net ${net}_hls]] 6]
    if {$d eq ""} { error "$net IP not found: run 'vitis-run --mode hls --package ...' in hls/$net first" }
    puts "$net IP: $d"
    if {[lsearch -exact $repos $d] < 0} { lappend repos $d }
}
set_property ip_repo_paths $repos [current_project]
update_ip_catalog

# ---- 2) new block design, copied from the capture design
# The group's designs were made with an older Vivado: some of their IPs are
# "locked" (processing_system7, axi_gpio, proc_sys_reset), which forbids
# save_bd_design_as. So the design is exported as a Tcl script (read-only on the
# original) and rebuilt under the new name with the current IP versions; the
# IP settings (PS7 configuration, GPIO, ...) are kept by the script.
# A previous gesture_<filter> design is deleted and rebuilt, so that the
# accelerators always contain the weights that were packaged last.
if {[get_files -quiet $new_bd.bd] ne ""} {
    puts "removing the previous $new_bd block design"
    catch {close_bd_design [get_bd_designs -quiet $new_bd]}
    set old_files [get_files -quiet [list $new_bd.bd ${new_bd}_wrapper.v ${new_bd}_wrapper.vhd]]
    catch {export_ip_user_files -of_objects [get_files $new_bd.bd] -no_script -reset -force -quiet}
    remove_files $old_files
    foreach d [list project_imu_spi_uart.srcs/sources_1/bd/$new_bd project_imu_spi_uart.gen/sources_1/bd/$new_bd] {
        file delete -force [file join $here $d]
    }
}
if {[get_files -quiet $new_bd.bd] eq ""} {
    open_bd_design [get_files $src_bd.bd]
    file mkdir reports
    set copy_tcl [file join $here reports ${new_bd}_copy_of_${src_bd}.tcl]
    write_bd_tcl -force -no_ip_version -bd_name $new_bd $copy_tcl
    close_bd_design [current_bd_design]
    source $copy_tcl
    save_bd_design
    close_bd_design [current_bd_design]
}
open_bd_design [get_files $new_bd.bd]
puts "Block design: [current_bd_design] (copy of $src_bd)"

# ---- 2b) fix of the group's IIR design: the HLS IIR's active-low reset ap_rst_n
# is left unconnected in data_capture_iir.bd, so it is tied to 0 and the filter
# stays in reset: it never outputs a sample and the capture never fills.
# Tie it to a constant 1 (the filter state starts at 0 from configuration, and
# NOT(rst) is refused by validation: polarity mismatch ACTIVE_HIGH vs ACTIVE_LOW).
set iir_rst [get_bd_pins -quiet iir_filter_0/ap_rst_n]
if {$iir_rst ne "" && [get_bd_nets -quiet -of_objects $iir_rst] eq ""} {
    if {[catch {create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 iir_rst_one}]} {
        create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 iir_rst_one
    }
    set_property -dict [list CONFIG.CONST_VAL {1} CONFIG.CONST_WIDTH {1}] [get_bd_cells iir_rst_one]
    connect_bd_net [get_bd_pins iir_rst_one/dout] $iir_rst
    puts "IIR fix: iir_filter_0/ap_rst_n <- constant 1"
}

# ---- 3) accelerators
set ps processing_system7_0
set clk "/$ps/FCLK_CLK0 (100 MHz)"
if {[get_bd_cells -quiet cnn1d_0] eq ""} {
    set_property CONFIG.PCW_USE_S_AXI_HP0 {1} [get_bd_cells $ps]
    create_bd_cell -type ip -vlnv sdu:hls:cnn1d:1.0 cnn1d_0
    create_bd_cell -type ip -vlnv sdu:hls:snn1d:1.0 snn1d_0

    foreach ip {cnn1d_0 snn1d_0} {
        apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
            Clk_master $clk Clk_slave $clk Clk_xbar $clk \
            Master /$ps/M_AXI_GP0 Slave /$ip/s_axi_control \
            intc_ip {/smartconnect_0} master_apm {0}] [get_bd_intf_pins $ip/s_axi_control]
    }
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
        Clk_master $clk Clk_slave $clk Clk_xbar $clk \
        Master /cnn1d_0/m_axi_gmem Slave /$ps/S_AXI_HP0 \
        intc_ip {New AXI SmartConnect} master_apm {0}] [get_bd_intf_pins $ps/S_AXI_HP0]
    # the SmartConnect that now drives HP0 also takes the SNN master
    set hp_net [get_bd_intf_nets -of_objects [get_bd_intf_pins $ps/S_AXI_HP0]]
    set hp_ic ""
    foreach c [get_bd_cells -of_objects $hp_net] {
        if {[get_property NAME $c] ne $ps} { set hp_ic [get_property NAME $c] }
    }
    puts "HP0 interconnect: $hp_ic"
    apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config [list \
        Clk_master $clk Clk_slave $clk Clk_xbar $clk \
        Master /snn1d_0/m_axi_gmem Slave /$ps/S_AXI_HP0 \
        intc_ip /$hp_ic master_apm {0}] [get_bd_intf_pins snn1d_0/m_axi_gmem]
}
assign_bd_address
validate_bd_design
save_bd_design

# ---- 4) wrapper + build
set bd_file [get_files $new_bd.bd]
set wrapper [make_wrapper -files $bd_file -top]
if {[get_files -quiet [file tail $wrapper]] eq ""} { add_files -norecurse $wrapper }
set_property top ${new_bd}_wrapper [current_fileset]
update_compile_order -fileset sources_1

reset_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "Implementation failed, see project_imu_spi_uart.runs/impl_1/runme.log"
}
open_run impl_1
file mkdir reports/$kind
report_utilization -hierarchical -file reports/$kind/utilization_hier.rpt
report_utilization -file reports/$kind/utilization.rpt
report_timing_summary -file reports/$kind/timing.rpt
report_power -file reports/$kind/power.rpt
write_hw_platform -fixed -include_bit -force -file gesture_$kind.xsa
puts "DONE: vivado_part/gesture_$kind.xsa and vivado_part/reports/$kind/"
