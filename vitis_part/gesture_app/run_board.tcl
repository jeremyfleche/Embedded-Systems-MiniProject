# run_board.tcl - program the PYNQ-Z2 and start gesture_app without the Vitis IDE
#
#   cd vitis_part
#   xsdb gesture_app/run_board.tcl iir          (or fir / raw)
#
# Board: boot jumper on JTAG, USB connected, powered.
# Steps: reset, bitstream, PS7 init (ps7_init.tcl from the .xsa), download the .elf, run.
set kind [expr {$argc > 0 ? [lindex $argv 0] : "iir"}]
set here [file normalize [file dirname [info script]]]
set vp   [file dirname $here]
set mp   [file dirname $vp]
set xsa  [file join $mp vivado_part gesture_$kind.xsa]
set elf  [file join $vp gesture_ws gesture_${kind}_app build gesture_${kind}_app.elf]
foreach f [list $xsa $elf] {
    if {![file exists $f]} { error "$f not found" }
}

# unpack the .xsa (a zip): bitstream + ps7_init.tcl
set hw [file join $here build_src hw_$kind]
file delete -force $hw
file mkdir $hw
exec unzip -o -q $xsa -d $hw
set bit [lindex [glob -nocomplain -directory $hw *.bit] 0]
set init [lindex [glob -nocomplain -directory $hw ps7_init.tcl */ps7_init.tcl] 0]
if {$init eq ""} {
    # not in the .xsa: take the one generated with the PS7 IP by Vivado
    set init [lindex [glob -nocomplain [file join $mp vivado_part project_imu_spi_uart.gen sources_1 bd gesture_$kind ip *processing_system7* ps7_init.tcl]] 0]
}
if {$bit eq "" || $init eq ""} { error "bitstream ($bit) or ps7_init.tcl ($init) not found" }
puts "bitstream: $bit\nps7_init : $init\nelf      : $elf"

connect
targets -set -nocase -filter {name =~ "APU*"}
rst -system
after 1000
puts "programming the FPGA ..."
fpga -file $bit
targets -set -nocase -filter {name =~ "APU*"}
source $init
ps7_init
ps7_post_config
targets -set -nocase -filter {name =~ "*A9*#0"}
rst -processor
dow $elf
con
after 500
puts "gesture_app is running (filter $kind). The serial port can be used now."
disconnect
