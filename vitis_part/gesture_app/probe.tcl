# probe.tcl - look inside the running board, without stopping the app
#
#   cd vitis_part
#   xsdb gesture_app/probe.tcl iir      (filter of the bitstream on the board)
#
# For 20 s, prints every 0.5 s: the GPIO bit (frame_complete) and frame 0 and
# frame 200 of the capture BRAM. Press BTN2 (capture) during these 20 s.
#   - GPIO goes 1 -> 0 -> 1 and the BRAM numbers change : the capture works
#   - GPIO never changes                                  : capture never starts / finishes
#   - BRAM values all 0 or never change                   : no data from the IMU
connect
# xsdb only reads PL addresses once it knows the hardware design: load the .xsa
set here [file normalize [file dirname [info script]]]
set kind [expr {$argc > 0 ? [lindex $argv 0] : "iir"}]
set xsa [file join [file dirname [file dirname $here]] vivado_part gesture_$kind.xsa]
targets -set -nocase -filter {name =~ "APU*"}
loadhw -hw $xsa -mem-ranges [list {0x40000000 0xbfffffff}]
# read through CPU core #1: the app runs on core #0 only, so core #1 can be
# halted and used to read the PL without disturbing the app
targets -set -nocase -filter {name =~ "*A9*#1"}
catch {stop}
after 200
proc words {addr n} {
    set out {}
    foreach w [mrd -value $addr $n] {
        set v [expr {$w & 0xFFFF}]
        if {$v >= 32768} { set v [expr {$v - 65536}] }
        lappend out $v
    }
    return $out
}
puts "time  gpio  frame0(gx gy gz ax ay az)            frame200"
for {set i 0} {$i < 40} {incr i} {
    set g [expr {[mrd -value 0x41200000] & 1}]
    set f0 [words 0x40000000 6]
    set f200 [words [expr {0x40000000 + 200*6*4}] 6]
    puts [format "%4.1f  %d     %-36s %s" [expr {$i/2.0}] $g $f0 $f200]
    after 500
}
disconnect
