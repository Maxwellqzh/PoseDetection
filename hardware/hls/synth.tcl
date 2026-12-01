set src [file dirname [file normalize [info script]]]
source $src/variant.tcl
cd $out
open_project -reset hls
set_top pose_round
add_files $src/core.cpp -cflags $cflags
open_solution -reset sol -flow_target vivado
set_part xczu3eg-sfvc784-2-e
create_clock -period 10
config_compile -pipeline_loops 0
csynth_design
export_design -format ip_catalog -rtl verilog
exit
