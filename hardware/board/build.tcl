set src [file dirname [file normalize [info script]]]
source $src/../hls/variant.tcl
set_param board.repoPaths [list [file normalize ~/projects/finn-pose/deps/board_files]]
set pose_repo $out/hls/sol/impl/ip
set out [file normalize "$src/../build/system"]
set camera_xdc j3_compact12.xdc
create_project -force pose3 $out/board -part xczu3eg-sfvc784-2-e
set_property board_part realdigital.org:aup-zu3-8gb:part0:1.0 [current_project]
set_property ip_repo_paths $pose_repo [current_project]
update_ip_catalog
create_bd_design system_top
proc ip {name type} {create_bd_cell -type ip -vlnv xilinx.com:ip:${type}:* $name}
proc bus {a b} {connect_bd_intf_net [get_bd_intf_pins $a] [get_bd_intf_pins $b]}
proc wire {a pins} {foreach b $pins {connect_bd_net [get_bd_pins $a] [get_bd_pins $b]}}
ip ps zynq_ultra_ps_e
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells ps]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 1 CONFIG.PSU__USE__M_AXI_GP1 0 CONFIG.PSU__USE__M_AXI_GP2 0 CONFIG.PSU__USE__S_AXI_GP2 1 CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ 100] [get_bd_cells ps]
create_bd_cell -type ip -vlnv xilinx.com:hls:pose_round:* pose_net
ip control_bus smartconnect
ip memory_bus smartconnect
ip rst proc_sys_reset
set_property CONFIG.NUM_SI 1 [get_bd_cells control_bus]
set_property CONFIG.NUM_SI 6 [get_bd_cells memory_bus]
bus ps/M_AXI_HPM0_FPD control_bus/S00_AXI
bus control_bus/M00_AXI pose_net/s_axi_control
set i 0
foreach bundle {front_read front_write back_read back_write head_read head_write} {
    bus pose_net/m_axi_$bundle [format "memory_bus/S%02d_AXI" $i]
    incr i
}
bus memory_bus/M00_AXI ps/S_AXI_HP0_FPD
wire ps/pl_clk0 {ps/maxihpm0_fpd_aclk ps/saxihp0_fpd_aclk pose_net/ap_clk control_bus/aclk memory_bus/aclk rst/slowest_sync_clk}
wire ps/pl_resetn0 {rst/ext_reset_in}
wire rst/peripheral_aresetn {pose_net/ap_rst_n control_bus/aresetn memory_bus/aresetn}
source $src/camera_bd.tcl
assign_bd_address
validate_bd_design
save_bd_design
set bd [get_files system_top.bd]
add_files -norecurse [make_wrapper -files $bd -top]
set_property top system_top_wrapper [current_fileset]
launch_runs impl_1 -to_step write_bitstream -jobs 3
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {error [get_property STATUS [get_runs impl_1]]}
open_run impl_1
report_utilization -file $out/board_utilization.rpt
report_timing_summary -file $out/board_timing.rpt
report_route_status -file $out/board_route.rpt
file copy -force $out/board/pose3.runs/impl_1/system_top_wrapper.bit $out/pose3.bit
file copy -force $out/board/pose3.gen/sources_1/bd/system_top/hw_handoff/system_top.hwh $out/pose3.hwh
