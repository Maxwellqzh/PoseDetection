set cam_src [file normalize "$src/../ov5640"]
add_files -norecurse $cam_src/dvp_capture.v
add_files -fileset constrs_1 -norecurse $cam_src/$camera_xdc
update_compile_order -fileset sources_1
create_bd_cell -type module -reference dvp_capture capture
ip camera_gpio axi_gpio
set_property -dict [list CONFIG.C_IS_DUAL 1 CONFIG.C_GPIO_WIDTH 5 CONFIG.C_GPIO2_WIDTH 5 CONFIG.C_ALL_OUTPUTS 1 CONFIG.C_ALL_INPUTS_2 1 CONFIG.C_DOUT_DEFAULT 0x00000008] [get_bd_cells camera_gpio]
wire camera_gpio/gpio_io_o {capture/control}
wire capture/status {camera_gpio/gpio2_io_i}
ip camera_dma axi_dma
set_property -dict [list CONFIG.c_include_sg 0 CONFIG.c_include_mm2s 0 CONFIG.c_include_s2mm 1 CONFIG.c_sg_length_width 23 CONFIG.c_addr_width 40 CONFIG.c_s_axis_s2mm_tdata_width 16 CONFIG.c_m_axi_s2mm_data_width 64 CONFIG.c_s2mm_burst_size 16] [get_bd_cells camera_dma]
set_property CONFIG.NUM_MI 3 [get_bd_cells control_bus]
bus control_bus/M01_AXI camera_gpio/S_AXI
bus control_bus/M02_AXI camera_dma/S_AXI_LITE
bus capture/m_axis camera_dma/S_AXIS_S2MM
ip camera_mem smartconnect
set_property CONFIG.NUM_SI 1 [get_bd_cells camera_mem]
set_property CONFIG.PSU__USE__S_AXI_GP3 1 [get_bd_cells ps]
bus camera_dma/M_AXI_S2MM camera_mem/S00_AXI
bus camera_mem/M00_AXI ps/S_AXI_HP1_FPD
wire ps/pl_clk0 {capture/aclk camera_gpio/s_axi_aclk camera_dma/s_axi_lite_aclk camera_dma/m_axi_s2mm_aclk camera_mem/aclk ps/saxihp1_fpd_aclk}
wire rst/peripheral_aresetn {capture/aresetn camera_gpio/s_axi_aresetn camera_dma/axi_resetn camera_mem/aresetn}
foreach {pin dir} {pclk I vsync I href I scl IO sda IO rst_n O pwdn O} {
    create_bd_port -dir $dir cam_$pin
    connect_bd_net [get_bd_ports cam_$pin] [get_bd_pins capture/$pin]
}
create_bd_port -dir I -from 7 -to 0 cam_d
connect_bd_net [get_bd_ports cam_d] [get_bd_pins capture/d]
