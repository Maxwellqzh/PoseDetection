# Final 12-row harness. J3-1 = 3V3, J3-6 = GND.
# J3-3
set_property -dict {PACKAGE_PIN AC12 IOSTANDARD LVCMOS33} [get_ports {cam_sda}]
# J3-5
set_property -dict {PACKAGE_PIN AD12 IOSTANDARD LVCMOS33} [get_ports {cam_scl}]
# J3-7
set_property -dict {PACKAGE_PIN AE12 IOSTANDARD LVCMOS33} [get_ports {cam_pclk}]
# J3-8
set_property -dict {PACKAGE_PIN AE15 IOSTANDARD LVCMOS33} [get_ports {cam_vsync}]
# J3-10
set_property -dict {PACKAGE_PIN AF13 IOSTANDARD LVCMOS33} [get_ports {cam_href}]
# J3-11
set_property -dict {PACKAGE_PIN AG14 IOSTANDARD LVCMOS33} [get_ports {cam_d[0]}]
# J3-12
set_property -dict {PACKAGE_PIN AC11 IOSTANDARD LVCMOS33} [get_ports {cam_rst_n}]
# J3-13
set_property -dict {PACKAGE_PIN AH14 IOSTANDARD LVCMOS33} [get_ports {cam_d[2]}]
# J3-15
set_property -dict {PACKAGE_PIN AH13 IOSTANDARD LVCMOS33} [get_ports {cam_d[4]}]
# J3-16
set_property -dict {PACKAGE_PIN AG13 IOSTANDARD LVCMOS33} [get_ports {cam_d[1]}]
# J3-18
set_property -dict {PACKAGE_PIN AF12 IOSTANDARD LVCMOS33} [get_ports {cam_d[3]}]
# J3-19
set_property -dict {PACKAGE_PIN AH12 IOSTANDARD LVCMOS33} [get_ports {cam_d[6]}]
# J3-21
set_property -dict {PACKAGE_PIN AH11 IOSTANDARD LVCMOS33} [get_ports {cam_pwdn}]
# J3-22
set_property -dict {PACKAGE_PIN AF11 IOSTANDARD LVCMOS33} [get_ports {cam_d[5]}]
# J3-24
set_property -dict {PACKAGE_PIN AG11 IOSTANDARD LVCMOS33} [get_ports {cam_d[7]}]
create_clock -name cam_pclk -period 20.000 [get_ports cam_pclk]
# Budget 1--8 ns from the sensor launch edge (opposite to the PL sampling edge).
set_input_delay -clock cam_pclk -clock_fall -min 1.0 [get_ports {cam_d[*] cam_href cam_vsync}]
set_input_delay -clock cam_pclk -clock_fall -max 8.0 [get_ports {cam_d[*] cam_href cam_vsync}]
set_false_path -to [get_pins -of_objects [get_cells -hier -regexp {.*arm_sync_reg\[0\]|.*st1_reg\[[0-4]\]}] -filter {REF_PIN_NAME == D}]
