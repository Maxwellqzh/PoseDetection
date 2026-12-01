set out [file normalize [lindex $argv 0]]
open_checkpoint $out/board/pose3.runs/impl_1/system_top_wrapper_routed.dcp
set pads {
 cam_sda AC12 cam_scl AD12 cam_pclk AE12
 cam_d[0] AE15 cam_d[1] AF13 cam_d[2] AG14 cam_d[3] AC11
 cam_d[4] AH14 cam_d[5] AH13 cam_d[6] AG13 cam_d[7] AF12
 cam_vsync AH12 cam_href AH11 cam_rst_n AF11 cam_pwdn AH10
}
if {[lindex $argv 1] eq "compact12"} {
    set pads {
        cam_sda AC12 cam_scl AD12 cam_pclk AE12 cam_vsync AE15 cam_href AF13
        cam_d[0] AG14 cam_rst_n AC11 cam_d[2] AH14 cam_d[4] AH13 cam_d[1] AG13
        cam_d[3] AF12 cam_d[6] AH12 cam_pwdn AH11 cam_d[5] AF11 cam_d[7] AG11
    }
}
foreach {signal expected} $pads {
    set pin [get_ports $signal]
    set actual [get_property PACKAGE_PIN $pin]
    if {$actual ne $expected || [get_property IOSTANDARD $pin] ne "LVCMOS33"} {
        error "Invalid camera pad $signal $actual (expected $expected LVCMOS33)"
    }
    puts "CAM_PAD $signal $actual"
}
report_io -file $out/camera_routed_io.rpt
report_cdc -summary -file $out/camera_cdc.rpt
puts "CAM_PINS_OK"
