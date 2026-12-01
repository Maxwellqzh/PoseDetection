# AUP-ZU3 8 GB Linux deployment

## 板上运行

将 deploy/hardware 和 deploy/algorithm 复制到板上同一个项目目录，使 hardware 和 algorithm 成为相邻文件夹。在该目录执行：

```bash
sudo bash algorithm/start_phone.sh
```

PS 从 OV5640 采集 640×480 RGB565 图像，竖屏模式旋转后缩放为 192×256，调用 FPGA 上的 LightPose SimCC，再将关键点绘制到 480×640 的画面。手机预览在板上的 127.0.0.1:18765 提供服务，需要电脑进行转发。tools/windows 下的示例脚本使用原开发机的虚拟机地址，按实际网络调整。

## 从源码构建

在 Vivado/Vitis HLS 2024.2 环境下，从本目录运行以下命令。先在 board.tcl 中将 board.repoPaths 指向包含 RealDigital AUP-ZU3 8 GB 板卡定义的目录。

```bash
python3 hardware/three_stage/prepare.py
vitis_hls -f hardware/three_stage/synth.tcl
vivado -mode batch -source hardware/three_stage/board.tcl
```

prepare.py 需要 NumPy，使用 memory.f32 和 schedule.hpp 重新生成 network.hpp 和 weights.i8。计算核心为 pose_round，整板顶层为 system_top_wrapper。摄像头接线约束在 hardware/ov5640/j3_compact12.xdc。reports 存放该部署版本的综合、布线和时序报告。
