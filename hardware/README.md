# AUP-ZU3 硬件

- hls/ 定义共享计算核心 pose_round，含模型参数生成脚本、卷积与 SimCC 实现。
- board/ 用 Vivado 集成 PS、计算 IP、AXI、摄像头 DMA、时钟和引脚约束。顶层为 system_top_wrapper。
- deploy/ 存放配套的 pose3.bit、pose3.hwh 和 weights.i8。
- reports/ 存放此部署版本的综合、布线和时序报告。

在仓库根目录运行以下命令。构建使用 NumPy、Vitis HLS 2024.2、Vivado 2024.2 和 RealDigital AUP-ZU3 8 GB 板卡定义。board/build.tcl 的 board.repoPaths 指向板卡定义所在目录，换机时按实际安装位置调整。

```bash
python3 hardware/hls/prepare.py
vitis_hls -f hardware/hls/synth.tcl
vivado -mode batch -source hardware/board/build.tcl
```

生成的 HLS 工程在 hardware/build/core/hls，整板工程在 hardware/build/system/board/pose3.xpr。重新构建的 bit 与 hwh 位于 hardware/build/system，新权重位于 hardware/build/core。使用配套的三个文件部署。
