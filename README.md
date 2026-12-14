# LightPose-SimCC · AUP-ZU3 单人姿态估计

OV5640 的 RGB565 视频经 FPGA 采集到 DDR，板上 ARM 完成图像预处理，PL 加速器执行 W8A8 神经网络，最后由 ARM 解码 17 个关键点并提供骨架预览。

| 目录 | 运行位置与内容 |
|---|---|
| [training/](training/) | Windows/Linux 上位机。模型、训练、COCO 验证、断点及 QONNX 导出。 |
| [hardware/](hardware/README.md) | FPGA（PL）。HLS 计算核心、DVP 采集、Vivado 工程脚本、部署文件和布局布线报告。 |
| [ps/](ps/README.md) | 板上 ARM（PS）。摄像头配置、裁剪与量化、DDR 双缓冲调度、坐标解码与预览。PS 目录中的 windows 子目录存放电脑端转发脚本。 |
| [report/](report/main.tex) | 课程报告的 LaTeX 正文；[history/](report/history/) 保存设计演进和早期实验。 |
| [presentation/](presentation/) | [课程汇报 PPT](presentation/秦振航_李欣然_基于FPGA的实时姿态识别系统.pptx)，介绍姿态估计网络、FPGA 加速器设计与板端演示。 |

## 使用现成加速器

在 PYNQ 板上准备以下布局。将 hardware/deploy/ 的三个文件复制进板端 hardware/，将 ps/algorithm/ 整个目录复制到与 hardware/ 同级的位置。

```text
/home/xilinx/jupyter_notebooks/PoseDetection/
├── hardware/     pose3.bit、pose3.hwh、weights.i8
└── algorithm/    start_phone.sh、capture_pose.py 等
```

在板端终端运行：

```sh
cd /home/xilinx/jupyter_notebooks/PoseDetection
sudo bash algorithm/start_phone.sh
```

预览服务监听板端回环地址的 18765 端口，转发方法见 [PS 使用说明](ps/README.md)。重新生成板级设计时按 [硬件构建说明](hardware/README.md) 运行参数生成、HLS 综合和 Vivado 实现。

## 训练、验证与导出

在仓库根目录使用已配置 PyTorch 的环境运行。模型配置在 [config.yaml](training/src/config.yaml)，当前部署模型输入高 256、宽 192，采用单尺度 SimCC k=1。自备 COCO 2017，默认目录为 training/zip/；原 Windows 工作区数据仍在根目录 zip/ 时，可将 coco_root 设为 ../../zip。数据路径相对于配置文件解析。

```sh
python -m pip install -r training/src/requirements.txt
python training/src/val.py
python training/src/export_qonnx.py
python -u training/src/train.py
```

验证使用 COCO 真值人框；训练默认读取已有断点。仓库内带有已导出的 QONNX 和参考输入输出，可用于硬件回归。

## 报告

在 report/ 目录依次运行 `xelatex main.tex`、`biber main`，再运行两次 `xelatex main.tex` 生成含校徽、目录和参考文献的 PDF。当前整板资源及时序以 [Vivado 报告](hardware/reports/) 为准。

