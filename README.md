# LightPose-SimCC

AUP-ZU3 8 GB 单人姿态估计工程。网络使用 W8A8、单尺度 SimCC k=1，输入高 256、宽 192。

| 目录 | 职责 |
|---|---|
| [training](training/) | 网络定义、训练与量化、验证、检查点和 QONNX 导出 |
| [hardware](hardware/README.md) | HLS 神经网络加速器、Vivado 整板集成、构建报告及板上部署文件 |
| [ps](ps/README.md) | ARM 端摄像头控制、图像预处理、推理调度、关键点解码和手机预览 |
| [report](report/main.tex) | LaTeX 项目报告入口，历史阶段报告和图表见 [history](report/history/) |

## 训练与量化

在仓库根目录运行。训练前按本机 CUDA 环境安装 PyTorch，配置文件为 training/src/config.yaml。COCO 数据在每台机器上单独准备，默认位置为 training/zip，也可将 coco_root 指向原有数据目录。默认配置会复用已有训练状态，继续训练前请备份需要保留的检查点。

```shell
python -m pip install -r training/src/requirements.txt
python training/src/val.py
python training/src/export_qonnx.py
python -u training/src/train.py
```

## 部署与报告

上板需要 hardware/deploy 和 ps/algorithm 两部分，目录布局和启动命令见 [PS 使用说明](ps/README.md)。报告可在 report 目录用 XeLaTeX 编译 main.tex，需安装 ctex 中文宏包及对应字体。
