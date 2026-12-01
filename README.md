# LightPose-SimCC
AUP-ZU3 单人姿态估计。当前训练配置为 256×192、单尺度 k=1、W8A8。Windows 和 Linux 在仓库根目录运行以下命令。
```shell
python -m pip install -r src/requirements.txt
python src/val.py
python src/export_qonnx.py
python -u src/train.py
```
训练前按本机 CUDA 环境安装对应的 PyTorch。训练参数由 src/config.yaml 管理。COCO 2017 图像和标注在各机器的 zip/ 下单独准备。仓库提供 pose.pt 供验证和导出，当前版本也同步断点 training_state.pt 与已导出的 QONNX；其他历史实验保存在本机 runs/。复用同一输出目录训练前请备份要保留的权重。硬件实验见 [部署报告](src/docs/FPGA_DEPLOYMENT_REPORT.md)。


当前三段计算核心、OV5640 整板构建、PYNQ 部署文件及手机预览见 [Linux 板端工程](src/linux/README.md)。
