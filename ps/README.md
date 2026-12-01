# PS 板端软件

将仓库里的 hardware/deploy 复制到板上 PoseDetection/hardware，将 ps/algorithm 复制到 PoseDetection/algorithm，两个目录并列。在板上运行：

```bash
cd /home/xilinx/jupyter_notebooks/PoseDetection
sudo bash algorithm/start_phone.sh
```

camera.py 和 camera_config.py 控制 OV5640 及 DMA。preprocess.py 处理旋转、裁剪、缩放与输入量化。capture_pose.py 调度 PL 推理并解码 SimCC，monitor.py 绘制通过阈值过滤的关键点和骨架。手机页面在 algorithm/web，Windows 转发脚本在 windows/。预览服务在板端监听 127.0.0.1:18765，电脑通过 SSH 转发访问。

自动选框、背景差分和后续时序分析属于 PS 侧规划功能。当前竖屏流程对整张图缩放，横屏模式支持指定固定框。legacy/pose_photo.py 使用旧版共享引擎的接口，仅用于历史部署包。
