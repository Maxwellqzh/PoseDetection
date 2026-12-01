# PoseDetection 项目交接 · 2026-11-23

## 项目目标与当前进度

用户已选定 **AUP-ZU3**，要在独立工程中实现完整人体骨架估计，并在板上处理器运行姿态场景算法。当前方案以单人二维 COCO 17 关键点为起点，PL 加速量化 CNN，PS 解码热力图、映射回原图并识别动作。单人固定取景或输入已裁好的人体区域是第一版的设计假设。具体动作、摄像头、训练数据、精度和帧率目标尚未选定。

Windows 已有可运行的 COCO 人体框数据读取、Brevitas QAT 和 QONNX 导出入口，命令见 [README.md](README.md)。已用临时 COCO 格式样本跑通训练、验证、权重重载与导出，Windows 的固定输入热力图数值比对通过。真实 COCO 训练、FINN 硬件分区、bitstream 和板上验证仍待完成。旧 LeNet 和 iPose3 均在本工程目录之外。

课程要求使用开发板上的处理器与可编程逻辑，硬件模块通过 AXI 等总线集成。截止时间为 12 月 14 日 12:59。交付软硬件设计文件、汇报 PPT、设计文档与报告，文档注明分工，演示视频可选。

## Ubuntu 里的现有环境

- 用户截图显示 FINN 源码在家目录下的 `projects/finn`，含 `run-docker.sh`、`custom_hls` 和 LeNet 构建产物。以实际目录大小写为准。
- 镜像标签为 `xilinx/finn:v0.10.1-dirty.xrt_202220.2.14.354_22.04-amd64-xrt`，容器名为 `finn_dev_maxwellqin`。截图时状态为 `Exited (255)`。旧项目报告记录宿主机 Ubuntu 24.04、Vivado/Vitis HLS 2022.2。当前工具可见性和具体 Git 提交尚未验证。Windows 本机的 2020.2 是另一套安装。
- 官方 v0.10.1 的板卡表中没有 AUP-ZU3。FINN v1.0.0-alpha 加入了相应的 ZynqBuild 流程，官方推荐 Vivado/Vitis 2024.2，板级标识为 **`AUP-ZU3_8GB`**。课程板可能是 4 GB 或 8 GB，尚未核实。8 GB 板优先采用官方整板流程；4 GB 板先核对实际 DDR 预设、课程板级工程和配套 PYNQ 镜像，再决定整板配置或集成 FINN 生成的 AXI-Stream IP。旧 LeNet 的 `Pynq-Z1` 配置不可沿用。

进入 Linux 后先在终端做只读盘点，记录结果。若 `cd` 失败，用文件管理器中实际的 FINN 路径重试。

```bash
cd ~/projects/finn
git describe --tags --always --dirty
git status --short
git rev-parse HEAD
docker ps -a --filter name=finn_dev_maxwellqin
docker inspect --format '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}' finn_dev_maxwellqin
df -h .
```

需要检查旧环境时可运行以下命令。如果启动后又退出，用 `docker logs --tail 60 finn_dev_maxwellqin` 读取原因。不要把一次旧退出码视为必须重装的依据。

```bash
docker start finn_dev_maxwellqin
docker exec finn_dev_maxwellqin bash -lc '
python -c "import brevitas, qonnx, finn.builder.build_dataflow as b; print(b.__file__)"
command -v vivado
command -v vitis_hls
'
```

若需要新工具链，使用独立的 FINN 源码目录和构建目录，保留旧仓库本地修改。若实验室已经有配套构建机，优先核实其中的提交、板卡配置和器件支持。板卡尚未到手时，模型定义、导出和软件验证仍可继续。

## 网络候选与硬件预算

AUP-ZU3 使用 XCZU3EG，约 70,560 LUT、141,120 FF、216 块 36 Kb BRAM、360 DSP。iPose3 报告表 6-1 的视频版加速器单独占用 67,615 LUT、119,343 FF、254.5 BRAM、318 DSP。报告中的 411.6 FPS 对应另一套高并行度图片配置。自研网络需要按 ZU3 的真实综合与布局布线结果评估。

通过 config.yaml 的 model 选择 lightpose、repghost、shufflenet 三种完整姿态模型。默认使用 LightPose 原宽度解码头。此前 32 通道窄头叫 lightpose_compact。三项均保留原始三级逐通道转置卷积，已在 Windows 验证 PyTorch 与 QONNX。Linux 端优先检查分组 ConvTranspose、RepGhost 的 SE 与分支加法、ShuffleNet 的 Split/Concat/Transpose 能否进入 FINN 硬件分区。见 [README.md](README.md)。

## 接手后的工作顺序

1. **准备独立工程。** 在 PoseDetection 中维护模型、数据处理、训练、QONNX 导出、FINN 构建和板端运行脚本。Notebook 可用于查看图和中间结果，正式流程应能从命令行复现。统一 17 个关节的顺序、输入像素范围、热力图布局和裁剪坐标逆变换。旧 Notebook 的分类步骤 `InsertTopK(k=1)` 和 `InferLabelSelectLayer()` 不适用于这个输出。
2. **先做最小可验证结果。** 用随机权重导出基线，保存一张固定输入及其量化参考热力图。核对 PyTorch 与 QONNX 的输出维度、数值和每关节峰值；在 FINN 转换后确认骨干及末层卷积进入硬件分区，并在仿真中对齐输出。区分 NCHW、NHWC 和 DMA 打包布局。
3. **并行验证板级通路。** 核实 4/8 GB 版本并选定对应镜像和配置。先用小 CNN 跑通一次实际的 PS → DMA → PL → DMA → PS，留存参考输入、板上输出和工具版本。取得 bitstream 只代表构建成功，完成板上比对后再记录通路通过。
4. **训练和选型。** 先建立浮点基线，再用 Brevitas 量化感知训练。以可见关节生成热力图标签，屏蔽无标注关节。对照同一验证集报告定位精度，单独观察手腕、脚踝与遮挡情况。准确度不足时区分感受野、输入分辨率和量化误差。
5. **实现与验收。** 对比各层资源、周期、FIFO 和权重存储，再调 PE/SIMD、通道数和精度。留存布局布线后时序、LUT/FF/BRAM/DSP、含 DMA 的延迟及端到端帧率。先在板上复现一张图的 17 点骨架，再跑连续视频及动作逻辑。

## 参考资料位置

Windows 下的绝对路径用于寻找原件。Linux 共享目录是否配置尚未确认。

- iPose3 报告：`E:/University/Bachelor/大三下/24_creat/Posnet/iPose3/11+iPose3+CICC3042.pdf`。旧 HLS 源码在同目录下的 `iPose3/IPs/IPs/hls_loop_LP/Posenet_src_LP/`。
- 旧 LeNet 工程：`E:/University/Master/First_Year/HLS/Final/FINN_LeNet/`，编译流程见 `notebooks/lenet_end2end_example.ipynb`。它使用的分类头和旧板级配置仅供辨识。
- [AUP-ZU3 硬件与内存版本](https://xilinx.github.io/AUP-ZU3/overview.html) · [AUP-ZU3 的 PYNQ 工程](https://github.com/Xilinx/AUP-ZU3)
- [FINN v1.0.0-alpha 发布说明](https://github.com/Xilinx/finn/discussions/1689) · [板卡及工具链支持公告](https://github.com/Xilinx/finn/discussions/1663) · [v0.10.1 板卡映射](https://github.com/Xilinx/finn/blob/v0.10.1/src/finn/util/basic.py)
