# PoseDetection

面向 AUP-ZU3 的单人全身姿态训练基线。Windows 侧用 Brevitas 训练并验证 QONNX；Linux 侧接手硬件映射。每个 COCO 人体标注框产生一个训练样本，输出通道采用 COCO 原有的 17 点顺序。实际视频推理需要提供一个人体区域。

## 准备 COCO 2017

从 [COCO 官方下载页](https://cocodataset.org/#download) 取 **2017 Train images、2017 Val images、2017 Train/Val annotations**。三个压缩包解压到同一个外部数据目录。示例布局如下；旧项目采用的 `images/train2017` 和 `images/val2017` 也支持。

```text
COCO/
  train2017/*.jpg
  val2017/*.jpg
  annotations/person_keypoints_train2017.json
  annotations/person_keypoints_val2017.json
```

## Windows 训练与导出

本机已验证的解释器为 `E:/Software/Anaconda/envs/torch_env/python.exe`，PyTorch 2.9.1+cu128。使用独立环境时先安装适配显卡的 PyTorch，再安装依赖。示例中的 COCO 路径需改成本机实际目录。

```powershell
conda activate torch_env
python -m pip install -r requirements.txt
python train.py
python export_qonnx.py
```

编辑 `config.yaml` 的 `coco_root` 后，可在 IDE 直接运行两个脚本。相对路径均以配置文件所在目录为基准。训练与导出共享 `checkpoint`。训练前想先验证导出流程时，设 `export.mode: smoke` 并运行导出脚本；正式导出时改回 `checkpoint`。

训练按验证集的人体框内标注关节热力图 MSE 保存最佳权重。该指标用于跟踪训练，COCO OKS AP 需另行评估。导出在固定测试输入上运行 PyTorch 和 QONNX，数值比对通过后写入 `input.npy` 与 `expected_heatmaps.npy`。将它们连同 `pose_qonnx.onnx` 交给 Linux 的 FINN。输入为 NCHW float32，RGB 像素除以 128 再减 1；输出为 NCHW 17×40×32 原始得分。

## 配置模型

在 `config.yaml` 中修改 `model`，训练和导出会选择同一模型，默认权重与输出路径按模型名分目录。

| model | 原项目结构 | 解码头 |
|---|---|---|
| lightpose（默认） | LightPose，0.5 倍宽度，16 个倒残差块 | 128 通道，逐通道转置卷积 ×3 |
| repghost | RepghostPose，0.5 倍宽度，保留多分支、SE 和残差 | 同上 |
| shufflenet | ShufflePose，ShuffleNetV2 1.0 倍宽度，保留分支、拼接和 channel shuffle | 同上 |
| lightpose_compact | 此前的 32 通道窄头实验模型 | 最近邻放大 + 深度可分离卷积 |

前三项的原始浮点网络与共享层位于 `models/`。训练/导出工厂使用 Brevitas 对普通卷积及转置卷积的权重和输入做伪量化。原工程 IAO 的 freeze、整数推理、硬编码 CUDA 和 torchstat 调试依赖均未引入。当前入口使用训练态 RepGhost 拓扑；浮点分支融合如需使用，应在量化前单独验证。

源工程默认浮点模型与迁移版本在相同参数和 256×192 输入下已逐元素核对。当前 COCO 流程用 160×128 输入输出 17×40×32；实际精度与 FINN 硬件分区需分别验证。旧窄头模型的权重可用 lightpose_compact 并将 checkpoint 指向旧文件。

![窄头实验模型 lightpose_compact 架构](pose_architecture.svg)
