# PS 板端软件

将仓库里的 hardware/deploy 复制到板上 PoseDetection/hardware，将 ps/algorithm 复制到 PoseDetection/algorithm，两个目录并列。在板上运行：

```bash
cd /home/xilinx/jupyter_notebooks/PoseDetection
sudo bash algorithm/start_phone.sh
```

camera.py 和 camera_config.py 控制 OV5640 及 DMA。preprocess.py 处理旋转、裁剪、缩放与输入量化。capture_pose.py 调度 PL 推理并解码 SimCC，monitor.py 绘制通过阈值过滤的关键点和骨架。手机页面在 algorithm/web，Windows 转发脚本在 windows/。预览服务在板端监听 127.0.0.1:18765，电脑通过 SSH 转发访问。

自动选框、背景差分和后续时序分析属于 PS 侧规划功能。当前竖屏流程对整张图缩放，横屏模式支持指定固定框。legacy/pose_photo.py 使用旧版共享引擎的接口，仅用于历史部署包。

## 双模式服务

**板载摄像头**沿用原三级跨帧流水，将标注画面发给手机。**手机摄像头**在后台采集，页面只显示已完成推理的画面。浏览器保留送检时的整帧，从中截取 3:4 选区，缩为 192×256 后发送 JPEG。板端解码为 RGB，经 INT8 编码调用同一位流的三级计算，返回 17 个点及分数。页面核对会话、帧号和选区后同步更新原图、骨架与分数。等待期间保留上一张结果。拖动选框或用滑块调整大小时会清除旧骨架，丢弃旧选区的返回结果。每部手机最多发起一个在途推理请求。本模式逐帧运行前端、主干和坐标头，独立于板载模式的跨帧吞吐。

模式是整板共享的。切换时结束原采集或推理实例，重新载入位流，更新会话编号；旧会话的上传会被拒绝。HTTP 接口为 `GET /api/state`、`POST /api/mode`、`POST /api/frame` 和 `GET /frame.jpg`。写请求由同源页面发起，服务用于受信任的局域网。第三方依赖为板端 PYNQ、NumPy、OpenCV、Pillow。

### Windows 双击启动（板子直连电脑，手机连接电脑所在 Wi-Fi）

先在板端运行上面的 `start_phone.sh`，再双击 `windows/Start-LightPose.cmd`。电脑使用 Windows OpenSSH、Python 3、cryptography 42 或更高版本和 pywin32。脚本优先使用本机的 `E:\Software\Anaconda\python.exe`，否则使用 PATH 中的 Python。首次启动会请求管理员权限，为该 Python 程序放行无线网卡的本地子网 TCP 8443。

如果本机 8080 已转发到 LightPose，保持原 SSH 窗口打开。否则脚本会通过 SSH 连接 `xilinx@192.168.3.1`，按提示输入板端密码，自动将本机 18080 转到板端回环地址的 18765。手机浏览器打开窗口打印的 HTTPS 网址，选择“手机摄像头”并允许相机权限。按 Ctrl+C 停止服务及本次新建的转发。

首次使用时，将 `%LOCALAPPDATA%\LightPose\LightPose-Windows-CA.cer` 传到手机并信任，核对窗口显示的 SHA-256 指纹。此后电脑 IP 变化会自动用同一 CA 签发新的服务证书。签名密钥由当前 Windows 用户的 DPAPI 保护。只向手机传输公开的 .cer 文件。

如需沿用手机原先信任的 CA，可将其已签发且含当前电脑 Wi-Fi IP 的 PEM 服务证书和配套私钥以 `pose.crt` 和 `pose.key` 放在上述目录，重启脚本后优先使用。旧的 `LightPose-Phone.ps1` 仅用于虚拟机转发。

### 手机直连（板子有线接路由器）

给板子分配固定局域网地址。准备手机信任的 TLS 证书，其 SAN 包含手机访问时使用的板卡 IP 或域名。可在开发电脑用 mkcert 签发，例如将下列 IP 换成板卡的实际地址：

```sh
mkcert -cert-file pose.crt -key-file pose.key 192.168.1.50
mkcert -CAROOT
```

手机安装并信任该 CA 目录中的 `rootCA.pem`（iOS 还需在证书信任设置中启用完全信任）。只把服务证书 pose.crt 和服务私钥 pose.key 复制到板上 /etc/lightpose/，私钥限服务账号读取。CA 私钥留在签发端。在板端运行：

```sh
cd /home/xilinx/jupyter_notebooks/PoseDetection
sudo bash algorithm/start_phone.sh --bind 0.0.0.0 --port 8443 \
  --cert /etc/lightpose/pose.crt --key /etc/lightpose/pose.key
```

手机连同一局域网，打开 `https://板卡地址:8443/`，选择手机摄像头并允许相机权限。可加 `--headless` 在无显示器时运行。保留已有电脑转发时，默认回环 HTTP 可继续查看板载画面；手机取景需要可信 HTTPS 入口。板端无需安装训练环境。

### 开机启动

证书和程序就位后，在板上的项目目录执行以下命令。服务默认无桌面输出，手机可随时切换输入；需要本机桌面预览时可手动运行上一节命令。

```sh
sudo install -m 644 algorithm/lightpose.service /etc/systemd/system/lightpose.service
sudo systemctl daemon-reload
sudo systemctl enable --now lightpose.service
sudo journalctl -u lightpose.service -n 50
```
