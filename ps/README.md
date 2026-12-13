# PS 板端软件

将仓库里的 hardware/deploy 复制到板上 PoseDetection/hardware，将 ps/algorithm 复制到 PoseDetection/algorithm，两个目录并列。在板上运行：

```bash
cd /home/xilinx/jupyter_notebooks/PoseDetection
sudo bash algorithm/start_phone.sh
```

camera.py 和 camera_config.py 控制 OV5640 及 DMA。preprocess.py 处理旋转、裁剪、缩放与输入量化。capture_pose.py 调度 PL 推理并解码 SimCC，monitor.py 绘制通过阈值过滤的关键点和骨架。手机页面在 algorithm/web，Windows 转发脚本在 windows/。预览服务在板端监听 127.0.0.1:18765，电脑通过 SSH 转发访问。

自动选框、背景差分和后续时序分析属于 PS 侧规划功能。当前竖屏流程对整张图缩放，横屏模式支持指定固定框。legacy/pose_photo.py 使用旧版共享引擎的接口，仅用于历史部署包。

## 双模式服务

**板载摄像头**沿用原三级跨帧流水，将标注画面发给手机。**手机摄像头**在页面上显示取景，拖动选框、用滑块调整大小；浏览器将 3:4 选区缩为 192×256 并发送 JPEG。板端解码为 RGB，经 INT8 编码调用同一位流的三级计算，返回 17 个点及分数。页面将骨架直接叠加在实时取景框内。移动或缩放选框时会清除旧骨架，丢弃旧选区的返回结果。超过一秒的结果自动隐藏。每部手机最多发起一个在途推理请求。本模式逐帧运行前端、主干和坐标头，独立于板载模式的跨帧吞吐。

模式是整板共享的。切换时结束原采集或推理实例，重新载入位流，更新会话编号；旧会话的上传会被拒绝。HTTP 接口为 `GET /api/state`、`POST /api/mode`、`POST /api/frame` 和 `GET /frame.jpg`。写请求由同源页面发起，服务用于受信任的局域网。第三方依赖为板端 PYNQ、NumPy、OpenCV、Pillow。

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
