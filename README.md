# RGB / RGB-D 手部遥操作

这个项目使用 RGB、RGB-D 或混合输入驱动兆威灵巧手，也可以同时驱动 SO-ARM101。所有模式统一使用一个入口：

```bash
bash scripts/run_teleop.sh --camera <rgb|rgbd|hybrid> --control <hand|hand-arm>
```

## 五种模式速查

| 模式 | 命令 | 相机数据 | 控制对象 | 默认端口 | 默认 session |
|---|---|---|---|---:|---|
| RGB 纯手 | `--camera rgb --control hand` | 浏览器 RGB | 兆威手 | 8080 | `rgb_hand` |
| RGB 手 + 手臂 | `--camera rgb --control hand-arm` | 浏览器 RGB | 兆威手 + SO-ARM101 | 8080 | `rgb_hand_arm` |
| RGB-D 纯手 | `--camera rgbd --control hand` | RealSense RGB-D | 兆威手 | 8081 | `rgbd_hand` |
| RGB-D 手 + 手臂 | `--camera rgbd --control hand-arm` | RealSense RGB-D | 兆威手 + SO-ARM101 | 8081 | `rgbd_hand_arm` |
| 混合手 + 手臂 | `--camera hybrid --control hand-arm` | 手腕 RGB-D，手部 RGB | 兆威手 + SO-ARM101 | 8082 | `hybrid_hand_arm` |

默认 `--stage all` 会在服务器上同时启动 camera gateway 和 Isaac Lab 仿真。按 Ctrl+C 会一起停止。

## 1. 安装

### 服务器

```bash
cd /path/to/retar
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab

python -m pip install -e ./dex-retargeting
python -m pip install -r remote_camera_teleop/requirements.txt
```

如果 RealSense 直接插在服务器，还需要：

```bash
python -m pip install -r remote_camera_teleop/requirements-realsense.txt
```

SO-ARM101 官方 URDF/STL 已位于 `third_party/so_arm101`。需要重新拉取固定版本时运行：

```bash
bash scripts/fetch_soarm101_assets.sh
```

### 插有 RealSense 的本地电脑

```bash
python -m pip install -r remote_camera_teleop/requirements-realsense-client.txt
```

## 2. RGB 纯手

服务器运行：

```bash
bash scripts/run_teleop.sh --camera rgb --control hand
```

浏览器打开：

```text
http://127.0.0.1:8080/?session=rgb_hand
```

点击 **Start** 并允许摄像头权限。数据流为：

```text
浏览器 RGB
  -> MediaPipe RGB 21 点
  -> dex-retargeting + 手指防抖
  -> 兆威手
```

如果浏览器在另一台电脑，先建立隧道：

```bash
ssh -L 8080:127.0.0.1:8080 user@server
```

再在本地浏览器打开上面的地址。

## 3. RGB 手 + 手臂

服务器运行：

```bash
bash scripts/run_teleop.sh --camera rgb --control hand-arm
```

浏览器打开并点击 **Start**：

```text
http://127.0.0.1:8080/?session=rgb_hand_arm
```

同一帧 RGB 同时控制：

- 兆威手：MediaPipe RGB 21 点经过 retargeting 和防抖。
- SO-ARM101：手腕二维位置控制左右/上下，手掌在画面中的大小估算前后距离。
- 短暂丢失检测时保持最后目标，不突然回零。
- 单目 RGB 没有真实深度，因此机械臂前后位置是估算值。

## 4. RGB-D 纯手

推荐把 RealSense 插在本地电脑，服务器只运行推理和 Isaac Lab。

### 服务器

```bash
bash scripts/run_teleop.sh --camera rgbd --control hand
```

默认表示 `--rgbd-source remote`，gateway 等待远程 RealSense sender。

如果本地电脑与服务器不同，先在本地电脑建立 SSH 隧道：

```bash
ssh -L 8081:127.0.0.1:8081 user@server
```

### RealSense 电脑

在项目目录运行同一个统一命令，只把 stage 改成 client：

```bash
bash scripts/run_teleop.sh \
  --camera rgbd \
  --control hand \
  --stage client
```

预览页面：

```text
http://127.0.0.1:8081/?session=rgbd_hand
```

这里不要点击 **Start**；RGB-D sender 已占用该 session。

RGB-D 模式会把 depth 对齐到 color，用深度反投影得到米制 3D 手部点。只有 `input.landmarks=realsense_depth` 时才更新控制；有效深度不足时保持最后目标，不会静默退回 RGB 控制。

## 5. RGB-D 手 + 手臂

### 服务器

```bash
bash scripts/run_teleop.sh --camera rgbd --control hand-arm
```

### RealSense 电脑

```bash
bash scripts/run_teleop.sh \
  --camera rgbd \
  --control hand-arm \
  --stage client
```

预览页面：

```text
http://127.0.0.1:8081/?session=rgbd_hand_arm
```

RGB-D 3D 手部点驱动兆威手；手腕目标同时交给 SO-ARM101 的 Differential IK。SO-ARM101 使用 `shoulder_pan` 到 `wrist_roll` 五个关节，原机械夹爪不参与 IK。

## 6. 混合：手腕 RGB-D，手部 RGB

这个模式使用同一台 RealSense 的对齐 color/depth 帧，但把控制来源拆开：

- SO-ARM101 手腕：只采样 MediaPipe wrist 点对应的深度并反投影为米制 3D 坐标。
- 兆威手：继续使用 color 图像得到的 MediaPipe world landmarks 做 retargeting 和手指防抖。
- 手腕深度无效时整帧不更新仿真目标，保持上一安全目标；不会退回 RGB 距离估算。

### 服务器

```bash
bash scripts/run_teleop.sh --camera hybrid --control hand-arm
```

### RealSense 电脑

```bash
bash scripts/run_teleop.sh \
  --camera hybrid \
  --control hand-arm \
  --stage client
```

预览页面：

```text
http://127.0.0.1:8082/?session=hybrid_hand_arm
```

`hybrid` 只适用于 `--control hand-arm`；纯手模式没有单独的手腕控制目标，应使用 `--camera rgb --control hand`。

## 7. RealSense 直接插在服务器

RGB-D 和混合模式可以使用这个选项。以混合模式为例：

```bash
bash scripts/run_teleop.sh \
  --camera hybrid \
  --control hand-arm \
  --rgbd-source server
```

多台 RealSense 时指定序列号：

```bash
bash scripts/run_teleop.sh \
  --camera hybrid \
  --control hand-arm \
  --rgbd-source server \
  --serial YOUR_SERIAL
```

这种模式不需要 `--stage client`。混合模式预览地址是 `http://127.0.0.1:8082/`。

## 8. stage 与显示方式

### stage

| 参数 | 行为 |
|---|---|
| `--stage all` | 同时启动 gateway 和仿真，默认值 |
| `--stage gateway` | 只启动相机处理与 `/latest` API |
| `--stage sim` | 只启动 Isaac Lab，连接已经运行的 gateway |
| `--stage client` | 只运行远程 RealSense sender，仅 RGB-D 或混合模式 |

分开启动的例子：

```bash
# 终端 1
bash scripts/run_teleop.sh \
  --camera rgb \
  --control hand-arm \
  --stage gateway

# 终端 2
bash scripts/run_teleop.sh \
  --camera rgb \
  --control hand-arm \
  --stage sim
```

### 显示

```bash
# xpra，默认
bash scripts/run_teleop.sh --camera rgb --control hand --display xpra

# WebRTC livestream
bash scripts/run_teleop.sh --camera rgb --control hand --display livestream

# 完全无头
bash scripts/run_teleop.sh --camera rgb --control hand --display headless
```

xpra 默认使用 `DISPLAY=:101`，可通过 `--display-number 102` 修改。

## 9. 常用参数

```text
--port PORT                 覆盖默认端口
--session NAME              覆盖默认 session
--hand right|left           选择左右兆威手；手+臂目前只支持 right
--device cuda:0|cpu         Isaac Lab 设备
--dry-run-seconds N         运行 N 秒后退出，用于测试
--serial SERIAL             RealSense 序列号
--width/--height/--fps      RealSense 分辨率和帧率
--no-preview                不生成预览图
--print-only                只打印实际子命令，不运行
```

查看全部参数：

```bash
bash scripts/run_teleop.sh --help
```

向 Isaac Lab 透传额外参数时重复使用 `--sim-arg`：

```bash
bash scripts/run_teleop.sh \
  --camera rgb \
  --control hand-arm \
  --sim-arg=--hand-offset \
  --sim-arg=0.0 \
  --sim-arg=0.0 \
  --sim-arg=0.03
```

## 10. 手指稳定参数

所有五种模式使用同一套稳定逻辑：

- 5 帧中值滤波，去除单帧关键点尖峰。
- 0.025 rad 死区，抑制静止时的小幅乱动。
- 0.08 rad 单帧最大变化。
- 低通滤波。
- 仿真只发送位置目标，不逐帧覆写关节状态。

可调参数：

```text
--finger-median-window
--finger-deadband-rad
--finger-max-step-rad
--finger-filter-alpha
--finger-curl-open-ratio
--finger-curl-closed-ratio
--finger-curl-gamma
```

## 11. 状态检查

```bash
curl http://127.0.0.1:8080/health
curl "http://127.0.0.1:8080/latest?session=rgb_hand_arm"
```

重点字段：

- `input.control_mode`：`rgb_only`、`rgbd_only` 或 `hybrid_wrist_rgbd_hand_rgb`
- `input.source`：`browser_rgb`、`realsense_rgbd` 或 `remote_realsense_rgbd`
- `input.landmarks`：`mediapipe_world` 或 `realsense_depth`
- `input.wrist`：混合模式中为 `realsense_depth` 或 `depth_unavailable`
- `qpos_by_name`：按关节名组织的兆威手目标
- `wrist.target_pos`：SO-ARM101 末端目标

## 12. 兆威手模型说明

`zwhand_b06_*` URDF 存在链式 mimic joint。当前配置使用 `ignore_mimic_joint: true` 并直接优化全部 16 个关节，以避免 dex-retargeting 的 mimic adaptor 处理链式 mimic 时产生错误。真正写入 Isaac Lab 时始终按关节名映射，不依赖数组顺序。
