# 推理 Quickstart —— client_xtrainer_dual.py

XTrainer(Dobot Nova 双臂)openpi 策略推理客户端的运行指南。

本脚本负责：读三路 RealSense 相机 + 通过 ZMQ 读写从臂 → 组装观测 → 调用远程
openpi 策略服务端 → 把返回的动作块逐帧下发给真机（走 ServoJ，关节空间）。

---

## 一、前置条件

- **conda 环境：`x_trainer`**（Python 3.10）。所有命令都在该环境下执行。
- 依赖：`numpy` `opencv-python` `tyro` `pyrealsense2` `websockets` `msgpack` `dm-tree`
  （`openpi_client` 已 vendored 在 `third_party/`，无需 pip 安装）。
  若报 `ModuleNotFoundError`，按缺失名 `pip install` 即可。
- 硬件：三路 RealSense 相机已接好；两根从臂已开机、处于 **TCP/IP 模式**，
  网络可达 `192.168.5.1`(左) 与 `192.168.5.2`(右)。

---

## 二、运行步骤

需要 **两个终端**，都先激活环境：

```bash
conda activate x_trainer
cd /home/iml/guisen/dobot_xtrainer/dobot_xtrainer-master
```

### 终端 1 —— 启动从臂服务端（长驻，别关）

```bash
python experiments/launch_nodes.py
```

- 它会连两根从臂并上使能（真机会通电，**启动前确认工作区无人无障碍**）。
- 看到 `Starting robot server on port 6001` 说明就绪，正在等客户端连接。
- 从臂 IP（`192.168.5.1`/`192.168.5.2`）和端口 `6001` **写死在 `launch_nodes.py`**，
  不来自 `dobot_settings.ini`。要改需直接改该文件或传 `--robot_port`。

### 终端 2 —— 启动推理客户端

```bash
python experiments/client_xtrainer_dual.py
```

正常输出顺序：相机初始化 → `robot init success` → `reset to start pose done`
→ `policy server connected` → `The robot begins to perform tasks autonomously`
→ 逐 Step 打印 `action_chunk shape` 与 loop 耗时。

停止：在终端 2 按 `Ctrl+C`。

---

## 三、服务器配置注意事项（重点）

客户端连接的是**远程 openpi 策略服务端**（websocket），通过 `--host` / `--port` 配置。
以下几点是实际踩过的坑，务必注意：

### 1. host 用 http(s):// 即可，脚本会自动改写为 ws(s)://

`Args.host` 默认：

```
https://member.aicloud.szu.edu.cn:11443/inf-app/a20575769530593280343986/
```

脚本内的 `to_ws()` 会把 `https://` → `wss://`、`http://` → `ws://`。
**不要手动写成 `ws://` 再带 `https`**，否则底层会拼成畸形的 `ws://https://...`。

### 2. 地址结尾的斜杠 `/` 不能少

该网关（`inf-app` 反向代理）对**不带结尾斜杠**的路径会返回 **HTTP 301 重定向**，
而 websocket 握手不跟随重定向，会直接报：

```
websockets.exceptions.InvalidStatus: server rejected WebSocket connection: HTTP 301
```

默认 host 已带结尾 `/`。自定义 host 时**记得补上结尾斜杠**。

### 3. host 已含端口时，port 留 None

默认地址里已带端口 `:11443`，此时 `--port` 必须为 `None`（默认即是）。
若再传 `--port 8000`，会被拼到 URL 尾部变成重复端口，导致连接失败。
只有当 host 不带端口时（如本地 `127.0.0.1`）才需要单独指定 `--port`。

### 4. 连本地服务端的写法

```bash
python experiments/client_xtrainer_dual.py --host 127.0.0.1 --port 8000
```

（本地 host 不带协议头也不带端口，此时用 `--port` 指定。）

### 5. 鉴权

如服务端需要鉴权，传 `--api-key <KEY>`；否则留空。

---

## 四、常用参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--host` | 远程 wss 地址 | 策略服务端地址，见上文注意事项 |
| `--port` | `None` | host 已带端口时保持 None |
| `--api-key` | `None` | 服务端鉴权（可选） |
| `--prompt` | 装配任务文本 | 任务指令，需与训练时一致 |
| `--robot-port` | `6001` | 连 launch_nodes 的 ZMQ 端口 |
| `--state-mode` | `joint` | `joint`=关节闭环；`eef`=末端位姿（**action 下发仅支持关节**，eef 会抛错） |
| `--exe-chunk` | `50` | 每个动作块只执行前 N 帧（0=整块） |
| `--control-hz` | `30.0` | 下发控制频率 |
| `--num-steps` | `9000` | 最大推理步数 |
| `--confirm-large-delta` | `True` | 首帧关节增量 >10° 时终端确认 |
| `--left-z-min` | `30.0` | 左臂末端工作空间 Z 下限(mm)，见下文 |
| `--right-z-min` | `30.0` | 右臂末端工作空间 Z 下限(mm) |

### 关于工作空间 Z 下限（安全限位）

`check_safety` 会检查末端 XYZ 是否越界，触发时**亮红灯停机并抛异常**，日志形如：

```
[Warn]: XYZ out of safe workspace! [ ... ]
```

打印的是 12 维位姿：左臂 `[x,y,z,rx,ry,rz]` + 右臂 `[x,y,z,rx,ry,rz]`，
其中左臂 z 是第 3 个值、右臂 z 是第 9 个值。若因末端贴近台面被拦，可放宽对应下限：

```bash
# 只放宽右臂
python experiments/client_xtrainer_dual.py --right-z-min 25

# 左右都放宽
python experiments/client_xtrainer_dual.py --left-z-min 25 --right-z-min 25
```

> ⚠️ Z 下限是防止末端扎到工作台的保护。**不要设得低于实际安全高度**，否则真机可能撞台面。
> 该参数仅影响本推理脚本，不改动采集/其他脚本。

---

## 五、常见问题排查

| 现象 | 原因 / 处理 |
| --- | --- |
| `InvalidStatus: HTTP 301` | host 结尾少斜杠 `/`，见「服务器配置注意事项 2」 |
| URL 变成 `ws://https://...` | 手动写错协议头，交给 `to_ws()` 处理即可，见注意事项 1 |
| `Still waiting for server...` 一直刷 | 服务端未就绪 / 地址端口错 / 网络不通 |
| `RuntimeError: Camera frames not ready yet` | 相机线程未取到帧；检查三路 RealSense 连接与 ini 里的序列号 |
| `ModuleNotFoundError: websockets`(或 msgpack/tree) | 在 `x_trainer` 里 `pip install` 对应包 |
| `Safety protection triggered` | 关节 J3/J4 或末端 XYZ 越界；确认摆位，必要时按上文调 Z 下限 |
| `qt.qpa.plugin ... xcb` | 无头环境的 cv2 显示问题；本脚本已移除所有 GUI 显示，不应再出现 |
