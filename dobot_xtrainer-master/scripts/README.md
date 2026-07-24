# scripts 脚本说明

本目录存放遥操作数据采集流程中用到的**辅助脚本**与**公共工具模块**。
带编号（`1_` ~ `6_`）的脚本大致按使用先后顺序排列。

> 运行约定：所有脚本均从**项目根目录**执行，例如
> `python scripts/1_find_port.py`
> （各脚本已在开头把项目根目录加入 `sys.path`，可直接 import `dobot_control` / `scripts`。）

---

## 一、可执行脚本

### 1_find_port.py —— 识别并写入串口号
自动扫描串口，逐个尝试波特率，识别出**左右主手**和**左右夹爪**分别对应哪个串口，
并把结果写回 `scripts/dobot_config/dobot_settings.ini`。
- 前置：接好主手、夹爪的 USB。
- 需要至少检测到 4 个串口，否则报错。
```bash
python scripts/1_find_port.py
```

### 2_get_offset.py —— 主手关节 offset 标定
读取主手当前各关节角，与 ini 里配置的 `start_joints` 对比，
用于计算/校准 `joint_offsets`（把主手摆到标准起始姿态时运行）。
```bash
python scripts/2_get_offset.py
```

### 3_just_buttonA.py —— 主手力矩开关工具
只连主手（不连从手/相机/server），用按键控制主手力矩，
方便**开机前手动把主手摆到与从手初始姿态一致**。
- 短按 Button A：主手 锁定 ⇄ 解锁（解锁=力矩关，可自由拖动）。
- 长按 Button A：切换 servo 标志（此工具里主要用短按）。
- Ctrl+C 退出（按键线程已设 daemon，一次即可）。
```bash
python scripts/3_just_buttonA.py
```
⚠️ 解锁前先握稳主手，力矩归零瞬间会因重力下坠。

### 5_camera_read.py —— 相机预览/测试
读取 3 台 RealSense 相机并显示画面，用于确认相机连接、编号（top/left/right）是否正确。
```bash
python scripts/5_camera_read.py
```

### 6_dataset_count.py —— 统计轨迹最大帧数
遍历某个数据集下 `collect_data/` 里所有轨迹，统计其中**最长一条的帧数**（`max_step`）。
常用于后续转 hdf5 时确定对齐长度。
```bash
python scripts/6_dataset_count.py --dataset_name plug_and_unplug_task
```

### script_collect2train.py —— 原始数据转训练数据(hdf5)
把 `collect_data/{时间戳}/`（pkl + 三路 jpg）转换为训练用的 **hdf5**（`train_data/`），
并可生成对照视频（`output_videos/`）。是采集 → 训练之间的数据打包步骤。
```bash
python scripts/script_collect2train.py
```
> 注：`4_collect2train_data.py` 为早期/未完成版本，实际转换以 `script_collect2train.py` 为准。

---

## 二、回放脚本（本项目新增）

### replay_video.py —— 离线视频回放（不驱动机械臂）
把一条轨迹的 top/left/right 三路图像横向拼成一个 `1920×480` 视频。
```bash
# 默认轨迹目录，输出到 该目录/replay.mp4
python scripts/replay_video.py

# 指定目录 + 边生成边预览(ESC 退出)
python scripts/replay_video.py <轨迹目录> --show

# 自定义输出与帧率
python scripts/replay_video.py <轨迹目录> --out /tmp/a.mp4 --fps 25
```
- `--fps` 默认 25，对应采集频率约 25Hz。
- 缺帧用黑底红字占位，不会中断。

### batch_replay_video.py —— 批量生成回放视频
对多条轨迹批量调用 `replay_video.py` 的拼接逻辑，一次生成所有视频。
```bash
# 处理 collect_data 下最新的 101 条（默认）
python scripts/batch_replay_video.py

# 指定数量 / 指定目录列表
python scripts/batch_replay_video.py --latest 50
python scripts/batch_replay_video.py --dirs /path/traj1 /path/traj2

# 统一输出到某个目录（默认每条视频放在对应轨迹目录下）
python scripts/batch_replay_video.py --out_root /path/to/output_videos

# 边生成边预览 (ESC 跳过预览)
python scripts/batch_replay_video.py --show
```
- `--fps` 默认 25。
- 失败的单条会跳过并继续，最终打印汇总。

### replay_robot.py —— 真机原样重放（会驱动机械臂）
读每帧 pkl 的 `control`(14维 action)，用与采集相同的通道
`env.step(action,[1,1])` 按频率下发到真机。
```bash
# 终端 A：先起 robot server
python experiments/launch_nodes.py

# 终端 B：重放（默认需输入 yes 确认）
python scripts/replay_robot.py
python scripts/replay_robot.py <轨迹目录> --hz 25 --yes
```
- 🔴 **会让机械臂运动**：执行前确认工作区无人、急停在手边、server 已启动。
- 首帧自动从当前姿态**缓慢插值**到轨迹起点，避免突跳。
- Ctrl+C 可随时中断，退出时关闭 ZMQ 连接。
- `--hz` 回放频率（默认 25），`--yes` 跳过确认，`--robot_port` 默认 6002。

---

## 三、公共工具模块（被其它脚本 import，不单独运行）

| 模块 | 作用 |
|------|------|
| `manipulate_utils.py` | 读 ini 配置、灯控 `set_light`、位姿初始化 `robot_pose_init`、动作安全检查 `servo_action_check` / `pose_check` / `dynamic_approach` 等 |
| `function_util.py` | 通用工具：串口扫描 `scan_port`、建目录 `mk_dir`、日志 `log_write`、精确延时 `wait_period`、存视频 `save_videos` 等 |
| `format_obs.py` | `save_frame`：把单帧 obs+action 打包成 pkl 落盘（采集时调用） |
| `__init__.py` | 包标记（空） |

---

## 四、配置文件

`scripts/dobot_config/dobot_settings.ini` 集中存放：
- `[CAMERA]`：三台相机序列号（top/left/right）
- `[HAND_LEFT] / [HAND_RIGHT]`：主手串口、波特率、joint_ids、offset、sign、夹爪配置、起始姿态
- `[GRIPPER_LEFT] / [GRIPPER_RIGHT]`：夹爪 id、串口、开合位置
- `[COMPUTER]`：sudo 口令（供 `scan_port` 提权设置串口权限用）

`1_find_port.py`、`2_get_offset.py` 会写回此文件；其余脚本从中读取配置。

---

## 五、典型使用顺序

1. `1_find_port.py`　识别串口 →
2. `2_get_offset.py`　标定主手 offset →
3. `5_camera_read.py`　确认相机 →
4. `3_just_buttonA.py`　（可选）开机前摆主手姿态 →
5. `experiments/launch_nodes.py` + `experiments/run_control.py`　正式遥操作采集 →
6. `replay_video.py` / `replay_robot.py`　回看或真机重放 →
7. `6_dataset_count.py` + `script_collect2train.py`　统计并转换为训练数据

> 更详细的图文版操作手册见 `doc/遥操作与数据采集操作手册.md`。

---

## 六、完整数据采集流程

> 涉及程序：`experiments/launch_nodes.py`（robot server）+ `experiments/run_control.py`（采集主程序）。
> 二者是**两个独立进程**，需各开一个终端。

### 重要前提：程序不会「停下来等你输入」
`run_control.py` 初始化完、打印出 `Ok, let's start` 后会进入**高速主循环持续运行**。
在你**按下主手按钮**之前，从手不跟随、也不录制——体感上像「停着等你」，
它等待的是**按键事件**（Button A / Button B），不是 `input()` 阻塞。

### 按键速查（主手按钮）
| 操作 | 按钮 | 效果 |
|------|------|------|
| 短按（<0.5s） | Button A（黄色） | 主手 锁定 ⇄ 解锁（力矩开/关，用于手动摆姿） |
| 长按（>1s） | Button A（黄色） | 从手 跟随 servo 开 / 关 |
| 按一下 | Button B | 录制 开 / 关（**必须已开 servo 才生效**） |

左右手 Button A 独立控制各自一侧，可单臂操作。

### 灯语
| 灯色 | 含义 |
|------|------|
| 灭 | 初始 / 未开始跟随 |
| 黄 | servo 已开，遥操作中，**未录制** |
| 绿 | **正在录制** |
| 红 | 出错（多为主从手偏差过大 / 动作跳变过大） |

### 分阶段步骤

**阶段 0：开机前物理准备**
- 确认 2 台 Nova 从手、2 只主手、3 台 RealSense 相机均通电、连线正常。
- 确认从手网络连通（左 `192.168.5.1` / 右 `192.168.5.2`）、已开启 TCP/IP 模式。
- 确认从手处于安全、可自由运动的位置（下一步会自动移动）。

**阶段 1：启动 robot server（终端 A）**
```bash
python experiments/launch_nodes.py
```
- 会使能两台从手、初始化夹爪（夹爪开合一次），随后阻塞等待 client。
- ⚠️ 本步**不会**让从手移动到初始姿态，仅上电使能。
- 此终端**保持开启，不要关闭**。

**阶段 2：启动采集主程序（终端 B）**
```bash
python experiments/run_control.py
```
自动依次执行：相机初始化 → 主手串口连接 → 连从手 → 固件检查 →
`robot_pose_init`（**从手自动缓慢归位到初始姿态**）→ 打印 `Ok, let's start` → 进主循环。
- 🔴 归位阶段从手会**自行运动**，人先离开工作范围。

**阶段 3：对齐主手与从手（人工，关键）**
1. 双手分别握稳左右主手（务必先握稳，解锁瞬间会因重力下坠）。
2. 短按黄色按钮（Button A）解锁主手 → 力矩关闭，可自由拖动。
3. 拖动主手，使其姿态与对应从手（初始姿态）尽量一致。
4. 对齐后继续握住即可，无需重新锁定（下一步长按会接管力矩）。

**阶段 4：开启从手跟随（servo）**
- 长按黄色按钮（Button A，>1s）开启该侧从手跟随。
- 触发瞬间执行 `dynamic_approach`：从手缓慢移到主手姿态并做偏差检查。
  - 偏差过大 → **红灯**报错：重新摆姿对齐后再长按。
  - 成功 → **黄灯亮**，进入遥操作待录制状态。

**阶段 5：遥操作 + 录制**
- 移动主手，从手实时跟随。
- 按 **Button B** 开始录制 → **绿灯**，开始落盘；每次开始录制生成一个新时间戳文件夹（= 一条轨迹）。
- 完成一条后再按 **Button B** 停止 → 回到**黄灯**。
- 重复「B 开 → 操作 → B 停」采集多条。

**阶段 6：结束**
- 长按 Button A 关闭该侧 servo（从手停止跟随）。
- Ctrl+C 退出采集程序（已做 daemon + finally 清理，一次即可干净退出）。
- 关闭 server 终端；从手按常规流程收尾。

### 一句话记忆
> 起 server → 起采集(从手自动归位) → 握主手 → 短按解锁 → 摆姿对齐 →
> 长按开跟随(黄) → Button B 录制(绿) → 再按停 → 长按关跟随 → Ctrl+C

### 数据落盘位置
```
<save_data_path>/<project_name>/collect_data/{时间戳}/
    ├── topImg/       顶部相机 jpg（0.jpg, 1.jpg, ...）
    ├── leftImg/      左相机 jpg
    ├── rightImg/     右相机 jpg
    └── observation/  每帧 obs+action 的 pkl
```
每个 `{时间戳}` 文件夹 = 一条轨迹，对应一次「Button B 开 → 关」。

### 常见坑与安全提醒
- **必须先长按开 servo（黄灯），Button B 才录得上**；未开 servo 时按 B 不保存数据。
- **解锁主手前务必先握稳**，否则力矩归零瞬间下坠。
- **红灯 = 对齐失败**，松开重新摆姿再长按。
- server 未起 / 网络不通时，采集程序会卡在 "Waiting to connect the robot..."（当前 ZMQ client 无接收超时，会一直等待）。
- 采集目录若属主为 root，会在录制建文件夹时报 `PermissionError`；用
  `sudo chown -R <用户>:<用户> <datasets目录>` 修复属主即可。


