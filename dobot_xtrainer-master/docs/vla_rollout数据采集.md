# VLA Rollout 数据采集实现计划

> 改造目标：`experiments/client_xtrainer_dual.py`（openpi 策略推理客户端）
> 产出：推理执行时把每帧 obs / action / 三路图像落盘，**格式与人工遥操作采集完全一致**，
> 并额外记录 **per-episode 成功标签**，供 `openpi-rlt` 离线 actor-critic 训练使用。

---

## 一、为什么要做：成功标签是硬需求

`openpi-rlt` 的离线 RL 奖励**完全来自 per-episode 成功标签**：`build_reward_seq` 只在
`is_terminal_chunk and episode_success` 时给最后一步置 `reward=1.0`，其余全 0
（`openpi-rlt/src/openpi/training/rlt_offline.py:43-57`）。而 `Episode.success` 默认 `True`
（`rlt_offline.py:75`），数据若没有真实标签，buffer 要么全正、要么全零，critic 拿不到信号——
`rlt_improve/01_spec/05_design-online-rl.md:74-75` 明确把这条列为「真机 reward 写入未完成」的
根因，并指出这是**数据侧前置条件，不是代码问题**。

所以本功能的核心不只是「存轨迹」，而是**存带成功/失败标签的 on-policy rollout**。

数据链路（下游脚本无需改动）：

```
client_xtrainer_dual.py  ← 本次改造
    ↓ 每 episode 一个时间戳目录：observation/*.pkl + topImg|leftImg|rightImg/*.jpg + meta.json
openpi-rlt/examples/xtrainer/convert_xtrainer_to_lerobot.py   （多 episode 布局，自动识别）
    ↓ LeRobotDataset
openpi-rlt 离线 actor-critic
```

---

## 二、现有采集格式（必须逐字节对齐的约定）

来源：`experiments/run_control.py:443-463`、`scripts/format_obs.py:9-23`。

目录结构（每 episode 一个 `dt_time` 时间戳目录）：

```
<save_dir>/<YYYYmmddHHMMSS>/
    observation/{idx}.pkl     # pickle 的 obs dict，含 "control" 键
    topImg/{idx}.jpg          # 640x480，cv2.imwrite 默认质量
    leftImg/{idx}.jpg
    rightImg/{idx}.jpg
```

`observation/{idx}.pkl` 内容（`save_frame` 把 action 塞进 obs 后整体 pickle）：

| 键 | 维度 | 语义 |
|----|------|------|
| `joint_positions` | 14 | 真实关节角，**夹爪位(6/13)被 action 覆写** |
| `control` | 14 | 本帧下发的 action（绝对目标） |
| `joint_velocities` | 14 | dobot 侧实际等于 joints（已知缺陷），converter 不用 |
| `ee_pos_quat` | 14 | converter 不用 |
| `gripper_position` | 2 | 恒为 1.0 的废字段，converter 明确忽略 |

三条**极易踩坑**的约定，实现时必须逐条复刻：

1. **时序错位**：`run_control.py:458` 保存的是 `(obs_{t}, action_t)`，其中 `obs_t` 是**上一次
   `env.step` 返回的观测**（即施加 `action_t` 之前的状态）。这正是 converter 依赖的
   `control[t] ≈ joint_positions[t+1]` 关系（`convert_xtrainer_to_lerobot.py:11-12`）。
   顺序是「先存，后 step」，不能反。

2. **夹爪覆写**：`run_control.py:461-462` 在 step 之后执行
   `obs["joint_positions"][6] = action[6]`、`[13] = action[13]`。
   因为 `DobotRobot.get_joint_state` 读回的夹爪恒为 1.0（见《数据采集流程检查报告》3.6），
   **不覆写则 qpos 的夹爪维度是常量废数据**，而夹爪正是任务成败的关键维度。

3. **帧号连续**：`idx` 从 0 开始逐帧 +1，obs 与三路图像帧号集合必须**完全相同且无空洞**。
   `scripts/check_episodes.py:184-213` 会把「不从 0 开始」「有空洞」「obs 与图像数量不等」
   的 episode 判为待删除；converter 的 `_episode_is_intact` 同样会直接 SKIP
   （`convert_xtrainer_to_lerobot.py:110-121`）。

---

## 三、关键实现决策

### 3.1 obs 从 `env.step` 的返回值白拿，零额外 RPC

**先厘清一个易误解点：机械臂 obs 的获取频率是逐帧（= `control_hz`），不是每 chunk 一次。**

两条路径要分开看：

| 路径 | 频率 | 现状 |
|------|------|------|
| 喂给策略的 `observation/state` | **每 chunk 一次**（主循环 `build_observation`） | `state_mode="joint"` 时压根不读机械臂，直接用 `last_action`（`client_xtrainer_dual.py:161-162`） |
| 机械臂真实 obs | **每帧一次**（chunk 内逐帧） | `env.step` 内部已取回，但**返回值被丢弃**（`client_xtrainer_dual.py:284`） |

`RobotEnv.step` 内部就是「下发 + `get_obs()`」并返回观测（`dobot_control/env.py:43-62`），
而 `execute_action_chunk` 是在 chunk 内**逐帧**调用它的（`client_xtrainer_dual.py:271-284`）。
所以只需把 `env.step(action, np.array([1, 1]))` 改成 `obs = env.step(...)`，
就能拿到**每一个控制帧**的真实关节角，**不增加任何 ZMQ 往返、不增加任何延迟**。

按默认参数算：`exe_chunk=50` + `control_hz=30` → 每个推理 step 执行 50 帧 ≈ 1.67s，
即 50 次 `get_obs`；一条 ~500 帧的 episode 约 10 个 chunk，**500 帧 obs 早已全部过网**。
当前每帧固定 3 次 RPC：`check_safety` 里的 `get_XYZrxryrz_state`（`:224`）
+ `command_joint_state` + `get_observations`。

这一点决定了方案可行性：**不需要为录制额外读机械臂，也不需要改造执行结构**，
录制粒度天然就是逐帧的 `control_hz`。

### 3.2 录制的 state 必须用真实 obs，不能用 `last_action`

推理默认 `state_mode="joint"`，模型输入的 state 是**开环**的 `last_action`
（`client_xtrainer_dual.py:161-162`）。若把它当 `joint_positions` 存盘，会得到
`joint_positions[t+1] ≡ control[t]` 的恒等式——数据集退化成自证同一，RL 完全学不到东西。

因此：**喂模型的 state 保持现状（开环，不动），落盘的 `joint_positions` 用 3.1 拿到的真实 obs。**
两者分开，互不影响。

### 3.3 异步写盘，避免拖慢控制环

`execute_action_chunk` 逐帧按 `control_hz`（默认 30Hz，dt≈33ms）节流
（`client_xtrainer_dual.py:270-291`）。同步写 3 张 jpg + 1 个 pkl 约 10-20ms，会吃掉大半预算。

方案：主循环只做「快照 + 入队」（~0.1ms），后台 2-3 个 writer 线程消费队列做编码落盘。

- 队列有界（如 200 帧）。**满时选择阻塞而非丢帧**：丢帧会造成帧号空洞，直接让整个 episode
  被 check/converter 判废；阻塞只是让控制环变慢。
- 阻塞的后果需要明确：`sleep_time` 变负 → 下发变慢 → 机械臂动作整体放缓。由于 ServoJ 下发的是
  绝对位置目标，变慢不会失稳，但**轨迹时序会偏离训练分布**。因此把队列水位高值记入
  `meta.json`，超阈值时打警告，便于事后判断该 episode 是否可用。
- 帧号 `idx` 在**主循环内**分配，不在 writer 线程里生成，保证顺序确定。

### 3.4 图像必须存「快照」而非全局变量引用

三路相机是后台线程持续覆写全局 `image_top/left/right`（`client_xtrainer_dual.py:110-125`）。
入队时必须 `.copy()`，否则 writer 线程落盘的是若干毫秒后的新帧，造成 obs 与图像**时间错位**。

### 3.5 落盘图像用 BGR 数组，与采集一致

链路核对：`RealSenseCamera.read` 把 bgr8 转成 RGB 返回（`realsense_camera.py:63`），
相机线程再 `[:, :, ::-1]` 转回 BGR。所以 `image_top/left/right` 是 **BGR**，
与 `run_control.py` 的 `img_list` 同为 BGR，直接 `cv2.imwrite` 即得到颜色正确的 jpg，
converter 用 PIL 读成 RGB（`convert_xtrainer_to_lerobot.py:81`）。**保持 `cv2.imwrite` 默认
质量**（run_control 也没传 quality 参数，是默认 95；不要误用文件里另一处 encode 的 quality=50）。

### 3.6 episode 边界与成功标签：stdin 监听线程

推理是自主循环，没有主手按键（`run_control.py` 的 ButtonB 机制在推理链路不存在），
也没有天然的 episode 终点。方案：后台线程读 stdin，单字符命令：

| 命令 | 行为 |
|------|------|
| `r` | 开始新 episode（新建时间戳目录，idx 归零） |
| `s` | 结束当前 episode，标 **success=True** |
| `f` | 结束当前 episode，标 **success=False** |
| `q` | 结束并退出主循环 |

安全保护触发（`check_safety` → `trigger_protection_stop`）时**自动以 success=False 收尾**，
保证异常轨迹带上正确的负标签而不是丢失。

⚠️ **stdin 冲突**：`confirm_large_delta` 分支用的是阻塞 `input()`
（`client_xtrainer_dual.py:375`），会和监听线程抢同一个 stdin。实现时二选一：
录制开启时强制 `confirm_large_delta=False`，或把首帧确认也并入监听线程的状态机。
建议前者（简单、可预期），并在启动时打印提示。

### 3.7 成功标签如何传给下游

converter 不读任何标签文件。两种传递方式：

- **采纳**：每 episode 写 `meta.json`（含 `success`），同时在数据集根目录追加一行
  `episode_success.csv`（`episode_id,success,end_reason,frames`）。后续给 converter 加一个
  十行左右的读取分支即可（属 openpi-rlt 侧改动，不在本仓库范围）。
- **否决**：把成功标签编进目录名（如 `20260728_153000_ok`）。原因：
  `scripts/4_collect2train_data.py:9` 对目录名做 `int(x)` 排序，带后缀会直接抛异常；
  保持目录名为纯时间戳可与现有工具链完全兼容。

### 3.8 存储与帧率

- 单帧约 3×(50~80KB) jpg + ~2KB pkl ≈ **200KB**；30Hz 下约 **6MB/s ≈ 350MB/分钟**（估算值，
  取决于画面复杂度，需实测）。计划在 `meta.json` 里记录实际帧数与目录体积。
- converter 硬编码 `FPS = 25`（`convert_xtrainer_to_lerobot.py:55`），而推理默认
  `control_hz = 30`。这只影响 LeRobot 元数据里的时间戳，不影响 state/action 数值。
  若要严格对齐采集时的 ~25Hz，推理时传 `--control-hz 25`；否则接受这个元数据偏差并记录在案。

---

## 四、附带发现的两处「训练/推理不一致」（独立于本功能，建议一并确认）

排查采集与推理的图像链路时发现两处差异。**它们不阻塞本次录制功能**（录制按 §3.5 存盘即与采集
一致），但会同时影响推理效果和 rollout 数据的分布，建议确认后再跑大批量 rollout：

1. **顶部相机裁剪缺失**。采集侧对 top 图做了
   `[150:420, 220:480]` 裁剪再 resize 回 640×480（`run_control.py:127-128`，
   `run_inference.py:44-45` 同样如此），而推理客户端**没有裁剪**
   （`client_xtrainer_dual.py:120-123`）。模型在裁剪视野上训练、却在全视野上推理。
   《项目分析与适配指南》第 195-196 行也把这个裁剪标注为硬编码经验值。

2. **通道序可能相反**。按 §3.5 的链路推导，推理送进策略的 `observation/image` 等是 **BGR**，
   而训练数据经 PIL 读取是 **RGB**。

以上是静态代码走查的结论，我没有硬件在手实测，也不排除模型是按当前推理约定重训过的。
建议做法：先补裁剪、再决定是否加 `[:, :, ::-1]`，各改一项对比成功率。

---

## 五、改动清单

全部集中在 `experiments/client_xtrainer_dual.py`，复用现有工具函数，不新增依赖。

| # | 位置 | 改动 |
|---|------|------|
| 1 | `Args` | 加 `record: bool = False`、`save_data_path`、`project_name`、`record_queue_size`、`writer_threads` |
| 2 | 新增 `RolloutRecorder` 类 | 队列 + writer 线程；`start_episode()` / `add_frame(obs, action, imgs, idx)` / `end_episode(success, reason)`；落盘复用 `scripts.function_util.mk_dir` |
| 3 | 新增 stdin 监听线程 | §3.6 的 `r/s/f/q` 状态机，用线程安全标志与主循环通信 |
| 4 | `execute_action_chunk` | `obs = env.step(...)` 取回观测；夹爪覆写；「先存后 step」；把 obs 跨帧、跨 chunk 传递 |
| 5 | `main` | 初始化 recorder；episode 起止；`finally` 里收尾当前 episode（含异常路径）并 join writer 线程 |
| 6 | 安全触发处 | `trigger_protection_stop` 路径上以 `success=False` 收尾 |

`execute_action_chunk` 与 `main` 之间需要多传递一个 `obs`（首帧来自复位后的 `env.get_obs()`），
签名与返回值相应扩展为同时返回 `last_action` 与 `obs`。

两个复用上的注意点：

- **不直接复用 `scripts.format_obs.save_frame`**：它内部有一句无条件
  `print(recorded_file)`（`format_obs.py:20`），30Hz 下每秒刷 30 行，会淹没推理日志。
  recorder 内部自己写 pickle（逻辑仅 3 行），或复制一个静默版本。
- **`save_frame` 会原地改传入的 obs**（`obs["control"] = action`，`format_obs.py:15`）。
  自己实现时同样要注意：写盘用的 dict 应是浅拷贝后再加 `control` 键，避免污染主循环里
  继续使用的 obs 对象。

---

## 六、验收步骤

1. **无硬件冒烟**：临时 mock `RobotEnv` 与相机全局变量，跑通录制路径，确认目录结构、帧号从 0
   连续、pkl 键齐全。
2. **格式校验**：把 `scripts/check_episodes.py` 的 `DATA_DIR` 指向 rollout 目录运行，
   要求「帧长正常 / 无错位 / 无丢帧」三项全过。
3. **时序校验**：单独写一段断言，检查 `control[t] ≈ joint_positions[t+1]`（逐维
   `|err| < 0.02` rad，夹爪维精确相等）——这正是 converter 假设的关系。
4. **端到端转换**：`convert_xtrainer_to_lerobot.py --raw_dir <rollout 根目录>`，确认零 SKIP、
   帧数与录制一致。
5. **时序开销**：对比开/关录制时主循环的 loop 耗时打印，确认 30Hz 下无明显掉速；
   查 `meta.json` 里的队列水位高值。
6. **真机小批量**：先跑 2-3 条 episode（含 1 条人为标 fail），确认标签正确写入
   `episode_success.csv`，再放开批量采集。

---

## 七、遗留与风险

- **exe_chunk=50 意味着策略是强开环**：30Hz 下策略每 1.67s 才重新观测一次
  （`client_xtrainer_dual.py:72`）。注意区分（详见 §3.1）：**落盘的 obs / 图像是逐帧真实的
  （30Hz 全量）**，只有「策略看到的 state」是 chunk 级且开环。做 RL 时 `chunk_length` 要与
  `exe_chunk` 对应，不能把这份数据当成策略逐帧闭环产生的来用。
- **成功标签靠人工**：目前是操作员按键，主观且无法规模化。规模化需要成功检测器，
  与 `05_design-online-rl.md:178` 列的「真机 reward 写入」是同一个待补项。
- **数据根目录**：沿用采集侧的 `<repo_parent>/datasets/`（`run_control.py:28`）。
  注意当前机器上该目录尚不存在，路径需通过参数确认。
- **写盘拖慢控制环的物理后果**见 §3.3，磁盘紧张时应优先降 `control_hz` 而非丢帧。
