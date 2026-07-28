# VLA Rollout 数据采集实现计划

> 改造目标：`experiments/client_xtrainer_dual.py`（openpi 策略推理客户端）
> 产出：推理执行时把每帧 obs / action / 三路图像落盘，格式对齐人工遥操作采集，
> 并额外记录 **per-episode 成功标签**，供 `openpi-rlt` 离线 actor-critic 训练使用。

---

## ✅ 零、原「阻塞项」已用真实训练数据排除：现有图像口径是对的

> 早前版本把「补顶相机裁剪」列为开工阻塞项，**那个判断是错的**。它由代码推演得出
> （采集脚本有裁剪 → 推断训练数据也是裁剪的），但实际训练数据并非由带裁剪的那条路径产出。
> 已直接开图核验，无需真机。

验证对象：`~/.cache/huggingface/lerobot/local/xtrainer0720_100` 与 `xtrainer0722_101`
（与 `config.py:1248` 的 `local/xtrainer_multi` 同源，均由 `convert_xtrainer_to_lerobot.py` 产出），
从 parquet 直接解出 `image` 字段核验：

| 结论 | 证据 |
|------|------|
| **训练数据的 top 图没有裁剪**（是双臂全景） | 高频能量占比（超出 260×270→640×480 上采样所能承载的 Nyquist 上限那部分）：top **0.30~0.32**，与已知未裁剪的腕部相机 **0.28~0.34** 同级；人工构造的「真上采样」对照组仅 **0.14**。跨 2 个数据集、多帧一致 |
| **通道序没反** | 任务 prompt 为 "…**yellow** male pin and **blue** female sleeve"；把存盘像素按 RGB 读，确实找到黄色件（均值 RGB `[165,115,53]`）与蓝色件（`[86,128,164]`）。若通道反了，黄件会读成蓝、蓝件会读成黄 |

**所以 `client_xtrainer_dual.py` 当前的「不裁剪 + 现有通道处理」与训练数据一致，
本次实现不要动 `run_thread_cam` 的图像口径**——加裁剪反而会制造出真正的不一致。

录制直接沿用现有全局图像即可，「落盘图像 == 策略输入」这一条天然满足。

---

## 一、为什么要做：成功标签是硬需求

`openpi-rlt` 的离线 RL 奖励**完全来自 per-episode 成功标签**：`build_reward_seq` 只在
`is_terminal_chunk and episode_success` 时给最后一步置 `reward=1.0`，其余全 0
（`openpi-rlt/src/openpi/training/rlt_offline.py:39-59`，置位在 `:58`）。而 `Episode.success` 默认 `True`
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
   `env.step` 返回的观测**（即施加 `action_t` 之前的状态）。由此得到
   `control[t] ≈ joint_positions[t+1]`，即 converter 头部注释记录的语义
   （`convert_xtrainer_to_lerobot.py:10-11`——注意那**只是文档说明，converter 并无代码校验
   这条关系**，所以顺序写反不会报错，只会静默产出错位数据）。
   顺序是「先存，后 step」，不能反。

2. **夹爪覆写**：`run_control.py:461-462` 在 step 之后执行
   `obs["joint_positions"][6] = action[6]`、`[13] = action[13]`。
   因为 `DobotRobot.get_joint_state` 读回的夹爪恒为 1.0（见《数据采集流程检查报告》3.6），
   **不覆写则 qpos 的夹爪维度是常量废数据**，而夹爪正是任务成败的关键维度。

3. **帧号连续**：`idx` 从 0 开始逐帧 +1，obs 与三路图像帧号集合必须**完全相同且无空洞**。

   两个下游检查的**严格程度差别很大**，实现时不要指望 converter 兜底：

   | 检查方 | 实际检查内容 | 不合格后果 |
   |--------|--------------|-----------|
   | converter `_episode_is_intact`（`convert_xtrainer_to_lerobot.py:110-121`） | 只查**数量相等**（三个图像目录数量 == observation 数量）、pkl 非空、**仅第 0 帧**图像非空 | 打印 SKIP 并跳过（`:171-174`） |
   | `check_episodes.py` | 「不从 0 开始」「有空洞」（`:184-213`，仅针对三个图像目录）、「obs 与图像帧号集合不等」（`:97-145`）、帧长 300-800（`:43-50`） | 并入待删除集合（`:233-245`） |

   ⚠️ **converter 既不检查帧号从 0 开始，也不检查空洞**：`_frame_indices` 只是把现有 pkl 文件名
   排序（`:84-88`）。所以 1..N 编号、或中间有空洞但四个目录数量一致的 episode 都能「正常」转换。
   更糟的情况：**数量相等但帧号集合不同**（如 obs 为 `{0..99}`、leftImg 为 `{1..100}`）会通过
   `_episode_is_intact`，然后在 `_write_episode` 里 `Image.open` 一个不存在的路径
   **直接抛 `FileNotFoundError` 崩掉整个转换**（`:140-142`），不是 SKIP。
   另外**只有第 0 帧图像被检查非空**，其他位置的 0 字节 jpg 会被静默放过。

   结论：帧号的正确性必须由 recorder 自己保证（§3.3 的「阻塞而非丢帧」正是为此），
   不能依赖下游发现问题。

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

方案：主循环只做「快照 + 入队」，后台 writer 线程消费队列做编码落盘。

**队列项必须是「自包含且不可变」的**（最容易写错的一点）：

```
(obs_pkl_abspath, top_abspath, left_abspath, right_abspath, obs_snapshot, img_snapshots)
```

即**入队时就把四个绝对路径算完**。writer 线程**不得**在写盘时去读 recorder 的
「当前 episode 目录」之类可变状态。否则出现这个竞态：操作员按 `s` 结束 episode N、
紧接着按 `r` 开始 N+1，此时队列里还压着 N 的尾部若干帧，writer 拿到的
`self._cur_dir` 已经指向 N+1 → **N 的尾帧写进 N+1 并覆盖其 idx 0..k，同时 N 缺尾**，
两个 episode 一起报废。writer 只允许回写一个 per-episode 完成计数。

**帧号 `idx` 与目录同样在主循环内分配**，不在 writer 线程里生成，保证顺序确定。

**队列满时不丢帧，但也不能无限阻塞。** 丢帧会造成帧号空洞使整个 episode 报废，所以不丢；
但「永久阻塞」有一个必须防的失效模式：**writer 线程若因未捕获异常死掉**
（磁盘满 ENOSPC、权限、路径错），队列会永久填满，控制环就**卡死在 `add_frame` 里**。
这不是「变慢」——`DobotRobot.command_joint_state` 下发的是 `ServoJ(..., 0.03)`
（`dobot_control/robots/dobot.py:133-139`），它期待一条连续 30Hz 的指令流，
负载状态下把它中途掐断不是良性降级。

所以：

- `put(..., timeout=0.5)`；超时即以 `success=False, reason="writer_stall"` 中止 episode，
  并走正常安全停机路径退出控制环。
- 每个 writer 线程体整体 `try/except`，出错时置一个共享 `writer_failed` 事件，主循环每帧轮询。
- 正常的轻度阻塞（writer 短暂跟不上）后果是 `sleep_time` 变负 → 下发变慢。ServoJ 发的是绝对
  位置目标，变慢不失稳，但**轨迹时序会偏离训练分布**，故把队列水位高值与实际达成 Hz 记入
  `meta.json`，超阈值告警，便于事后判断该 episode 可用性。

**容量与线程数按实测定，别拍大数**（实测见 §3.4）：单张 jpg 约 1.27ms 编码 + 0.84ms 写入
≈ 2.1ms，**单线程即可支撑 ~150 张/s ≈ 50 帧/s > 30Hz**。故：

- `writer_threads = 2`（已有充足余量）
- `record_queue_size = 32`（≈88MB）。**不要用 200**——那是
  `200 × 3 × 480×640×3 B ≈ 553MB` 的图像积压内存（实测值），
  深队列在这里买不到任何东西，只会把它本应暴露的故障掩盖成半 GB 的 RSS 膨胀。

### 3.4 图像入队必须 `.copy()`——但真正的理由是驱动缓冲区别名，不是全局被覆写

结论不变（**必须 copy**），但要记准原因，否则容易漏掉最危险的那一路。

先排除一个直觉性的错误理解：`client_xtrainer_dual.py:112-123` 每轮是
`image_left = img[:, :, ::-1]`，即**重新绑定全局名到一个新对象**，并非原地改内容。
所以主循环一旦捕获了引用，那块内存不会被下一帧「覆写」——
（`run_control.py:130` 的 `img_list[which_cam] = image_cam` 才是原地切片写入，
那里确实存在覆写问题，但本脚本不是那个结构。）

真正的风险在更底层：`realsense_camera.py:58` 的
`np.asanyarray(color_frame.get_data())` **可能不拷贝**，直接包住 librealsense 的帧缓冲；
`[:, :, ::-1]` 只产生 view，仍指向同一块驱动内存。而该缓冲区会被驱动回收复用。

分路来看，危险程度不同：

| 相机 | flip | 是否经 `cv2.rotate` | 风险 |
|------|------|--------------------|------|
| top / right | `True` | 是（`realsense_camera.py:71`） | `cv2.rotate` 产生新数组，天然已脱离驱动缓冲 |
| **left** | **`False`** | **否** | **view 直接别名驱动缓冲，最危险** |

`start_cameras` 里左相机是 `flip=False`（`client_xtrainer_dual.py:134`），
所以**左腕图像是唯一没有隐式拷贝保护的一路**——它的 view 直接别名一块会被
`wait_for_frames()` 释放复用的驱动内存，拷出来可能是撕裂/回收帧。

**拷贝开销远不止「~0.1ms」，但有一个改法能同时解决两个问题。** 本机实测
（480×640×3，`[:, :, ::-1]` 非连续 view）：

| 操作 | 耗时 |
|------|------|
| 非连续 view `.copy()` ×3 路 | **2.32 ms** |
| 连续数组 `.copy()` ×3 路 | **0.07 ms**（快 ~33×） |
| `np.ascontiguousarray(view)` 单路 | 0.74 ms |

即在主循环里拷非连续 view 要吃掉 33ms 预算的 **7%**，且 numpy 拷贝**不释放 GIL**。

**正确改法：把 `[:, :, ::-1]` 的结果在相机线程里就转成连续数组**——
`run_thread_cam` 内改存 `np.ascontiguousarray(img[:, :, ::-1])`。这样：

1. 拷贝成本转移到相机线程（那里本来就在空转，`:110-125` 无 sleep）；
2. 顺带切断了对 librealsense 缓冲的别名，左相机的生命周期问题一并解决；
3. 主循环的快照降到 ~0.07ms/帧，真正接近「零成本」。

三路统一处理，不要因为「top/right 经 `cv2.rotate` 看起来没问题」而只改左路。

### 3.5 落盘图像用 BGR 数组，与采集一致

链路核对：`RealSenseCamera.read` 把 bgr8 转成 RGB 返回（`realsense_camera.py:63`），
相机线程再 `[:, :, ::-1]` 转回 BGR。所以 `image_top/left/right` 是 **BGR**，
与 `run_control.py` 的 `img_list` 同为 BGR，直接 `cv2.imwrite` 即得到颜色正确的 jpg，
converter 用 PIL 读成 RGB（`convert_xtrainer_to_lerobot.py:81`）。**保持 `cv2.imwrite` 默认
质量**（run_control 也没传 quality 参数，实测默认等价 q95）。

注意 `run_control.py:120` 那个 `encode_param`(quality=50) 是**死代码**：它喂给 `:131` 的
`cv2.imencode` 写进 `npy_list`/`npy_len_list`，而这两个数组全文**只写不读**。别照抄它。

另一处无害差异：采集侧 `img_list` 是 `float64`（`run_control.py:116` 由 `np.zeros` 建），
`cv2.imwrite` 会走 OpenCV 的 `Unsupported depth ... fallbacked to CV_8U` 路径。
实测像素结果与直接传 `uint8` 一致，所以 recorder 用 `uint8` 产出的文件**格式与内容都相同**，
只是不再打那条警告。

### 3.6 episode 边界与成功标签：stdin 监听线程

推理是自主循环，没有主手按键（`run_control.py` 的 ButtonB 机制在推理链路不存在），
也没有天然的 episode 终点。方案：后台线程读 stdin，单字符命令：

| 命令 | 行为 |
|------|------|
| `r` | **复位 → 等操作员确认 → 才开始**新 episode（新建时间戳目录，idx 归零） |
| `s` | 结束当前 episode，标 **success=True** |
| `f` | 结束当前 episode，标 **success=False** |
| `q` | 结束并退出主循环 |

安全保护触发（`check_safety` → `trigger_protection_stop`）时**自动以 success=False 收尾**，
保证异常轨迹带上正确的负标签而不是丢失。

以下 6 个细节不处理就会出真问题：

**(1) `r` 必须含复位，且复位过程不录。** `reset_to_start(env)` 现在**只在循环前调用一次**
（`client_xtrainer_dual.py:335`）。若 `r` 只是「新建目录」，那么第 2 条起的每个 episode
都从上一条的结束位姿开始，而操作员此时正在手动摆放工件——这些帧还会被录进去。
结果是数据集的初始状态分布与人工采集完全不同。
所以 `r` = 复位 → 等确认 → 开录；且 `reset_to_start` / `move_slowly` 期间**录制必须关闭**。

**(2) `s`/`f` 必须在 chunk 内逐帧生效。** 若只在 `main` 的 `while` 顶部轮询标志，
`exe_chunk=50` @30Hz 下操作员按键后机械臂还会继续跑完剩余 chunk，
**最多 1.67s 的多余运动与多余帧**。必须在 `execute_action_chunk` 的逐帧循环里轮询并 `break`。

**(3) 时间戳目录 1 秒内会撞车。** `dt_time` 是 `%Y%m%d%H%M%S`（秒级），
而 `mk_dir`（`function_util.py:49-54`）在目录已存在时是 no-op ——
同一秒内两次 `r` 会**静默共用一个目录**，后一条的 idx 0..k 覆盖前一条。
§3.7 已排除给目录名加后缀（`4_collect2train_data.py:9` 会 `int(x)`），
所以修法必须保持纯数字：用 `dt = max(now, last_dt + 1)` 单调递增，或自旋等到秒数前进。

**(4) 监听线程本身的三个坑。**
- 必须 `daemon=True`，否则阻塞在 `sys.stdin.readline()` 的线程会让进程**每次退出都挂住**
  （`thread_run = False` 只停相机线程）。
- 必须**在 EOF（`readline()` 返回 `''`）时 break**：无 TTY 环境（nohup/systemd/IDE console）
  下它会立刻返回空串并进入 100% CPU 忙转，与控制环抢 GIL。
- 「单字符免回车」需要 `termios` cbreak 模式，而那**必须在 `finally` 里恢复**，
  否则操作员的 shell 被留在 echo off 状态。**建议直接接受 `r`+回车的行缓冲方式**并写进文档，
  省掉 termios 这一整类风险。

**(5) stdin 冲突**：`confirm_large_delta` 分支用的是阻塞 `input()`
（`client_xtrainer_dual.py:374-375`），会和监听线程抢同一个 stdin。
录制开启时强制 `confirm_large_delta=False`，并在启动时打印提示。

**(6) 但关掉 `confirm_large_delta` 不等于可以无视大增量。** 关掉的只是**弹窗**，
那个 >0.3 rad 的跳变会被原样交给 `execute_action_chunk` 在单个 33ms 步里执行，
而 `check_safety` **抓不到它**（它只查关节限位与工作空间，不查步进增量）——
等于恰好在保护硬件的地方把 `run_inference.py` 原有的增量保护摘掉了。
录制模式下的正确行为：首帧增量 >0.3 rad 直接
**以 `success=False, reason="large_delta"` 结束该 episode + `trigger_protection_stop`**，
而不是静默执行。若将来确实要录 `move_slowly` 的过渡段，那些插值帧**也必须录**
（它们是真实运动），否则衔接帧会破坏 §6 步骤 3 的 `control[t] ≈ joint_positions[t+1]` 断言。

### 3.7 成功标签如何传给下游

converter 不读任何标签文件。两种传递方式：

- **采纳**：每 episode 写 `meta.json`（含 `success`），同时在数据集根目录追加一行
  `episode_success.csv`（`episode_id,success,end_reason,frames`）。

  ⚠️ **「标签缺失」必须被当作丢弃，绝不能被当作成功**——这是本方案最危险的静默失败。
  因为下游 `Episode.success` 默认 `True`（§1），任何**目录存在但标签没落到盘上**的 episode
  （`start_episode` 之后崩溃、Ctrl+C、`kill -9`、磁盘满）都会被读成**成功**，
  于是给一条失败轨迹注入 `reward=1.0`。这比丢掉这条 episode 更糟：它是往 critic 里投毒。

  防护：
  1. `meta.json` **原子写**（写 `tmp` 再 `os.replace`），且**在队列排空之后**才写——
     它的存在即代表「这条 episode 完整且已标注」。
  2. 下游读取端把「**没有 meta.json**」视为 **skip**，而不是 success。
  3. 根目录 CSV 只作索引/人工查阅之便，**不作为真值来源**（它是追加写，易与目录状态不一致）。

  ⚠️ **下游接入不止「给 converter 加十行」**，标签并不是经 converter 直达
  `build_reward_seq` 的。实际链路上有两个环节：
  1. converter 要把标签持久化到 LeRobot 元数据里能被取回的位置；
  2. 训练侧要构造 `success_fn` 并传进 `group_frames_into_episodes`
     ——它的签名是 `success_fn: Callable[[int], bool] | None = None`，
     且**默认全 True**（`openpi-rlt/src/openpi/training/rlt_offline_data.py:38-49`：
     `success_fn = success_fn or (lambda _eid: True)`）；
     `build_transitions` 只读 `episode.success`。

  即需改 converter + `rlt_offline_data.py` 调用处 + 训练入口，共 3 处（均属 openpi-rlt 侧，
  不在本仓库范围，但排期时要算进去）。**只改 converter 会静默退化成全成功**——
  正是 §1 说的那个「critic 拿不到信号」的坑。
- **否决**：把成功标签编进目录名（如 `20260728_153000_ok`）。原因：
  `scripts/4_collect2train_data.py:9` 对目录名做 `int(x)` 排序，带后缀会直接抛异常；
  保持目录名为纯时间戳可与现有工具链完全兼容。

### 3.8 存储与帧率

- **磁盘吞吐要按 quality 95 估，不是 50**。这里容易算错一个数量级：`cv2.imwrite` 不传参
  即 quality 95（§3.5），而项目里另一处 `encode_param` 的 50 是完全不同的体积量级。
  合成场景实测 640×480：**q50 ≈ 19KB，q95 ≈ 133KB（约 7×）**；换更复杂的真实场景，
  q95 可到 300KB 以上。所以：

  | | 单帧(3路+pkl) | 30Hz 吞吐 | 500 帧 episode |
  |---|---|---|---|
  | q95（= 采集口径） | ~0.4~1.0 MB | **12~30 MB/s** | **200~500 MB** |
  | q50（不匹配采集，勿用） | ~0.06 MB | ~2 MB/s | ~30 MB |

  q95 下 100 条 episode 是 **20~50GB** 量级。落地前先确认磁盘余量与写入带宽
  （机械硬盘可能撑不住 30MB/s 持续写入，SSD 无压力），并在 `meta.json` 记录实际目录体积。
  **不要为省空间改成 q50**——那会与既有采集数据的压缩伪影分布不一致。
- converter 硬编码 `FPS = 25`（`convert_xtrainer_to_lerobot.py:55`），而推理默认
  `control_hz = 30`。这只影响 LeRobot 元数据里的时间戳，不影响 state/action 数值。
  若要严格对齐采集时的 ~25Hz，推理时传 `--control-hz 25`；否则接受这个元数据偏差并记录在案。

- **更要紧的是 chunk 边界上的非均匀帧率**：chunk k 末帧与 chunk k+1 首帧之间，夹着
  `build_observation`（3 次 `resize_with_pad`）**外加一次远程 WSS `client.infer()`**
  ——默认 host 是外网云端点，这一段大概是 100~500ms 的墙钟时间。
  于是录出来的轨迹**不是均匀 30Hz**，而是「50 帧密集 + 一个大空档」的锯齿。
  麻烦之处在于 `control[t] ≈ joint_positions[t+1]` 在空档两侧**依然成立**，
  所以 §6 步骤 3 的断言会通过并**掩盖**这个问题，而 converter 又把它按固定 `FPS=25` 打标。
  处理：pkl 里加一个墙钟 `timestamp` 键（需确认 converter 容忍未知键——它只按名取用，
  应当无碍，但要实测），并把实际达成 Hz 与最大帧间隔记进 `meta.json`。

---

## 四、图像口径核对：代码差异存在，但训练数据证明现状是对的

采集脚本与推理客户端在图像处理上确有两处**代码差异**，早前据此推断出两个「训练/推理不一致」
并把裁剪列为阻塞项。**开真实训练数据核验后，两个推断都被否定**（见 §零）。
本节保留完整链路，供日后换相机/换数据集时重新核对。

### 4.1 顶相机裁剪：代码有差异，但训练数据未裁剪 → 保持推理现状

代码差异是真的：`run_control.py:127-128` 与 `run_inference.py:44-45` 对 top 做
`[150:420, 220:480]` 裁剪 + resize 回 640×480，而 `client_xtrainer_dual.py:120-123` 不裁剪。
《项目分析与适配指南》195-196 行也把这个裁剪标注为硬编码经验值。

**但当前模型所用的训练数据里，top 图是全景、未裁剪**（§零 的高频能量证据）。
说明这批数据不是经由「带裁剪的 `run_control.py`」那条路径产出的。
因此：**推理不裁剪 = 与训练一致，本次不要改。**

**补记（2026-07-28）**：`run_control.py:119-127` 的裁剪代码已被移除，三路相机现在统一走
`image_cam = rs_cam.read()[:, :, ::-1]`，不再对 top 做裁剪 + resize。
这与上面「训练数据未裁剪」的实测结论一致，也消除了「日后用采集脚本新采数据会重新引入
裁剪不一致」的隐患。至此采集侧、推理侧、既有训练数据三者的 top 视野口径完全统一。

### 4.2 通道序：静态走查曾推断相反，实测证明一致

静态链路（已逐跳核对，本身没错）：

- `realsense_camera.py:34` 配置 `rs.format.bgr8` → 原始缓冲 BGR；`:63` `[:, :, ::-1]` → RGB；
  `:71` `cv2.rotate` 不改通道序 → `read()` 返回 RGB。
- 相机线程再 `[:, :, ::-1]`（`client_xtrainer_dual.py:115/119/123`）→ 全局为 BGR；
  `preprocess_image`（`:143-145`）与 openpi 侧 transforms 均不动通道。

由此曾推断「策略收到 BGR，训练数据是 RGB，R/B 互换」。**但按 prompt 里的
yellow / blue 实测存盘像素后，颜色与 prompt 相符（§零）**，说明落盘与训练侧的口径
和推理侧是自洽的。**本次不做通道翻转。**

教训记一笔：图像口径这类问题，**能开图就不要只靠代码推演**——
静态链路每一跳都对，合起来的结论仍可能错，因为数据未必来自你以为的那条路径。

---

## 五、改动清单

全部集中在 `experiments/client_xtrainer_dual.py`，复用现有工具函数，不新增依赖。

| # | 位置 | 改动 |
|---|------|------|
| 1 | `Args` | 加 `record: bool = False`、`save_data_path`、`project_name`、`record_queue_size`、`writer_threads` |
| 2 | 新增 `RolloutRecorder` 类 | 队列 + writer 线程；`start_episode()` / `add_frame(obs, action, imgs, idx)` / `end_episode(success, reason)`；落盘复用 `scripts.function_util.mk_dir` |
| 3 | 新增 stdin 监听线程 | §3.6 的 `r/s/f/q` 状态机，用线程安全标志与主循环通信 |
| 4 | `execute_action_chunk` | `obs = env.step(...)` 取回观测；夹爪覆写；「先存后 step」；跨帧跨 chunk 传递 obs；**逐帧轮询 `s`/`f`/`q` 与 `writer_failed` 并 break**（§3.6-2、§3.3） |
| 5 | `main` | 初始化 recorder；episode 起止（`r` 含复位，§3.6-1）；`finally` 收尾（见下方**必须按序**） |
| 6 | 安全触发处 | `trigger_protection_stop` 路径上以 `success=False` 收尾；大增量同样以 `success=False` 收尾（§3.6-6） |
| 7 | `run_thread_cam` | 改存 `np.ascontiguousarray(img[:, :, ::-1])`（§3.4，同时解决别名与开销） |
| ~~8~~ | ~~`run_thread_cam` top 分支加裁剪~~ | **已取消**：训练数据实测未裁剪，改了反而制造不一致（§零 / §4.1） |

`execute_action_chunk` 与 `main` 之间需要多传递一个 `obs`（首帧来自复位后的 `env.get_obs()`），
签名与返回值相应扩展为同时返回 `last_action` 与 `obs`。

### `finally` 的收尾顺序（不按序就产出残帧 episode）

现有 teardown 只有两行：`thread_run = False; robot_client.close()`
（`client_xtrainer_dual.py:390-393`）。`KeyboardInterrupt` 或安全 `RuntimeError`（`:282`）
发生时，队列里最多还压着 `record_queue_size` 帧；若 writer 是 daemon 线程，
解释器直接退出、**这些帧凭空消失** → obs 与图像数量不等、尾部帧号有洞 →
`check_episodes.py` 判废、converter SKIP。且每帧是 4 次独立 `open()`，
中途被杀会留下**残缺帧集**（如 3 张图齐了但 pkl 没写）。

必须按此顺序：

1. 停止接收新帧（置标志，`add_frame` 之后直接返回）；
2. `queue.join()` 带超时，等 writer 排空；
3. **把 episode 截断到四个目录的公共最小帧数**
   `min(count(observation), count(topImg), count(leftImg), count(rightImg))`，
   删掉参差的尾部；
4. 写 `meta.json`（原子写，§3.7）；
5. join writer 线程。

配套约定：**writer 写单帧时把 pkl 放在最后写**，这样「有图无 pkl」即可判定为残帧，
第 3 步的截断有明确依据。

两个复用上的注意点：

- **不直接复用 `scripts.format_obs.save_frame`**：它内部有一句无条件
  `print(recorded_file)`（`format_obs.py:20`），30Hz 下每秒刷 30 行，会淹没推理日志。
  recorder 内部自己写 pickle（逻辑仅 3 行），或复制一个静默版本。
- **`save_frame` 会原地改传入的 obs**（`obs["control"] = action`，`format_obs.py:15`）。
  自己实现时要注意写盘用的 dict 不能污染主循环继续使用的 obs 对象。

  但**浅拷贝不够**：浅拷贝仍与原 dict **共享那些 ndarray**，于是「夹爪覆写」
  （`obs["joint_positions"][6] = ...`）会和 writer 线程的写盘**竞争同一块内存**，
  落盘值取决于线程调度。本计划规定的顺序（入队 → step → 覆写新 obs）恰好安全，
  但它离「重排一次即出现不确定性损坏」只有一步。
  稳妥做法是入队时**深快照**：`{k: np.array(v, copy=True) for k, v in obs.items()}`，
  14 元素数组的代价是微秒级。
  （另注：`np.asarray(x, dtype=T)` 在 dtype 已匹配时**返回同一对象**，它不是拷贝。）

- **obs 本身跨帧不共享**：`ZMQClientRobot.get_observations` 每次都是新 unpickle 出来的数组，
  所以逐帧 obs 之间不存在别名问题——上面要防的只是「同一帧对象被两方同时读写」。

---

## 六、验收步骤

1. **无硬件冒烟**：临时 mock `RobotEnv` 与相机全局变量，跑通录制路径，确认目录结构、帧号从 0
   连续、pkl 键齐全。
2. **格式校验**：用 `scripts/check_episodes.py` 校验，但**该脚本不能直接复用**，它有 4 处硬编码：
   `DATA_DIR`（`:17`）、`"2026*"` 目录名 glob（`:21`）、`[:101]` 条数上限（`:26`）、
   以及待删列表与删除脚本的输出路径（`:281`、`:288`，均写死 `plug_and_unplug_task`）。
   建议**另存一份 rollout 专用副本**改这 4 处，避免误改采集侧校验脚本、
   更要避免它生成一个指向人工示教数据的 `delete_bad_episodes.sh`。

   同时注意它的**帧长 300-800 硬门槛**（`:43-50` → `:235-237`）：冒烟阶段的短 episode
   必然被判 `abnormal_length`。冒烟时只看「无错位 / 无丢帧」两项，帧长一项先放宽或跳过。
3. **时序校验**：单独写一段断言，检查 `control[t] ≈ joint_positions[t+1]`（逐维
   `|err| < 0.02` rad，夹爪维精确相等）——这正是 converter 假设的关系。

   ⚠️ **第 0 帧会合理地失败，别误判为 bug**：首帧 obs 若来自循环前的
   `obs0 = env.get_obs()`（`client_xtrainer_dual.py:348`），它是**任何策略动作之前**读的，
   其 `joint_positions[6]` 是 `dobot.py:108-112` 硬编码的 `1.0`，
   而实际最后下发的夹爪值是 `np.deg2rad(57) = 0.9948`（`:310-311`）——夹爪维不会精确相等。
   处理：`start_episode` 时取一次新 `env.get_obs()`，并**把最后一次下发的夹爪值写进 6/13 位**，
   与稳态路径保持同一套语义。

   （顺带记录一个可疑点，不属本功能范围：`gripper_open = np.deg2rad(57)` 被当作
   0~1 归一化夹爪值使用，看着像单位混用；且下发是 `int(v*255)`（`dobot.py:141`）、
   回读是 `abs(1 - raw/255)`（`:94`），两边约定相反。）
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
- **本计划的两条关键约定是代码走查结论，非实测**：`gripper_position` 恒为 1.0
  与 `control[t] ≈ joint_positions[t+1]`，都因为本机没有任何真实 episode 可查
  （`datasets/` 不存在）而无法在写计划时验证。§6 步骤 3 的断言脚本就是补这个验证的，
  务必在首批 rollout 上真跑一次，而不是默认成立。
- **写盘拖慢控制环的物理后果**见 §3.3，磁盘紧张时应优先降 `control_hz` 而非丢帧。
- **短的失败 episode 会被既有工具判成垃圾**：操作员按 `f` 在 5 秒后终止的 rollout 只有约
  150 帧，这是一条**完全合格的负样本**，但 `check_episodes.py` 的 300-800 门槛会把它列入
  待删除。这类短负样本对 RL 恰恰有价值，务必按 §6 步骤 2 用 report-only 方式跑校验，
  **绝不要把删除脚本指向 rollout 目录**。
- **「33ms 预算」需要先实测再声称**：§3.1 算的每帧 3 次 RPC 展开到底层是
  2×`ServoJ` + 2×`GetPose`（check_safety）+ 2×`GetAngle`（get_observations），
  串行走两个控制器的独立 socket。录制新增的 ~0.07ms（按 §3.4 改法）相比之下很小，
  但**当前实际达成的循环频率究竟是不是 30Hz，必须先测一次**再谈「还有多少预算」。
- **`show_img` 是死参数**：`args.show_img`（`client_xtrainer_dual.py:69`）与
  `show_canvas`（`:325`）在本文件里都没有被任何 `imshow` 使用。§6 步骤 5 做耗时对比时，
  注意别让「同时有人把显示接回去」污染测量结果。
