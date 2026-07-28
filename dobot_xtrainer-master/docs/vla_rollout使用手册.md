# VLA Rollout 录制使用手册

> 实现计划见《vla_rollout数据采集.md》；本文是操作向的使用说明。
> 涉及文件：`experiments/rollout_recorder.py`、`experiments/rollout_control.py`、
> `experiments/client_xtrainer_dual.py`、`scripts/check_rollout_episodes.py`

## 一、它做什么

在策略自主推理执行时，把**每一个控制帧**的机械臂观测、下发动作、三路相机图像落盘，
格式与人工遥操作采集一致，并记录**每条 episode 的成功/失败标签**——
这个标签是 `openpi-rlt` 离线 RL 唯一的奖励来源，没有它 critic 学不到东西。

不开 `--record` 时行为与改造前完全一致（不录制、不额外读机械臂）。

## 二、运行

前置与普通推理相同：先起从臂服务端，再起策略服务端。

```bash
conda activate x_trainer
cd /home/iml/guisen/dobot_xtrainer/dobot_xtrainer-master

# 终端1：从臂服务端（长驻）
python experiments/launch_nodes.py

# 终端2：带录制的推理客户端
python experiments/client_xtrainer_dual.py --record \
    --project-name my_task_rollout
```

⚠️ **录制模式必须在交互式终端前台运行**（需要读 stdin 下命令）。
用 nohup / systemd 后台跑会直接报错退出，不会静默产出无标签数据。

## 三、操作命令

启动后**不会立刻动**，等你下命令（输入字母 + 回车）：

| 命令 | 行为 |
|------|------|
| `r` | 复位到初始位姿，然后开始录制新 episode |
| `s` | 结束当前 episode，标记**成功** |
| `f` | 结束当前 episode，标记**失败** |
| `q` | 结束当前 episode 并退出 |

典型一轮：

```
r          # 机械臂复位 → 开始录制 → 策略开始自主执行
（观察执行）
s 或 f     # 按任务结果打标签，episode 收尾落盘
r          # 摆好工件，开始下一条
...
q          # 收工
```

几个要点：

- **`r` 一定含复位**。复位期间不录制（那些插值帧不属于策略轨迹），
  且给你留出摆放工件的时间——未开录时机械臂不会动。
- **`s`/`f` 在 chunk 中途即时生效**，不用等当前动作块跑完（否则最多多跑 1.67s）。
- **短 episode 是正常的**。任务一看就失败时尽早按 `f`，短负样本对 RL 有价值。
- **异常退出也会打标签**：Ctrl+C、安全保护触发、写盘故障都会把当前 episode
  收尾为 `success=false`，并记下原因，不会留下无标签的残留目录。

## 四、产出

```
<save_data_path>/<project_name>/collect_data/
    20260728143052/                 # 一条 episode（纯数字时间戳）
        observation/0.pkl ...       # 每帧 obs + control + timestamp
        topImg/0.jpg ...            # 640x480
        leftImg/0.jpg ...
        rightImg/0.jpg ...
        meta.json                   # 成功标签与录制质量指标
    20260728143210/
    episode_success.csv             # 索引（便于人工查阅）
```

**`meta.json` 的存在即代表「这条 episode 完整且已标注」**（原子写、队列排空后才写）。
下游读取时必须把「没有 meta.json」当作 **skip**，
绝不能当成功——因为 `openpi-rlt` 的 `Episode.success` 默认 `True`，
把无标签当成功等于给失败轨迹注入 `reward=1.0`，是往 critic 里投毒。

`meta.json` 字段：

| 字段 | 含义 |
|------|------|
| `success` | 成功标签（RL 奖励的唯一来源） |
| `end_reason` | `operator` / `aborted` / `large_delta` / `writer_failed` / `operator_quit` |
| `frames` | 实际落盘帧数（已截断参差尾帧） |
| `achieved_hz` / `max_frame_gap_s` | 实际帧率与最大帧间隔。**chunk 边界上有远程推理耗时，帧率不均匀**，这两个值用于事后判断 |
| `queue_high_water` | 写盘队列水位高值。持续接近 `record_queue_size` 说明磁盘跟不上 |

## 五、参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--record` | `False` | 开启录制 |
| `--save-data-path` | `<repo_parent>/datasets/` | 数据根目录 |
| `--project-name` | `vla_rollout` | 数据集名 |
| `--record-queue-size` | `32` | 写盘队列容量（≈88MB 图像积压）。**不要设大**，深队列只会把故障掩盖成 RSS 膨胀 |
| `--writer-threads` | `2` | 写盘线程数。实测单线程即可支撑 ~50 帧/s |
| `--large-delta-rad` | `0.3` | 首帧关节增量上限，超过即判失败并停机 |

录制模式会**自动关闭 `--confirm-large-delta`**（阻塞式 `input()` 会和命令监听抢 stdin），
并改为：首帧增量超限时直接判 `large_delta` 失败并亮红灯停机，而不是静默执行那一跳。

## 六、校验产出

```bash
python scripts/check_rollout_episodes.py \
    --data_dir ../datasets/my_task_rollout/collect_data
```

只报告、不删任何东西。检查帧号连续性、四目录帧号集合一致、0 字节文件、
meta.json 与标签、`control[t] ≈ joint_positions[t+1]`、夹爪维是否为废数据。

> **不要用 `scripts/check_episodes.py` 查 rollout 数据**：它有 4 处硬编码路径，
> 会生成一个指向人工示教数据的 `delete_bad_episodes.sh`；
> 且它把 300-800 帧之外一律判废，会误杀提前终止的短负样本。

无硬件回归测试（改动 recorder 后跑一遍）：

```bash
python scripts/test_rollout_format.py      # 格式与时序关系
python scripts/test_rollout_failpaths.py   # 残帧截断/writer 故障/中断/快照隔离
python scripts/test_rollout_converter.py   # 真实 converter 的完整性检查
python scripts/test_rollout_mainloop.py    # 主循环命令状态机（mock 硬件）
```

## 七、下游接入（openpi-rlt 侧，尚未实现）

成功标签**不会**自动流到 `build_reward_seq`。需要 3 处改动（均在 openpi-rlt）：

1. `convert_xtrainer_to_lerobot.py` 读 `meta.json`，把标签持久化进 LeRobot 元数据；
2. 训练侧构造 `success_fn` 传给 `group_frames_into_episodes`
   ——它默认是 `lambda _eid: True`（`rlt_offline_data.py:49`）；
3. 训练入口把 `success_fn` 串起来。

**只改第 1 处会静默退化成「全部成功」。** 接好后先统计
`positive_reward_ratio`，确认 buffer 里确有正奖励样本再开训。

## 八、注意事项

- **磁盘**：q95 JPEG 下单帧约 0.4~1.0MB，30Hz 约 12~30MB/s，
  100 条 500 帧 episode 是 20~50GB 量级。机械硬盘可能撑不住持续写入，建议放 SSD。
- **策略是 chunk 级开环**：`exe_chunk=50` 意味着策略每 1.67s 才重新观测一次。
  落盘的 obs/图像是逐帧真实的，但策略决策粒度是 chunk 级——
  做 RL 时 `chunk_length` 要与 `exe_chunk` 对应。
- **成功标签靠人工**，主观且无法规模化。规模化需要成功检测器。
- **写盘拖慢控制环**时优先降 `--control-hz`，不要靠丢帧（丢帧会让整条 episode 报废）。
