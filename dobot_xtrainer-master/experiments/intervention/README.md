# VLA 人工接管与安全交还 — 操作手册

在现有 VLA 推理链路之外，增加「VLA 正常控制 → 人工临时接管 → 安全交还 VLA」的
控制权切换系统。**不改模型、不做强化学习**，纯 VLA 脚本 `client_xtrainer_dual.py`
一行未动。本目录是接管子系统。

> 分支：`feat/human-intervention-handoff`
> 运行环境：**必须用** `x_trainer` conda 环境
> `/home/iml/miniconda3/envs/x_trainer/bin/python`（base 环境缺 websockets）

---

## 0. 核心概念（先读这一段）

- **接管设备**：Dynamixel leader arm（主手）。你握主手，从手（Dobot Nova 双臂）跟随。
- **黄按钮 = 主手上的 ButtonA**：短按一次**解锁**主手（变软可搬动），再短按一次**锁定**
  （电机锁死，防止主手因重力垮下）。左右手各一个。
- **键盘命令**：在启动脚本的终端里，输字母 + 回车。`i`=请求接管，`c`=确认对齐，
  `g`=交还，`e`=急停，`s`=任务成功，`q`=退出。
- **增量映射（关键）**：接管遥操作时，从手**不追主手的绝对位置**，只跟随主手**相对
  起点的移动量**。所以对齐只需大致到位（差值进 0.45 rad 即可），残留偏差会被
  自动吸收，进入遥操作时从手零跳变。
- **为什么锚定要在解锁之后**：解锁主手会因重力垂一下。系统在你**解锁并握稳约 0.5 秒
  后自动锚定起点**，把这一垂排除掉，不会让从手跟着垂。

---

## 1. 启动前准备（三个终端）

**终端 A — 从手机械臂服务端**（常驻，先起）
```bash
cd /home/iml/angelliuanqi/dobot_xtrainer/dobot_xtrainer-master
/home/iml/miniconda3/envs/x_trainer/bin/python -u experiments/launch_nodes.py
```
- 启动时两条 Nova 会使能、夹爪各开合一次（正常现象）。
- 看到 `Starting robot server on port 6001` 即就绪；空闲时打印 `Timeout in Robot
  Server` 属**正常**（在等客户端连接）。
- ⚠️ 首次测试建议先把从手降速：编辑 `dobot_control/robots/dobot.py` 里
  `SpeedFactor(20)` 改小（如 `SpeedFactor(5)`），改后重启本终端。

**终端 B — openpi 策略服务端**（VLA 推理）
- 按你平时跑 `client_xtrainer_dual.py` 的方式启动 openpi websocket 服务端。
- 默认连接地址见主脚本 `--host`（`member.aicloud.szu.edu.cn:11443/...`）。

**主手 leader arm**：上电、串口就绪（`/dev/ttyACM0`、`/dev/ttyACM1`）。

---

## 2. 运行接管脚本（终端 C）

```bash
cd /home/iml/angelliuanqi/dobot_xtrainer/dobot_xtrainer-master
/home/iml/miniconda3/envs/x_trainer/bin/python -u -m experiments.client_xtrainer_intervention
```

常用参数（均有默认值，按需覆盖）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--control-hz` | `10.0` | 控制频率，首测建议保持低速 |
| `--align-threshold-rad` | `0.45` | 对齐门限（主从最大关节差），大致对齐即可 |
| `--handoff-settle-ms` | `400` | 交还/解锁后握稳判定时长 |
| `--exe-chunk` | `25` | 每个 VLA 动作块执行前几帧 |
| `--prompt` | 见脚本 | 任务指令 |
| `--host` / `--port` | 见脚本 | openpi 策略服务端地址 |

启动后终端会打印命令帮助和当前状态。**手放急停旁**。

---

## 3. 完整操作流程

### 状态机
```
VLA_CONTROL  --(键 i)-->  HUMAN_ALIGN  --(键 c, 达标)-->  HUMAN_CONTROL
     ^                                                          |
     |                                                     (键 g)
     +----------------  HANDOFF_BACK  <-------------------------+
任意态 --(键 e / 限位 / 通信异常)--> EMERGENCY_STOP
```

### 一次接管的完整步骤

1. **VLA 自主控制中**。默认主手锁定，别碰主手。看着机器人执行。
2. **发现插不进** → 终端输入 **`i`** + 回车。
   系统立即停 VLA、清空剩余动作，从手保持不动，进入 HUMAN_ALIGN。
3. **短按黄按钮解锁主手** → 握着主手，移动它去和从手当前姿态**大致对齐**。
   终端实时打印「主从最大关节差」，降到 **0.45 rad** 以内即达标（不用很精确）。
4. **短按黄按钮锁定主手**（定住，看差值稳定达标）。
5. 终端输入 **`c`** + 回车 → 系统校验达标，进入 HUMAN_CONTROL。
   此时从手**仍不动**，等你解锁。
6. **短按黄按钮解锁主手，握稳别动** → 系统检测到解锁并握稳约 0.5 秒后**自动锚定起点**，
   打印「已检测主手解锁并握稳，锚定起点，开始增量跟随」。
7. **握着主手遥操作**完成插入。从手 1:1 跟随你的相对移动，夹爪跟随主手开合。
8. 完成后：**短按黄按钮锁定主手**（防止松手垮），终端输入 **`g`** + 回车 → 交还。
   系统保持位置 settle → 读最新观测 → 重新调用 VLA → 回到 VLA_CONTROL，
   由 VLA 从「插销已插入」的真实状态继续后续任务。
9. 一个任务里可多次接管（第 2~8 步重复），每次有独立 intervention_id。
10. 任务完成：VLA_CONTROL 下输入 **`s`**（成功）或 **`q`**（退出）。

### 急停
任意时刻输入 **`e`** + 回车立即停机（红灯）。

---

## 4. 分级自检脚本（真机联调前用，变量最少）

`teleop_selftest.py` 分档验证主手与从手，**不接 openpi**：

```bash
# 档位1：只读主手，不动任何机械臂（零风险）。加 --unlock 松扭矩好徒手掰动验证读数
python -m experiments.intervention.teleop_selftest --unlock

# 黄按钮测试：短按黄按钮验证解锁/锁定切换
python -m experiments.intervention.teleop_selftest --button-test

# 档位2：连从手（需终端A的 launch_nodes），只读、从手不动，看主从对齐差值
python -m experiments.intervention.teleop_selftest --with-follower --unlock

# 档位3：真机低速跟随（⚠️ 从手会动）。走完整"对齐→解锁握稳自动锚定→增量跟随"
python -m experiments.intervention.teleop_selftest --with-follower --drive
```

夹爪读数诊断（读数异常时用）：
```bash
python -m experiments.intervention.gripper_diag
```

（`python` 均指 `/home/iml/miniconda3/envs/x_trainer/bin/python`）

---

## 5. 已知注意事项 / 排错

- **主手一直锁着、黄按钮没反应**：接管脚本已内置黄按钮监听线程（`enable_button_monitor`），
  正常应可切换。若无反应，先跑 `--button-test` 单独验证黄按钮。
- **脚本异常退出后再启动报 `Failed to set torque mode for Dynamixel ID 11/18`**：
  上个进程没释放串口。查 `lsof /dev/ttyACM0 /dev/ttyACM1`，`kill` 残留 python 进程后重试。
  **不要用 `timeout` 跑这些脚本**（卡在硬件读取时对 SIGTERM 响应不及，会留僵尸占串口）。
- **对齐怎么都进不了 0.45**：某个关节差太多，解锁主手重点调那个关节再锁定。门限可用
  `--align-threshold-rad` 放宽，但别太大（进入跟随第一步仍受 0.9 rad 单步限幅保护）。
- **进入遥操作从手猛跳**：不应发生（增量映射 + 解锁后锚定）。若出现，检查是否在锁定态
  就锚定了、或 settle 时间太短没握稳。
- **交还前务必先锁主手**：否则按 g 后松手主手会垮。

---

## 6. 安全底线

- 全程**手放急停旁**，异常随时按 `e` 或物理急停。
- VLA 动作和人工动作都经过**同一套 Safety Filter**（关节软限位、工作空间限位、夹爪限幅、
  单步增量限幅、NaN/Inf 检查）。触发限位会停机亮红灯。
- 接管期间**从手绝不追主手**（插销卡住时乱走危险）：HUMAN_ALIGN 从手保持不动，只有
  HUMAN_CONTROL 下才跟随，且是增量跟随。
- 首次真机务必**低速**（`launch_nodes` 侧 SpeedFactor 调低 + `--control-hz` 保持低）。
