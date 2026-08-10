"""XTrainer VLA 推理 + 人工接管 + 安全交还 客户端（独立脚本）。

与 client_xtrainer_dual.py 并列，不改动后者。本脚本在 VLA 推理链路外增加一套
控制权切换状态机（见 /home/iml/.claude/plans/cuddly-munching-eagle.md）：

    IDLE --(r 复位并开始)--> VLA_CONTROL
    VLA_CONTROL --(i)--> HUMAN_ALIGN --(对齐达标 + c)--> HUMAN_CONTROL
    HUMAN_CONTROL --(g)--> HANDOFF_BACK --(清旧动作/等稳定/重新推理)--> VLA_CONTROL
    任意控制态 --(s 存本条 / q 丢本条)--> IDLE   （连续录制，不退出）
    任意态 --(e / 限位 / 通信异常)--> EMERGENCY_STOP（终止）；x = 收工优雅退出

接管设备：Dynamixel leader arm（主手）。触发：键盘（输字母+回车）。
接管期间暂停 VLA 推理。接管进入要求人先手动对齐（避免主从姿态差大时从手猛跳）。

【连续录制】一进程录多条 episode，只有按 s 的成功条落盘；q/e/x/Ctrl-C 一律丢弃。
    每条开始（r）先 reset_to_start 复位。IDLE 是 episode 之间的暂停枢纽。

【实施进度】阶段1-5 完成：状态机（阶段1）、三态切换+增量映射（阶段2）、接管开始
    清空队列+钉住位置（阶段3）、完整安全交还7+1步+首帧大增量保护（阶段4）、
    VLA 历史/旧结果处理注释（阶段5：本项目 openpi 无状态，reset_history /
    invalidate_pending 均 no-op，见 vla_adapter.py 模块 docstring）。
    阶段6：干预日志（RolloutRecorder 集成，扩展字段：control_mode / action_source /
    intervention_active / intervention_id / proposed_vla_action / human_action /
    executed_action，episode meta 记录接管事件）。
    阶段7：异常兜底 —— VLA 推理失败/超时、从手 ZMQ 通信故障、NaN/Inf、录制写盘
    故障、主手瞬时读取失败，均在合适层级捕获：可恢复的（对齐期主手读失败）跳过本
    周期，不可恢复的（推理/通信故障）先 _hold_safe 冻结再 _emergency 停机退出。
    主循环有最后一道 try 兜底，急停路径本身防二次抛异常（_hold_safe / _emergency）。
    待实现：真机完整测试（阶段8）。

【真机低速】务必先在 launch_nodes 侧把 SpeedFactor 调低，并用 --control_hz 降频。
所有动作下发集中在 _send() 单一出口，VLA 与人工动作共用同一 SafetyFilter。

运行前提：
    1) 另一终端启动从手服务端：python experiments/launch_nodes.py
    2) 启动 openpi 策略服务端（websocket）
    3) leader arm（主手）上电、串口就绪（dobot_settings.ini 配好）
"""
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "third_party"))

import time

import numpy as np
import tyro

from dobot_control.env import RobotEnv
from dobot_control.robots.robot_node import ZMQClientRobot

# 复用纯 VLA 脚本的 I/O 与安全实现，不重写
from experiments.client_xtrainer_dual import (
    start_cameras, build_observation, reset_to_start, to_ws, fresh_obs,
    LEFT_GRIPPER_IDX, RIGHT_GRIPPER_IDX, STATE_DIM,
    clip_gripper, move_slowly,
)
from experiments.rollout_recorder import RolloutRecorder, apply_gripper_from_action

from experiments.intervention.control_state_machine import (
    ControlStateMachine, ControlMode)
from experiments.intervention import intervention_manager as im
from experiments.intervention.intervention_manager import InterventionManager
from experiments.intervention.safety_filter import SafetyFilter
from experiments.intervention.teleop_adapter import TeleopAdapter
from experiments.intervention.vla_adapter import VLAAdapter

# 双臂都参与下发
FLAG_BOTH = np.array([1, 1])

# 只录「从臂在动」的动作来源；其余(align_hold/handoff_settle 等保持不动帧)不录。
# 见 _send()：从臂不动的过渡帧动作恒定，是训练垃圾数据，跳过录制。
RECORDED_SOURCES = ("vla", "human")

# 14 维里的 12 个手臂关节索引(排除夹爪 6/13)，用于死静止判断只比关节。
_ARM_JOINT_IDX = [k for k in range(14) if k not in (LEFT_GRIPPER_IDX, RIGHT_GRIPPER_IDX)]


@dataclass
class Args:
    # ---- 策略服务端（openpi websocket）----
    host: str = "https://member.aicloud.szu.edu.cn:11443/inf-app/a20575769530593280343986/"
    port: int | None = None
    api_key: str | None = None
    prompt: str = "Mating assembly of yellow male pin and blue female sleeve."

    # ---- 从手机械臂服务端（本项目 ZMQ）----
    robot_port: int = 6001
    hostname: str = "127.0.0.1"

    state_mode: Literal["joint", "eef"] = "joint"
    image_height: int = 224
    image_width: int = 224

    # ---- 动作块执行 ----
    exe_chunk: int = 25
    # 低速默认：真机接管首测建议 8~12Hz，配合 launch_nodes 侧低 SpeedFactor
    control_hz: float = 10.0
    num_steps: int = 9000

    # ---- 人工接管（本脚本恒启用）----
    enable_human_intervention: bool = True
    # HUMAN_ALIGN 对齐门限：主从最大单关节差。真机实测徒手对齐到 0.1rad(5.7°)不现实
    # (顾此失彼，0.33 反而调到 0.43)，放宽到 0.45rad(~26°)。防猛跳的真正兜底是进入
    # 跟随后 servo_action_check 的 0.9rad 单步限幅，门限只做粗筛。
    align_threshold_rad: float = 0.45
    handoff_settle_ms: float = 400.0     # 交还时保持当前位姿的 settle 时长（速度不可信，用固定保持）
    key_debounce_ms: float = 50.0

    # 工作空间 Z 下限（mm），沿用纯 VLA 脚本
    left_z_min: float = 30.0
    right_z_min: float = 30.0

    # 首帧大增量保护（交还后重新推理的第一帧可能与人工结束位姿差很大）
    large_delta_rad: float = 0.5  # 首帧关节增量门限（rad），超过则 move_slowly
    confirm_large_delta: bool = False  # 接管脚本有 stdin 监听线程，关闭交互式确认（同纯 VLA 录制模式）
    # VLA 动作单步增量限幅（rad）：防 VLA 抽风输出跳变很大但仍在绝对限位内的 action，
    # 单帧猛弹。每个手臂关节本步增量裁到 ±该值。真机 VLA 正常单步中位<1°、P90~4°，
    # 设 0.3rad(~17°) 远宽于正常、只拦异常大跳。设 0 关闭（退回旧行为，不推荐）。
    vla_max_step_rad: float = 0.3

    # no-op 占位：本项目 VLA 无状态，交还不需要真正 reset history（见 vla_adapter）
    reset_vla_history_after_intervention: bool = True

    # ---- 人工接管数据录制（专属固定目录）----
    # record 默认 True：因为只有按 s 的成功条才落盘，q/x/e/Ctrl-C 全丢弃，默认开录
    # 无副作用（不会产生垃圾目录），省得每次忘加 --record。彻底不录用 --no-record。
    record: bool = True
    # 固定存到 <仓库根>/datasets/human_intervention_data/，独立于纯 VLA 的 my_task_rollout。
    save_data_path: str = str(Path(__file__).parent.parent.parent) + "/datasets/"
    project_name: str = "human_intervention_data"
    record_queue_size: int = 32
    writer_threads: int = 2
    # 死静止帧过滤：相邻录制帧「关节位移 < static_joint_eps 且 夹爪变化 < static_gripper_eps」
    # 视作没动，不录（省掉遥操作/推理里手停住那几秒的冗余帧）。与上一"已录帧"比，不是上一
    # 下发帧，故恢复移动的首帧不会被漏。设 0 关闭过滤。真机实测死静止段位移≈0.0000。
    static_joint_eps: float = 0.002      # rad(~0.11°)
    static_gripper_eps: float = 0.02     # 夹爪归一化[0,1]
    # 按 s 存盘成功后自动生成带 0/1 接管标注的回放视频(replay_labeled.mp4)。
    # 在 IDLE 暂停态生成，阻塞几秒；失败不影响数据。--no-auto-video 关闭。
    auto_video: bool = True


class InterventionRuntime:
    """组装状态机 + 三个适配器 + 安全过滤，驱动接管版主循环。

    单一下发出口 _send()：任何 env.step 都经此，保证「任意时刻只有一个动作来源
    写机器人」，且 VLA 与人工动作共用同一 SafetyFilter。
    """

    def __init__(self, args: Args, env: RobotEnv, vla: VLAAdapter,
                 teleop: TeleopAdapter, safety: SafetyFilter, mgr: InterventionManager,
                 recorder: Optional[RolloutRecorder] = None):
        self.args = args
        self.env = env
        self.vla = vla
        self.teleop = teleop
        self.safety = safety
        self.mgr = mgr
        self.sm = ControlStateMachine()
        self.recorder = recorder

        self.last_action: Optional[np.ndarray] = None  # 上一帧实际下发值
        self.obs: Dict[str, Any] = {}
        self.dt = 1.0 / args.control_hz

        # 接管事件记录（用于 episode 结束时写入 meta.json）
        self.intervention_events: list[Dict[str, Any]] = []
        self._current_intervention_start_step: Optional[int] = None
        self.step_count = 0  # 当前 episode 的总控制步(含不录的保持帧)
        # 死静止过滤：记上一条「真正录进去」的动作，用于判断当前帧相对它有没有动。
        # 必须与"上一录帧"比而非"上一下发帧"，否则停住几秒后恢复移动的首帧会被误判为没动。
        self._last_recorded_action: Optional[np.ndarray] = None

    def _is_static(self, action: np.ndarray) -> bool:
        """当前动作相对「上一条已录帧」是否死静止（关节和夹爪都几乎没动）。

        与上一"已录帧"比而非上一"下发帧"：这样一段停住的帧全部被判静止跳过，而恢复
        移动的首帧因为和"停之前那帧"比、位移够大，不会被误判漏掉。eps=0 时永不静止。
        """
        if self._last_recorded_action is None:
            return False   # 本条第一帧一定录
        if self.args.static_joint_eps <= 0:
            return False   # 关闭过滤
        a = np.asarray(action, dtype=np.float32)
        prev = self._last_recorded_action
        joint_move = float(np.abs(a[_ARM_JOINT_IDX] - prev[_ARM_JOINT_IDX]).max())
        grip_move = max(abs(float(a[LEFT_GRIPPER_IDX] - prev[LEFT_GRIPPER_IDX])),
                        abs(float(a[RIGHT_GRIPPER_IDX] - prev[RIGHT_GRIPPER_IDX])))
        return (joint_move < self.args.static_joint_eps
                and grip_move < self.args.static_gripper_eps)

    def _rec_frame(self) -> int:
        """当前已录制帧数(= 下一个将写入的 pkl 帧号)。

        intervention_events 的 start_step/end_step 用这个而非 step_count：因为不动帧
        不录、被跳过，用录制帧号才能和实际落盘的 observation/<n>.pkl 一一对应。
        """
        if self.recorder is not None:
            return self.recorder.frame_count
        return self.step_count

    # ---------- 单一下发出口 ----------
    def _send(self, action: np.ndarray, action_source: str = "unknown",
              proposed_vla_action: Optional[np.ndarray] = None,
              human_action: Optional[np.ndarray] = None) -> None:
        """唯一 env.step 出口。调用方必须已过 SafetyFilter。

        action_source: 动作来源标签（"vla" / "human" / "align_hold" / "handoff_settle"）
        proposed_vla_action: VLA 原始推理输出（接管期记录"如果不接管会做什么"）
        human_action: 人工遥操作输入（仅 HUMAN_CONTROL 有值）
        """
        # 只录「从臂在动」的帧：vla(VLA自主) / human(人遥操)。其余都是从臂保持不动的
        # 过渡帧——对齐期搬主手(align_hold)、锚定前等待、异常保持、交还 settle(handoff_settle)
        # ——从臂钉着不动、动作恒定，是训练垃圾数据，一律不录（RECORDED_SOURCES 白名单）。
        # 跳过 add_frame 的帧不占 recorder 帧号，故保留帧天然连续编号(0,1,2,...)。
        # 死静止过滤：即便来源是 vla/human，若相对上一录帧关节和夹爪都几乎没动
        # （遥操作/推理里手停住那几秒），也不录——纯冗余帧会让策略学到"倾向不动"。
        record_this = action_source in RECORDED_SOURCES and not self._is_static(action)
        # 先记录（obs 此刻仍是施加 action 之前的状态，与纯 VLA 脚本时序一致）
        if record_this and self.recorder is not None and self.recorder.recording:
            # 扩展 obs 字段：接管状态、动作来源、intervention_id
            extended_obs = self.obs.copy()
            extended_obs.update({
                "control_mode": self.sm.mode.name,
                "action_source": action_source,
                "intervention_active": self.sm.mode in (ControlMode.HUMAN_ALIGN,
                                                        ControlMode.HUMAN_CONTROL,
                                                        ControlMode.HANDOFF_BACK),
                "intervention_id": self.mgr.intervention_id,
                # is_human: 显式 0/1 标签，1=人接管(human)、0=VLA自主(vla)。等价于
                # action_source=="human"，但存成 int 方便下游训练直接当监督信号读。
                "is_human": int(action_source == "human"),
                "proposed_vla_action": proposed_vla_action,
                "human_action": human_action,
                "executed_action": action.copy(),
            })
            # 相机帧从全局读（与纯 VLA 脚本一致）
            from experiments.client_xtrainer_dual import image_top, image_left, image_right
            if image_top is None or image_left is None or image_right is None:
                raise RuntimeError("Camera frames not ready yet")
            self.recorder.add_frame(extended_obs, action, (image_top, image_left, image_right))
            # 更新"上一录帧"基准（死静止判断用），只在真正录了才更新
            self._last_recorded_action = np.asarray(action, dtype=np.float32).copy()

        # 再下发
        self.obs = self.env.step(action, FLAG_BOTH)
        # 读回夹爪恒为 1.0，用下发值覆写（与采集/纯VLA一致）
        self.obs["joint_positions"][LEFT_GRIPPER_IDX] = action[LEFT_GRIPPER_IDX]
        self.obs["joint_positions"][RIGHT_GRIPPER_IDX] = action[RIGHT_GRIPPER_IDX]
        self.last_action = np.asarray(action, dtype=np.float32).copy()
        self.step_count += 1

    def _hold(self) -> None:
        """保持当前位姿：重复下发 last_action（本项目无原生 hold_position）。"""
        if self.last_action is not None:
            self._send(self.last_action, action_source="align_hold",
                      proposed_vla_action=None, human_action=None)

    def _hold_safe(self) -> None:
        """急停前的兜底保持：尽力冻结当前位姿，但绝不再抛异常。

        与 _hold 的区别：_hold 会因 env.step 通信故障再抛，而急停路径上通信可能
        正是故障源，所以这里吞掉异常——目的只是「尽量别继续动」，停机由 _emergency 负责。
        """
        try:
            self._hold()
        except Exception as e:  # noqa: BLE001
            print(f"[intervention][WARN] 急停前保持位姿失败（通信可能已断）: {e!r}")

    def _emergency(self, why: str) -> None:
        """转 EMERGENCY_STOP 并尝试停机。急停本身也要防异常：通信已断时
        trigger_protection_stop 的 set_do_status 可能再抛，不能让它盖住原始故障。
        """
        print(f"[intervention][EMERGENCY] {why}")
        # 幂等：已在急停态就不重复转移（transition_to 对同态是 no-op，这里显式记一笔原因）
        if self.sm.mode != ControlMode.EMERGENCY_STOP:
            self.sm.transition_to(ControlMode.EMERGENCY_STOP)
        try:
            self.safety.emergency_stop()   # 红灯 + 停机
        except Exception as e:  # noqa: BLE001 - 停机兜底不得再抛
            print(f"[intervention][EMERGENCY][WARN] 停机指令下发失败（通信可能已断）: {e!r}")
        # 记录急停事件（若正处于一次接管中，补一条结束事件，便于日志还原）
        if self._current_intervention_start_step is not None:
            self.intervention_events.append({
                "intervention_id": self.mgr.intervention_id,
                "start_step": self._current_intervention_start_step,
                "end_step": self._rec_frame(),
                "start_mode": "VLA_CONTROL",
                "end_mode": "EMERGENCY_STOP",
                "aborted": True,
                "reason": why,
            })
            self._current_intervention_start_step = None

    def _sleep_rest(self, t0: float) -> None:
        rest = self.dt - (time.perf_counter() - t0)
        if rest > 0:
            time.sleep(rest)

    # ---------- 各状态一步 ----------
    def _step_vla(self) -> None:
        """VLA_CONTROL 一步：队列空则推理补队，取一帧过滤下发。允许中途接管。"""
        # 接管请求优先于本步动作：确保 chunk 执行中途可立即停 VLA（验收测试2）
        if self._maybe_enter_intervention():
            return

        if not self.vla.has_actions():
            # VLA 推理异常/超时（WebSocket 断开、服务端错误、返回 NaN 等）：不冒然下发，
            # 保持当前位姿并急停（方案 §8 通信超时）。推理只在队列空时发生，此处捕获即可。
            try:
                observation = build_observation(self.env, self.args, self.last_action)
                chunk = self.vla.predict(observation)
            except Exception as e:  # noqa: BLE001
                print(f"[VLA][ERROR] 推理失败: {e!r}")
                self._hold_safe()
                self._emergency(f"VLA 推理失败: {e!r}")
                return
            self.vla.fill_queue(chunk, self.args.exe_chunk)
            print(f"[VLA] 新 chunk 入队 {self.vla.queue_len()} 帧")

        action = self.vla.pop_action()
        if action is None:
            return
        try:
            # 传 last_action：VLA 动作也过单步增量限幅，防 VLA 抽风输出大跳单帧猛弹
            safe, triggered = self.safety.filter_vla_action(action, self.last_action)
        except ValueError as e:
            # NaN/Inf 或形状异常：filter 内 _finite_or_raise 抛 ValueError → 急停
            print(f"[VLA][ERROR] 动作过滤异常: {e!r}")
            self._hold_safe()
            self._emergency(f"VLA 动作异常: {e!r}")
            return
        if triggered:
            self._emergency("VLA 动作触发限位")
            return
        # VLA_CONTROL: proposed_vla_action 记 VLA 原始输出(限幅前)，executed=safe(限幅后)
        self._send(safe, action_source="vla", proposed_vla_action=action, human_action=None)

    def _step_align(self) -> None:
        """HUMAN_ALIGN 一步：从手保持不动，打印主从差值，等操作员对齐后按 c。"""
        self._hold()  # 从手保持在接管瞬间的姿态，不响应主手（env.step 故障由主循环兜底急停）
        # 读主手算差值只用于显示：主手瞬时读取失败（对齐期尚未真正遥操）不应急停整场，
        # 跳过本周期显示即可，从手仍由上面的 _hold 冻结（对齐尚未开始，无安全风险）。
        follower = np.asarray(self.obs["joint_positions"], dtype=np.float32)
        try:
            delta = self.teleop.pose_delta_to(follower)
        except Exception as e:  # noqa: BLE001 - 仅显示用，读失败跳过本周期
            print(f"[ALIGN][WARN] 读主手失败，跳过本周期差值显示: {e!r}")
            return
        aligned = delta < self.args.align_threshold_rad
        flag = "✓达标" if aligned else "…继续摆主手"
        print(f"[ALIGN] 主从最大关节差 {delta:.3f} rad (门限 {self.args.align_threshold_rad}) {flag}")
        # HUMAN_ALIGN: hold 是 align_hold，无 VLA 推理（proposed=None），无 human_action
        # _hold() 内部调 _send 时已传 action_source="align_hold"

    def _step_human(self) -> None:
        """HUMAN_CONTROL 一步：增量映射读主手目标 → 过滤 → 下发。executed == human。

        锚定时机（真机关键）：解锁主手会因重力垂一下，故不在按 c 的锁定态锚定，而是
        进入 HUMAN_CONTROL 后等操作员短按黄按钮解锁、并握稳 settle 时间，才自动 anchor。
        锚定前从手保持不动。anchor 后用增量映射：从手目标 = 从手起点 + 主手相对起点变化，
        进入瞬间零跳变，只跟随相对运动，对齐残留偏差被起点差吸收。
        """
        # 尚未锚定：等"解锁且握稳"再自动锚定，其间从手保持不动
        if not self.teleop.has_anchor():
            if self.teleop.unlocked_settled(self.args.handoff_settle_ms / 1000.0):
                follower = np.asarray(self.obs["joint_positions"], dtype=np.float32)
                self.teleop.anchor(follower)
                self.last_action = follower.copy()
                print("[HUMAN] 已检测主手解锁并握稳，锚定起点，开始增量跟随")
            else:
                self._hold()   # 等待解锁握稳，从手不动
            return

        try:
            target = self.teleop.mapped_action()
        except Exception as e:  # 遥操作失联：保持位姿，不重复最后指令（方案 §8）
            print(f"[HUMAN][WARN] 读主手失败，保持当前位姿: {e!r}")
            self._hold()
            return
        safe, triggered = self.safety.filter_human_action(target, self.last_action, FLAG_BOTH)
        if triggered:
            # 单步过大或限位：保持位姿并提示，不贸然下发；操作员可放慢或按 g 交还
            print("[HUMAN][WARN] 人工动作被安全过滤拦截，保持当前位姿")
            self._hold()
            return
        # HUMAN_CONTROL: human_action 就是 target，没有 VLA 推理（proposed=None），executed=safe
        self._send(safe, action_source="human", proposed_vla_action=None, human_action=target)

    def _step_handoff(self) -> None:
        """HANDOFF_BACK 完整 7 步安全交还（阶段4）：

        1. 锁主手扭矩（由操作员黄按钮控，程序不碰）；从手保持当前位姿不动
        2. 清空本地 VLA 动作队列 + 任何接管前产生的动作
        3. reset_history_if_supported() —— 本项目 VLA 无状态，no-op
        4. 等稳定：关节速度是假数据（load-bearing 事实1），用固定 settle 保持
        5. 读全新观测（禁止复用接管前 obs）
        6. 用新 obs 重新推理，新 chunk 入已清空队列
        7. 首帧大增量保护：chunk[0] 与当前位姿差太大则 move_slowly 插值过去
        8. 清增量映射起点，记录接管结束，转回 VLA_CONTROL

        主手扭矩由操作员黄按钮控制，程序不主动 lock（否则与黄按钮打架）。
        提示操作员在按 g 前已用黄按钮锁定主手（否则松开的主手会因重力垮下）。
        """
        print("[HANDOFF] 开始安全交还（确认已用黄按钮锁定主手）")

        # 步骤 1：主手扭矩由黄按钮控，不动；从手保持当前位姿（钉住人工结束位）
        # 步骤 2：清空接管前的旧动作
        dropped = self.vla.clear_action_queue()
        # 过期结果失效（本项目推理同步阻塞、接管期暂停推理，无飞行结果，no-op）
        self.vla.invalidate_pending()
        print(f"[HANDOFF] 已清空旧动作队列 {dropped} 帧")

        # 步骤 3：reset VLA history（本项目 VLA 无状态，no-op，见 vla_adapter）
        if self.args.reset_vla_history_after_intervention:
            did_reset = self.vla.reset_history_if_supported()
            if did_reset:
                print("[HANDOFF] VLA 历史已重置")
            # else: 本项目返回 False，静默跳过（日志已在阶段2注明是 no-op）

        # 步骤 4：等稳定。关节速度是假数据（dobot.py 用位置填充），无法用速度判稳，
        # 改用固定 settle 时长反复下发当前位姿（load-bearing 事实1，方案允许的兼容做法）
        settle_end = time.perf_counter() + self.args.handoff_settle_ms / 1000.0
        settle_count = 0
        while time.perf_counter() < settle_end:
            # settle 期间的 hold 标记为 handoff_settle（与 HUMAN_ALIGN 的 align_hold 区分）
            if self.last_action is not None:
                self._send(self.last_action, action_source="handoff_settle",
                          proposed_vla_action=None, human_action=None)
            time.sleep(self.dt)
            settle_count += 1
        print(f"[HANDOFF] settle 保持 {settle_count} 帧 ({self.args.handoff_settle_ms:.0f} ms)")

        # 步骤 5+6：读全新观测 + 重新推理。交还路径上任一步失败都不能把机械臂留在无人
        # 管的中间态（人已松手、主手可能已解锁），必须急停。整段包 try：
        #   - fresh_obs/get_obs 通信故障
        #   - predict WebSocket 断开/超时
        #   - 返回空 chunk / NaN
        try:
            # 步骤 5：读全新观测（禁止复用接管前 obs，确保 VLA 看到人工完成后的真实状态）
            self.obs = fresh_obs(self.env, self.last_action)
            # 步骤 6：用新 obs 重新推理，新 chunk 入已清空队列
            observation = build_observation(self.env, self.args, self.last_action)
            chunk = self.vla.predict(observation)
        except Exception as e:  # noqa: BLE001
            print(f"[HANDOFF][ERROR] 读观测或重新推理失败: {e!r}")
            self._hold_safe()
            self._emergency(f"交还时读观测/推理失败: {e!r}")
            return
        if chunk.shape[0] == 0:
            print("[HANDOFF][WARN] VLA 返回空 chunk，无法继续，转 EMERGENCY_STOP")
            self._hold_safe()
            self._emergency("交还后 VLA 推理返回空 chunk")
            return
        self.vla.fill_queue(chunk, self.args.exe_chunk)
        print(f"[HANDOFF] 基于最新状态重新推理，新 chunk {self.vla.queue_len()} 帧入队")

        # 步骤 7：首帧大增量保护（交还后人工结束位 vs VLA 首帧目标可能差很大，需防猛跳）
        # 只在 joint 模式下检查（eef 模式未实现）。逻辑对齐 client_xtrainer_dual.py:544-568。
        if self.args.state_mode == "joint":
            first = clip_gripper(chunk[0].astype(np.float32))
            delta = first - self.last_action
            # 左臂 6 关节 + 右臂 6 关节，夹爪不算（夹爪可瞬间开合）
            too_big = (max(abs(delta[0:6])) > self.args.large_delta_rad
                       or max(abs(delta[7:13])) > self.args.large_delta_rad)
            if too_big:
                max_l = max(abs(delta[0:6]))
                max_r = max(abs(delta[7:13]))
                print(f"[HANDOFF] 首帧关节增量过大：左臂 {max_l:.3f} rad, 右臂 {max_r:.3f} rad "
                      f"(门限 {self.args.large_delta_rad} rad)")
                if self.args.confirm_large_delta:
                    # 交互式确认（本脚本 stdin 已被监听线程占用，默认关闭）
                    ans = input("Type 'y' + Enter to move_slowly & continue, else EMERGENCY_STOP: ")
                    if ans.strip().lower() != 'y':
                        self._emergency("交还首帧大增量，操作员拒绝")
                        return
                print("[HANDOFF] 用 move_slowly 插值到首帧目标（防猛跳）...")
                # move_slowly 内部会 env.step，也需要记录
                # 为简化，先不记录插值内部的每小步（100步会爆日志），只记录起点→终点这一大步
                # TODO: 如果需要完整记录插值轨迹，需在 move_slowly 内部也调 recorder
                move_slowly(self.env, self.last_action, first, max_steps=100)
                self.last_action = first
                self.obs = fresh_obs(self.env, self.last_action)
                # 首帧已由 move_slowly 走完，从队列里弹掉（否则会重复执行）
                self.vla.pop_action()
                print(f"[HANDOFF] move_slowly 完成，队列剩余 {self.vla.queue_len()} 帧")

        # 步骤 8：清增量映射起点，记录接管结束，转回 VLA_CONTROL
        self.teleop.clear_anchor()
        self.mgr.end_intervention()

        # 记录接管结束事件（用于 episode meta）
        if self._current_intervention_start_step is not None:
            self.intervention_events.append({
                "intervention_id": self.mgr.intervention_id,
                "start_step": self._current_intervention_start_step,
                "end_step": self._rec_frame(),
                "start_mode": "VLA_CONTROL",
                "end_mode": "HANDOFF_BACK",
            })
            self._current_intervention_start_step = None

        self.sm.transition_to(ControlMode.VLA_CONTROL)
        print("[HANDOFF] 交还完成，VLA 已从人工完成后的状态继续推理 -> VLA_CONTROL")


    # ---------- 接管请求处理 ----------
    def _maybe_enter_intervention(self) -> bool:
        """VLA_CONTROL 下检测到 i：立即停 VLA、清空所有旧动作、钉住当前位置，进 HUMAN_ALIGN。

        阶段3 的清空要点（下发链路已确认无隐藏缓存）：
          - 本地 VLA 动作队列：clear_action_queue() 清空 Python 队列。
          - ZMQ 下发：REQ-REP 同步，send 后即 recv，管道无积压（robot_node.py:135-136）。
          - Dobot ServoJ：send_data 不等回复但控制器无后续队列，执行完最后一帧即停。
          - 异步推理旧结果：本项目推理同步阻塞、接管期暂停推理，无飞行结果（invalidate_pending 为 no-op）。
        清空后**立即显式钉住当前实际位置**（不等下一周期），确保接管瞬间从手就停住，
        而不是继续走完最后半帧 ServoJ 到接管前的旧目标。

        不由程序解锁主手 —— 扭矩由操作员黄按钮控制。从手在 HUMAN_ALIGN 由 _step_align
        保持不动，绝不追主手（插销已卡住不能乱走）。
        """
        if self.mgr.peek() != im.CMD_INTERVENE:
            return False
        self.mgr.take()
        iid = self.mgr.begin_intervention()

        # 记录接管开始事件（用于 episode meta）
        self._current_intervention_start_step = self._rec_frame()  # 录制帧号,对应 pkl

        # 1) 清空本地 VLA 动作队列
        dropped = self.vla.clear_action_queue()
        # 2) 使任何飞行中的旧推理结果失效（本项目 no-op，接口对齐文档 §10）
        self.vla.invalidate_pending()
        # 3) 立即钉住当前实际位置：读真实关节，用它覆盖 last_action 后 hold，
        #    避免用"接管前最后一帧 VLA 目标"钉住（那可能还没走到、或正是插歪的位置）。
        #    ⚠️ 夹爪例外：机器人读回的夹爪恒为 1.0（dobot.py 硬编码假数据，见记忆），
        #    若直接用 get_obs 的夹爪钉住，会在按 i 的瞬间把夹爪强制张开、松掉夹持物。
        #    故夹爪维（6/13）保留上一帧实际下发值（真实夹持意图），只有关节用真实读回。
        try:
            cur = np.asarray(self.env.get_obs()["joint_positions"], dtype=np.float32)
            if self.last_action is not None:
                cur[LEFT_GRIPPER_IDX] = self.last_action[LEFT_GRIPPER_IDX]
                cur[RIGHT_GRIPPER_IDX] = self.last_action[RIGHT_GRIPPER_IDX]
            self.last_action = cur.copy()
            self._hold()
        except Exception as e:
            print(f"[VLA->ALIGN][WARN] 钉住当前位置失败，沿用 last_action: {e!r}")

        self.sm.transition_to(ControlMode.HUMAN_ALIGN)
        print(f"[VLA->ALIGN] 接管请求 id={iid}，已停 VLA、丢弃剩余动作 {dropped} 帧、钉住当前位置")
        print("[VLA->ALIGN] 请短按黄按钮解锁主手 → 握主手对齐从手 → 短按黄按钮锁定 → 按 c 确认")
        return True

    def _handle_global_command(self, cmd: str) -> bool:
        """处理全局命令(e/x/s/q/r)。返回 False 表示应退出主循环(e/x)。

        连续录制语义：
          s = 本条成功 -> 存盘 -> 回 IDLE 暂停（不退出）
          q = 本条放弃 -> 丢弃不存 -> 回 IDLE 暂停（不退出）
          r = IDLE 下复位并开始下一条
          e = 急停停机 -> 终止程序
          x = 收工优雅退出（当前条丢弃不存）
        """
        if cmd == im.CMD_EMERGENCY:
            self._end_or_discard_episode(success=False, reason="emergency", discard=True)
            self._emergency("操作员急停")
            return False
        if cmd == im.CMD_EXIT:
            print("[intervention] 操作员收工退出（当前条不保存）")
            self._end_or_discard_episode(success=False, reason="operator_exit", discard=True)
            return False
        if cmd == im.CMD_SUCCESS:
            if self.sm.mode == ControlMode.IDLE:
                print("[intervention] 暂停态下 s 无效（无进行中的 episode）；摆好工件按 r 开始")
            else:
                # 本条成功：存盘 -> 回 IDLE。先清接管态（若在接管中按的 s）。
                self._cleanup_intervention_if_active(end_mode="SUCCESS")
                self._end_or_discard_episode(success=True, reason="operator_success", discard=False)
                self._enter_idle()
            return True
        if cmd == im.CMD_QUIT:
            if self.sm.mode == ControlMode.IDLE:
                print("[intervention] 暂停态下 q 无效；收工请按 x")
            else:
                # 本条放弃：丢弃不存 -> 回 IDLE。
                self._cleanup_intervention_if_active(end_mode="ABORTED")
                self._end_or_discard_episode(success=False, reason="operator_quit", discard=True)
                self._enter_idle()
            return True
        if cmd == im.CMD_START:
            if self.sm.mode == ControlMode.IDLE:
                self._start_new_episode()
            else:
                print(f"[intervention] {self.sm.mode.name} 态下 r 无效（已在录制中）")
            return True
        return True

    # ---------- episode 生命周期（连续录制）----------
    def _cleanup_intervention_if_active(self, end_mode: str) -> None:
        """按 s/q 时若正处于接管中（对齐/遥操/交还），补记接管结束事件并清理接管态。

        锁主手兜底：s/q 可能在遥操作中按下（主手已解锁），先锁一下防它松手垮下。
        """
        if self.sm.mode in (ControlMode.HUMAN_ALIGN, ControlMode.HUMAN_CONTROL,
                            ControlMode.HANDOFF_BACK):
            if self._current_intervention_start_step is not None:
                self.intervention_events.append({
                    "intervention_id": self.mgr.intervention_id,
                    "start_step": self._current_intervention_start_step,
                    "end_step": self._rec_frame(),
                    "start_mode": "VLA_CONTROL",
                    "end_mode": end_mode,
                    "aborted": (end_mode != "SUCCESS"),
                })
                self._current_intervention_start_step = None
            self.mgr.end_intervention()
            self.teleop.clear_anchor()
            try:
                self.teleop.lock()   # 防遥操中按 s/q 后主手松手垮下
            except Exception as e:  # noqa: BLE001
                print(f"[intervention][WARN] 结束本条时锁主手失败: {e!r}")

    def _end_or_discard_episode(self, success: bool, reason: str, discard: bool) -> None:
        """收尾当前 episode：discard=True 丢弃删目录不存；否则 end_episode 落盘。"""
        if self.recorder is None or not self.recorder.recording:
            return
        if discard:
            self.recorder.discard_episode(reason=reason)
        else:
            extra = {
                "final_state": self.sm.mode.name,
                # total_control_steps 含未录制的保持帧；实际落盘帧数见 meta 的 "frames"。
                # intervention_events 的 start/end_step 是录制帧号，对应 observation/<n>.pkl。
                "total_control_steps": self.step_count,
                "recorded_frames": self._rec_frame(),
                "intervention_events": list(self.intervention_events),
            }
            ep_dir = self.recorder.end_episode(success=success, reason=reason, extra_meta=extra)
            print(f"[recorder] 已保存本条，控制步 {self.step_count}，"
                  f"录制帧 {self._rec_frame()}，"
                  f"{len(self.intervention_events)} 次接管")
            # 自动生成带 0/1 接管标注的回放视频（存盘后、IDLE 暂停态，阻塞几秒无妨）。
            # 视频失败不影响数据本身，包 try 兜住。fps 对齐 control_hz。
            if self.args.auto_video and ep_dir is not None:
                try:
                    from scripts.replay_intervention import render_labeled_video
                    out = render_labeled_video(ep_dir, fps=self.args.control_hz, verbose=False)
                    print(f"[recorder] 已自动生成标注视频: {out}")
                except Exception as e:  # noqa: BLE001
                    print(f"[recorder][WARN] 自动生成视频失败（数据已存,不影响）: {e!r}")

    def _enter_idle(self) -> None:
        """回暂停态：清本条计数/事件，等操作员摆好工件按 r 开始下一条。"""
        self.sm.transition_to(ControlMode.IDLE)
        self.intervention_events = []
        self._current_intervention_start_step = None
        self.step_count = 0
        print("[intervention] -> IDLE 暂停态。摆好工件后按 r 复位并开始下一条；收工按 x")

    def _start_new_episode(self) -> None:
        """IDLE 下按 r：锁主手 -> 复位 -> 读初始 obs -> start_episode -> 进 VLA_CONTROL。"""
        print("[intervention] 复位中…（请勿触碰机械臂）")
        try:
            self.teleop.lock()   # 复位期间锁主手，防其乱动
        except Exception as e:  # noqa: BLE001
            print(f"[intervention][WARN] 复位前锁主手失败: {e!r}")
        reset_to_start(self.env)
        # 初始 last_action：拍照位关节 + 夹爪张开（与首条一致）
        obs0 = self.env.get_obs()
        la = np.asarray(obs0["joint_positions"], dtype=np.float32)
        la[LEFT_GRIPPER_IDX] = 1.0
        la[RIGHT_GRIPPER_IDX] = 1.0
        self.last_action = la
        self.obs = fresh_obs(self.env, la)
        self._last_recorded_action = None   # 死静止基准清零，本条第一帧必录
        if self.recorder is not None:
            self.recorder.start_episode()
        self.sm.transition_to(ControlMode.VLA_CONTROL)
        print("[intervention] 复位完成，开始录制 -> VLA_CONTROL")

    def _handle_state_command(self, cmd: str) -> None:
        """处理与状态相关的命令：c(确认对齐)、g(交还/放弃)。"""
        mode = self.sm.mode
        if cmd == im.CMD_CONFIRM_ALIGN and mode == ControlMode.HUMAN_ALIGN:
            follower = np.asarray(self.obs["joint_positions"], dtype=np.float32)
            try:
                delta = self.teleop.pose_delta_to(follower)
            except Exception as e:  # noqa: BLE001 - 读主手失败：拒绝放行，留在对齐态
                print(f"[ALIGN][WARN] 确认对齐时读主手失败，请重试 c: {e!r}")
                return
            if delta < self.args.align_threshold_rad:
                # 对齐达标：只转态，不在此锚定。因为此刻主手是锁定态，解锁会因重力垂一下，
                # 起点必须在解锁并握稳后再锚（见 _step_human），否则那一垂会被增量映射跟出去。
                self.teleop.clear_anchor()
                self.last_action = follower.copy()
                self.sm.transition_to(ControlMode.HUMAN_CONTROL)
                print(f"[ALIGN->HUMAN] 对齐达标 {delta:.3f} rad，进入人工控制")
                print("[ALIGN->HUMAN] 请短按黄按钮【解锁】主手并握稳，系统会自动锚定起点后开始增量跟随；完成后按 g 交还")
            else:
                print(f"[ALIGN] 未达标 {delta:.3f} rad >= {self.args.align_threshold_rad}，继续对齐")
        elif cmd == im.CMD_GIVE_BACK:
            if mode == ControlMode.HUMAN_CONTROL:
                self.sm.transition_to(ControlMode.HANDOFF_BACK)
            elif mode == ControlMode.HUMAN_ALIGN:
                # 对齐中放弃接管：回 VLA。主手扭矩由操作员黄按钮管，程序不碰。
                # 记录接管结束事件（放弃）
                if self._current_intervention_start_step is not None:
                    self.intervention_events.append({
                        "intervention_id": self.mgr.intervention_id,
                        "start_step": self._current_intervention_start_step,
                        "end_step": self._rec_frame(),
                        "start_mode": "VLA_CONTROL",
                        "end_mode": "HUMAN_ALIGN",  # 对齐期放弃，未进 HUMAN_CONTROL
                        "aborted": True,
                    })
                    self._current_intervention_start_step = None
                self.mgr.end_intervention()
                self.sm.transition_to(ControlMode.VLA_CONTROL)
                print("[ALIGN->VLA] 放弃接管（请确认主手已锁定）")

    # ---------- 主循环 ----------
    def run(self) -> None:
        print(im.HELP_TEXT)
        print(f"[intervention] 初始状态 {self.sm.mode.name}，control_hz={self.args.control_hz}")
        print("[intervention] 主手扭矩由黄按钮控制（短按解锁/再短按锁定）。")
        print("[intervention] 连续录制：一进程录多条，只有按 s 的成功条会存盘。")
        print("[intervention] >>> 现在处于暂停态，摆好工件后按 r 复位并开始第一条 <<<")

        # num_steps 是「单条 episode」的控制步上限；IDLE 空转不占额度，每条从 0 计。
        t = 0
        while not self.sm.is_terminal():
            t0 = time.perf_counter()

            # 单条超时保护：一条 episode 跑太久，强制丢弃回 IDLE（防失控长跑）
            if self.sm.mode != ControlMode.IDLE and t >= self.args.num_steps:
                print(f"[intervention] 本条已达 num_steps={self.args.num_steps} 上限，丢弃回 IDLE")
                self._cleanup_intervention_if_active(end_mode="TIMEOUT")
                self._end_or_discard_episode(success=False, reason="num_steps", discard=True)
                self._enter_idle()
                t = 0
                continue

            # 命令分发。i(请求接管) 的处理内聚在 _step_vla -> _maybe_enter_intervention
            # 里（靠 peek），主循环在 VLA_CONTROL 态不能把 i take 走，否则 _step_vla
            # peek 不到、命令被静默丢弃（按 i 无反应的根因）。故 VLA_CONTROL 下 peek 到 i
            # 时跳过取用，留给 _step_vla；其他态的 i 无意义，正常取走并提示忽略。
            leave_i_for_step_vla = (self.mgr.peek() == im.CMD_INTERVENE
                                    and self.sm.mode == ControlMode.VLA_CONTROL)
            if not leave_i_for_step_vla:
                cmd = self.mgr.take()
                if cmd is not None:
                    if cmd == im.CMD_INTERVENE:
                        # 非 VLA_CONTROL 态按 i：忽略并提示（避免卡在 pending 无反馈）
                        print(f"[intervention] 当前 {self.sm.mode.name} 态忽略 i（仅 VLA_CONTROL 可请求接管）")
                    elif not self._handle_global_command(cmd):
                        break
                    else:
                        self._handle_state_command(cmd)

            if self.mgr.eof:
                print("[intervention] stdin 关闭，退出")
                break

            # IDLE 暂停态：不跑控制步、不查写盘，只慢速空转等命令(r/x)。t 不累加。
            if self.sm.mode == ControlMode.IDLE:
                time.sleep(0.05)
                continue

            # 录制写盘故障：writer 线程死掉/磁盘满时置位，立即急停（对齐纯 VLA 脚本行为）
            if self.recorder is not None and self.recorder.writer_failed:
                print(f"[intervention][ERROR] 录制写盘故障: {self.recorder.writer_error!r}")
                self._hold_safe()
                self._emergency(f"录制写盘故障: {self.recorder.writer_error!r}")
                break

            # 各状态一步。env.step / env.get_obs 的 ZMQ 通信故障、相机未就绪等未被
            # 各 _step_* 内部消化的异常，在此统一兜底急停：保持位姿、停机、退出循环，
            # 绝不把机械臂留在无人管的运动中（方案 §8 通信超时 / 验收测试9）。
            mode = self.sm.mode
            try:
                if mode == ControlMode.VLA_CONTROL:
                    self._step_vla()
                elif mode == ControlMode.HUMAN_ALIGN:
                    self._step_align()
                elif mode == ControlMode.HUMAN_CONTROL:
                    self._step_human()
                elif mode == ControlMode.HANDOFF_BACK:
                    self._step_handoff()
            except Exception as e:  # noqa: BLE001 - 主循环最后一道兜底
                print(f"[intervention][ERROR] 控制步异常 (mode={mode.name}): {e!r}")
                self._hold_safe()
                self._emergency(f"控制步异常 (mode={mode.name}): {e!r}")
                break

            self._sleep_rest(t0)
            # s/q 把状态切回了 IDLE：本条已结束，控制步计数归零，下一条重新计
            t = 0 if self.sm.mode == ControlMode.IDLE else t + 1

        print(f"[intervention] 主循环结束，末态 {self.sm.mode.name}")


def main(args: Args):
    start_cameras()

    robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = RobotEnv(robot_client)
    env.set_do_status([1, 0])
    env.set_do_status([2, 0])
    env.set_do_status([3, 0])
    print("robot init success...")

    # 不在此复位：复位由 IDLE 态按 r 时的 _start_new_episode 统一做（每条开始都复位）。
    uri = to_ws(args.host)
    print(f"Connecting to policy server {uri}"
          + (f":{args.port}" if args.port is not None else "") + " ...")
    vla = VLAAdapter(uri=uri, port=args.port, api_key=args.api_key)
    print("policy server connected.")

    teleop = TeleopAdapter(enable_button_monitor=True)
    print("leader arm (teleop) connected. 黄按钮监听已启动（短按解锁/锁定主手）。")

    safety = SafetyFilter(env, args)
    mgr = InterventionManager(debounce_ms=args.key_debounce_ms)
    mgr.start()

    # 录制器初始化（如果启用）。RolloutRecorder 只收 save_dir，故拼成
    # <save_data_path>/<project_name>/collect_data（与纯 VLA 脚本一致）。
    recorder = None
    if args.record:
        save_dir = os.path.join(args.save_data_path, args.project_name, "collect_data")
        recorder = RolloutRecorder(save_dir, queue_size=args.record_queue_size,
                                   writer_threads=args.writer_threads)
        print(f"[recorder] 已启用，存储路径 {save_dir}")

    runtime = InterventionRuntime(args, env, vla, teleop, safety, mgr, recorder=recorder)

    # 初始 last_action：拍照位关节 + 夹爪张开（首条按 r 复位后 _start_new_episode 会重置）
    obs0 = env.get_obs()
    last_action = np.asarray(obs0["joint_positions"], dtype=np.float32)
    last_action[LEFT_GRIPPER_IDX] = 1.0
    last_action[RIGHT_GRIPPER_IDX] = 1.0
    runtime.last_action = last_action
    runtime.obs = fresh_obs(env, last_action)

    try:
        runtime.run()
    finally:
        # 退出兜底。run() 内的 s/q/e/x 已收尾好当条 episode；此处只兜底极端情况
        # （异常/Ctrl-C 中断时仍有进行中的 episode）：一律丢弃不存（只存 s 成功条）。
        if recorder is not None:
            if recorder.recording:
                recorder.discard_episode(reason="process_exit")
            recorder.close()   # 停 writer 线程
        # 先停后台黄按钮监听线程再锁主手关串口，减少退出时 C++ 层收尾崩溃(核心已转储)
        try:
            teleop.stop_button_monitor()
        except Exception as e:
            print(f"[intervention] 停按钮监听失败: {e!r}")
        try:
            teleop.lock()
        except Exception as e:
            print(f"[intervention] 退出时锁主手失败: {e!r}")
        robot_client.close()
        print("Task finished / interfaces closed.")


if __name__ == "__main__":
    main(tyro.cli(Args))
