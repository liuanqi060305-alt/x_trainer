"""控制状态机：明确的 Enum 状态 + 合法转移校验。

用 Enum 而非多个布尔拼接，避免 "servo && !recording && intervening" 这类
互斥状态靠散落的标志维持、彼此打架。所有状态切换都经 transition_to()，
非法转移直接抛错，暴露控制流 bug 而不是让机器人进入未定义行为。

状态语义（见方案 cuddly-munching-eagle.md）：
    VLA_CONTROL     —— 机器人由 VLA 策略控制（默认态）
    HUMAN_ALIGN     —— 已请求接管，等待操作员把主手对齐到从手当前姿态
    HUMAN_CONTROL   —— 人工遥操作实时控制
    HANDOFF_BACK    —— 安全交还：停人工指令、清旧动作、等稳定、重新推理
    SUCCESS         —— 任务完成
    EMERGENCY_STOP  —— 急停 / 通信异常 / 限位触发（终态）

动作来源优先级：EMERGENCY_STOP > HUMAN_CONTROL > VLA_CONTROL。
"""
from enum import Enum, auto
from typing import Dict, Set


class ControlMode(Enum):
    VLA_CONTROL = auto()
    HUMAN_ALIGN = auto()
    HUMAN_CONTROL = auto()
    HANDOFF_BACK = auto()
    SUCCESS = auto()
    EMERGENCY_STOP = auto()


# 合法转移表。EMERGENCY_STOP 可从任意态进入，单列在 transition_to 里放行。
# 注意 HUMAN_ALIGN 允许直接回 VLA_CONTROL：操作员请求接管后又取消（按 g 放弃对齐）。
_ALLOWED: Dict[ControlMode, Set[ControlMode]] = {
    ControlMode.VLA_CONTROL: {
        ControlMode.HUMAN_ALIGN,
        ControlMode.SUCCESS,
    },
    ControlMode.HUMAN_ALIGN: {
        ControlMode.HUMAN_CONTROL,
        ControlMode.VLA_CONTROL,   # 放弃接管
    },
    ControlMode.HUMAN_CONTROL: {
        ControlMode.HANDOFF_BACK,
    },
    ControlMode.HANDOFF_BACK: {
        ControlMode.VLA_CONTROL,
    },
    # 终态无出边
    ControlMode.SUCCESS: set(),
    ControlMode.EMERGENCY_STOP: set(),
}


class IllegalTransition(RuntimeError):
    """尝试了不在 _ALLOWED 中的状态转移。"""


class ControlStateMachine:
    """持有当前 ControlMode，并对状态转移做合法性校验。

    只管理状态本身，不碰机器人 I/O —— 各状态的动作由主循环按 mode 分派。
    """

    def __init__(self, initial: ControlMode = ControlMode.VLA_CONTROL):
        self._mode = initial
        self._history = [initial]

    @property
    def mode(self) -> ControlMode:
        return self._mode

    @property
    def history(self):
        return list(self._history)

    def can_transition(self, target: ControlMode) -> bool:
        if target == ControlMode.EMERGENCY_STOP:
            return True  # 急停随时可进
        return target in _ALLOWED.get(self._mode, set())

    def transition_to(self, target: ControlMode) -> ControlMode:
        """切换状态。非法转移抛 IllegalTransition。返回新状态。"""
        if target == self._mode:
            return self._mode  # 幂等：重复进入同一态是 no-op
        if not self.can_transition(target):
            raise IllegalTransition(
                f"非法状态转移: {self._mode.name} -> {target.name}"
            )
        self._mode = target
        self._history.append(target)
        return self._mode

    def is_terminal(self) -> bool:
        return self._mode in (ControlMode.SUCCESS, ControlMode.EMERGENCY_STOP)
