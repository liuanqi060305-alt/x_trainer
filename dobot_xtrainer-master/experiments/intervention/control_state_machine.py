"""控制状态机：明确的 Enum 状态 + 合法转移校验。

用 Enum 而非多个布尔拼接，避免 "servo && !recording && intervening" 这类
互斥状态靠散落的标志维持、彼此打架。所有状态切换都经 transition_to()，
非法转移直接抛错，暴露控制流 bug 而不是让机器人进入未定义行为。

状态语义（见方案 cuddly-munching-eagle.md）：
    IDLE            —— 暂停态：episode 之间，等操作员摆好工件按 r 复位并开始下一条
    VLA_CONTROL     —— 机器人由 VLA 策略控制（episode 进行中的默认态）
    HUMAN_ALIGN     —— 已请求接管，等待操作员把主手对齐到从手当前姿态
    HUMAN_CONTROL   —— 人工遥操作实时控制
    HANDOFF_BACK    —— 安全交还：停人工指令、清旧动作、等稳定、重新推理
    EMERGENCY_STOP  —— 急停 / 通信异常 / 限位触发（唯一终态，程序终止）

连续录制：一个进程内录多条 episode。IDLE 是枢纽——r 开始新 episode（复位+录制），
控制态按 s（成功存盘）/q（丢弃）都回 IDLE。收工按 x 由主循环直接退出（不经终态）。

动作来源优先级：EMERGENCY_STOP > HUMAN_CONTROL > VLA_CONTROL。
"""
from enum import Enum, auto
from typing import Dict, Set


class ControlMode(Enum):
    IDLE = auto()            # 暂停态：episode 之间，等操作员摆好工件按 r 开始下一条
    VLA_CONTROL = auto()
    HUMAN_ALIGN = auto()
    HUMAN_CONTROL = auto()
    HANDOFF_BACK = auto()
    EMERGENCY_STOP = auto()


# 合法转移表。EMERGENCY_STOP 可从任意态进入，单列在 transition_to 里放行。
# 支持一个进程内连续录多条 episode：IDLE 是 episode 之间的枢纽（暂停态）。
#   - IDLE --r--> VLA_CONTROL：摆好工件后复位并开始录下一条
#   - 任意控制态 --s/q--> IDLE：s 存本条 / q 丢本条，都回暂停态等下一条
#   - HUMAN_ALIGN --g--> VLA_CONTROL：请求接管后又放弃（本条继续，不回 IDLE）
_ALLOWED: Dict[ControlMode, Set[ControlMode]] = {
    ControlMode.IDLE: {
        ControlMode.VLA_CONTROL,   # 按 r 复位并开始新 episode
    },
    ControlMode.VLA_CONTROL: {
        ControlMode.HUMAN_ALIGN,
        ControlMode.IDLE,          # s 存 / q 丢 本条，回暂停
    },
    ControlMode.HUMAN_ALIGN: {
        ControlMode.HUMAN_CONTROL,
        ControlMode.VLA_CONTROL,   # 放弃接管（本条继续）
        ControlMode.IDLE,          # s/q 结束本条
    },
    ControlMode.HUMAN_CONTROL: {
        ControlMode.HANDOFF_BACK,
        ControlMode.IDLE,          # s/q 结束本条
    },
    ControlMode.HANDOFF_BACK: {
        ControlMode.VLA_CONTROL,
        ControlMode.IDLE,          # s/q 结束本条（交还过程中被结束的兜底）
    },
    # 终态无出边
    ControlMode.EMERGENCY_STOP: set(),
}


class IllegalTransition(RuntimeError):
    """尝试了不在 _ALLOWED 中的状态转移。"""


class ControlStateMachine:
    """持有当前 ControlMode，并对状态转移做合法性校验。

    只管理状态本身，不碰机器人 I/O —— 各状态的动作由主循环按 mode 分派。
    """

    def __init__(self, initial: ControlMode = ControlMode.IDLE):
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
        # 只有急停是终态（程序终止）。IDLE 是暂停态、非终态：连录多条时在此等 r。
        # 收工退出（x）不经状态机终态，由主循环直接跳出。
        return self._mode == ControlMode.EMERGENCY_STOP
