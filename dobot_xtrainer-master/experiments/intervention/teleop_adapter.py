"""遥操作适配器：封装 Dynamixel leader arm（主手）+ 黄按钮扭矩切换。

【关键机制，核实自 run_control.py button_monitor_realtime】
黄按钮 = ButtonA。平时能"短按解锁 / 再短按锁定"，是因为 run_control.py 有个后台
线程在读按钮状态并调用 set_torque。本接管脚本必须自带同样的线程，否则黄按钮无人
响应、主手一直停在上电时的锁定态（这正是首轮真机测试"主手一直锁死"的根因）。

扭矩语义（set_torque(i, flag)，i: 0左/1右/2双手）：
    flag=True  —— 扭矩开 = 锁定（人推不动，主手不垮）
    flag=False —— 扭矩关 = 解锁（可徒手搬动，freedrive）
主手上电即锁定，故第一次短按 = 解锁。

按钮读数（核实自 dynamixel driver _internal_getKey + BimanualAgent.get_keys）：
    get_keys() 返回 [2,3] 数组：[左手, 右手] × [ButtonA, ButtonB, sensor]。
    ButtonA 静止=1、按下=0；按下沿 dev=-1、松开沿 dev=+1。短按(<short_press_s)
    松开时切换该手扭矩。长按/ButtonB 不在接管场景使用（接管期从手不得追主手，
    故不复刻 dynamic_approach 的长按同步）。

程序不主动管扭矩：lock/unlock 由操作员用黄按钮控制。本类只在黄按钮线程里响应
按钮，不在状态机里自动 lock/unlock（那会与黄按钮打架）。lock()/unlock() 仅供
selftest 或退出兜底显式调用。
"""
import os
import sys
import threading
import time

import numpy as np

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _BASE_DIR not in sys.path:
    sys.path.append(_BASE_DIR)

from dobot_control.agents.dobot_agent import DobotAgent
from dobot_control.agents.agent import BimanualAgent
from scripts.manipulate_utils import load_ini_data_hands

# 夹爪在 14 维中的索引；对齐门限只比关节，不比夹爪
LEFT_GRIPPER_IDX = 6
RIGHT_GRIPPER_IDX = 13
_ARM_JOINT_IDX = [i for i in range(14) if i not in (LEFT_GRIPPER_IDX, RIGHT_GRIPPER_IDX)]


class TeleopAdapter:
    """Leader arm 封装。构造时才连接主手硬件（import 阶段无副作用）。

    enable_button_monitor=True 时启动后台线程，让黄按钮的短按解锁/锁定生效
    （接管脚本必须开；selftest 默认关，保持原行为）。
    """

    def __init__(self, enable_button_monitor: bool = False, short_press_s: float = 0.5):
        _, hands_dict = load_ini_data_hands()
        left_agent = DobotAgent(which_hand="LEFT", dobot_config=hands_dict["HAND_LEFT"])
        right_agent = DobotAgent(which_hand="RIGHT", dobot_config=hands_dict["HAND_RIGHT"])
        self._agent = BimanualAgent(left_agent, right_agent)

        # 扭矩状态：主手上电即锁定（driver __init__ 设 torque on）
        self._lock_state = [True, True]
        self._state_lock = threading.Lock()

        # 增量映射起点（anchor 后置位）
        self._leader_origin = None
        self._follower_origin = None

        # 最近一次"双手都解锁"的时间戳（供 HUMAN_CONTROL 判断解锁后握稳再自动锚定）。
        # 0 表示当前未处于"双手解锁"态。解锁会因重力垂一下，故锚定要等解锁+握稳之后。
        self._both_unlocked_since = 0.0

        self._short_press_s = short_press_s
        self._stop_btn = threading.Event()
        self._btn_thread = None
        if enable_button_monitor:
            self.start_button_monitor()

    # ---------- 读主手 ----------
    def read_action(self) -> np.ndarray:
        """读主手 14 维关节动作（左6+夹爪, 右6+夹爪），夹爪已在 DobotAgent 内映射到 [0,1]。"""
        return np.asarray(self._agent.act({}), dtype=np.float32)

    def read_keys(self):
        """读主手按钮原始状态 [2,3]。"""
        return self._agent.get_keys()

    # ---------- 扭矩（显式，供 selftest / 退出兜底）----------
    def lock(self):
        """锁死双手扭矩。"""
        with self._state_lock:
            self._agent.set_torque(2, True)
            self._lock_state = [True, True]

    def unlock(self):
        """松开双手扭矩。"""
        with self._state_lock:
            self._agent.set_torque(2, False)
            self._lock_state = [False, False]

    def is_locked(self, hand=None):
        """查询扭矩锁定状态。hand=None 返回 [左,右]；否则返回该手 bool。"""
        with self._state_lock:
            if hand is None:
                return list(self._lock_state)
            return self._lock_state[hand]

    # ---------- 对齐门限 ----------
    def pose_delta_to(self, follower_joints: np.ndarray) -> float:
        """返回主手与从手当前关节的最大绝对差(rad)，仅比 12 个手臂关节，不含夹爪。

        用于 HUMAN_ALIGN：对齐只需大致到位（方向一致、差别不离谱），精确偏差由
        增量映射的起点差吸收（见 anchor/mapped_action），不必压到很小。
        """
        leader = self.read_action()
        follower = np.asarray(follower_joints, dtype=np.float32).reshape(-1)
        diff = np.abs(leader[_ARM_JOINT_IDX] - follower[_ARM_JOINT_IDX])
        return float(diff.max())

    # ---------- 增量映射（相对映射，遥操作核心）----------
    def anchor(self, follower_origin: np.ndarray) -> None:
        """锚定起点：记录主手当前位置为 leader_origin，传入的从手位置为 follower_origin。

        进入 HUMAN_CONTROL 时调用一次。此后 mapped_action() 只把"主手相对 leader_origin
        的变化量"叠加到 follower_origin 上。这样：
          - 进入瞬间主手==leader_origin，增量为 0 → 从手目标==从手起点 → 零跳变；
          - 主从的对齐残留偏差被起点差吸收，从手不再去追主手的绝对位置。
        对齐因此只需大致到位。
        """
        self._leader_origin = self.read_action()
        self._follower_origin = np.asarray(follower_origin, dtype=np.float32).reshape(-1).copy()

    def mapped_action(self) -> np.ndarray:
        """按增量映射返回从手目标：follower_origin + (leader_now - leader_origin)。

        关节维做增量映射（相对运动）；夹爪维（6/13）用主手当前绝对值 —— 夹爪是开合
        程度的直接对应，用绝对值抓取才准，不宜做增量（否则起点差会让夹不紧/顶太死）。
        必须先 anchor()。
        """
        if getattr(self, "_leader_origin", None) is None:
            raise RuntimeError("mapped_action 前必须先 anchor() 锚定起点")
        leader_now = self.read_action()
        target = self._follower_origin + (leader_now - self._leader_origin)
        # 夹爪用绝对值（主手当前开合）
        target[LEFT_GRIPPER_IDX] = leader_now[LEFT_GRIPPER_IDX]
        target[RIGHT_GRIPPER_IDX] = leader_now[RIGHT_GRIPPER_IDX]
        return target.astype(np.float32)

    def has_anchor(self) -> bool:
        """是否已锚定起点。"""
        return self._leader_origin is not None

    def clear_anchor(self) -> None:
        """清除起点锚定（交还/退出 HUMAN_CONTROL 时）。"""
        self._leader_origin = None
        self._follower_origin = None

    # ---------- 黄按钮监听（复刻 run_control.button_monitor_realtime 的 ButtonA 短按切扭矩）----------
    def start_button_monitor(self):
        """启动黄按钮后台线程。幂等：已启动则忽略。"""
        if self._btn_thread is not None:
            return
        self._stop_btn.clear()
        self._btn_thread = threading.Thread(
            target=self._button_loop, name="teleop-button", daemon=True)
        self._btn_thread.start()

    def stop_button_monitor(self):
        """请求停止黄按钮线程（daemon 线程，进程退出也会自然结束）。"""
        self._stop_btn.set()

    def _toggle_torque(self, i: int):
        with self._state_lock:
            self._lock_state[i] = not self._lock_state[i]
            self._agent.set_torque(i, self._lock_state[i])
            locked = self._lock_state[i]
            # 维护"双手都解锁"起始时间戳：刚变成双手解锁时记 now，任一手锁定则清 0
            both_unlocked = (not self._lock_state[0]) and (not self._lock_state[1])
            if both_unlocked and self._both_unlocked_since == 0.0:
                self._both_unlocked_since = time.time()
            elif not both_unlocked:
                self._both_unlocked_since = 0.0
        hand = "左" if i == 0 else "右"
        print(f"[teleop] 黄按钮短按：{hand}主手 -> {'锁定' if locked else '解锁'}")

    def unlocked_settled(self, settle_s: float) -> bool:
        """双手已解锁且持续超过 settle_s 秒（解锁会因重力垂一下，等握稳再返回 True）。

        供 HUMAN_CONTROL 判断"可以自动锚定起点了"：达标进遥操后，操作员短按黄按钮
        解锁主手，本方法在解锁并稳定 settle_s 后返回 True，主脚本据此 anchor。
        """
        with self._state_lock:
            since = self._both_unlocked_since
        return since > 0.0 and (time.time() - since) >= settle_s

    def _button_loop(self):
        """后台读 ButtonA，短按松开时切换该手扭矩。逻辑对齐 run_control.py。"""
        last_keys = np.zeros((2, 3), dtype=int)   # 与 run_control.py 一致：初始置零 + pressing 守卫
        press_t = [0.0, 0.0]
        pressing = [False, False]
        while not self._stop_btn.is_set():
            try:
                now = np.asarray(self._agent.get_keys())
            except Exception:
                time.sleep(0.02)
                continue
            dev = now - last_keys
            for i in range(2):
                if dev[i, 0] == -1:                       # ButtonA 按下沿
                    press_t[i] = time.time()
                    pressing[i] = True
                elif dev[i, 0] == 1 and pressing[i]:      # ButtonA 松开沿
                    pressing[i] = False
                    if time.time() - press_t[i] < self._short_press_s:
                        self._toggle_torque(i)            # 短按：切扭矩
            last_keys = now
            time.sleep(0.005)
