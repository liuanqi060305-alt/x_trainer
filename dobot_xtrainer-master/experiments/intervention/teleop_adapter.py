"""遥操作适配器：封装 Dynamixel leader arm（主手）。

复用 run_control.py 的构造方式：DobotAgent(LEFT/RIGHT) + BimanualAgent。
不重写主手驱动，只暴露接管所需的最小接口：

    read_action()          —— 读主手 14 维关节（夹爪已映射 [0,1]）
    lock() / unlock()      —— 扭矩开关（语义见下）
    read_keys()            —— 读主手物理按钮（预留，键盘触发时可不用）
    pose_delta_to(follower)—— 主手与从手当前关节的最大差值（用于对齐门限）

扭矩语义（核实自 run_control.py:389 `set_torque(i, not what_to_do[i,0])`）：
    torque=True  —— 锁死，电机保持，人推不动（VLA 控制期 / 交还后主手不乱动）
    torque=False —— 自由拖动(freedrive)，人可徒手摆主手（HUMAN_ALIGN / HUMAN_CONTROL）
"""
import os
import sys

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
    """Leader arm 封装。构造时才连接主手硬件（import 阶段无副作用）。"""

    def __init__(self):
        _, hands_dict = load_ini_data_hands()
        left_agent = DobotAgent(which_hand="LEFT", dobot_config=hands_dict["HAND_LEFT"])
        right_agent = DobotAgent(which_hand="RIGHT", dobot_config=hands_dict["HAND_RIGHT"])
        self._agent = BimanualAgent(left_agent, right_agent)

    # ---------- 读主手 ----------
    def read_action(self) -> np.ndarray:
        """读主手 14 维关节动作（左6+夹爪, 右6+夹爪），夹爪已在 DobotAgent 内映射到 [0,1]。"""
        return np.asarray(self._agent.act({}), dtype=np.float32)

    def read_keys(self):
        """读主手物理按钮状态。键盘触发方案下预留不用，真机换物理按钮时再接。"""
        return self._agent.get_keys()

    # ---------- 扭矩 ----------
    def lock(self):
        """锁死主手扭矩：VLA 控制期 / 交还后，防止主手被碰动。"""
        self._agent.set_torque(2, True)   # which_hand=2 → 双手

    def unlock(self):
        """松开主手扭矩：进入对齐/人工控制，让操作员徒手摆主手（freedrive）。"""
        self._agent.set_torque(2, False)

    # ---------- 对齐门限 ----------
    def pose_delta_to(self, follower_joints: np.ndarray) -> float:
        """返回主手与从手当前关节的最大绝对差(rad)，仅比 12 个手臂关节，不含夹爪。

        用于 HUMAN_ALIGN：差值 < align_threshold 才允许进 HUMAN_CONTROL，
        避免主从姿态差大时切换瞬间从手猛跳。
        """
        leader = self.read_action()
        follower = np.asarray(follower_joints, dtype=np.float32).reshape(-1)
        diff = np.abs(leader[_ARM_JOINT_IDX] - follower[_ARM_JOINT_IDX])
        return float(diff.max())
