"""夹爪舵机原始读数诊断（不动任何机械臂，只读主手）。

档位1 关节读数正常，但夹爪值恒 0.965 不随捏扳机变化。本脚本绕过 [0,1] 映射，
直接打印左右夹爪舵机（左 ID 8 / 右 ID 18）的**原始角度(度)**与映射值，用来区分：
    - 原始角度捏扳机时会变 → 是 gripper_config 的开合标定(202/171)区间不对，需重标
    - 原始角度纹丝不动       → 扳机没连到该舵机 / 舵机读数异常，属硬件问题

用法（松开扭矩，好让你捏扳机）：
    python -m experiments.intervention.gripper_diag

get_joint_state 里夹爪映射：grip = (pos_rad - open_rad) / (close_rad - open_rad)，
再 clamp 到 [0,1]。open/close 来自 gripper_config 的后两个值（度）。
"""
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

import numpy as np

from dobot_control.agents.dobot_agent import DobotAgent
from dobot_control.agents.agent import BimanualAgent
from scripts.manipulate_utils import load_ini_data_hands


def main():
    _, hands_dict = load_ini_data_hands()
    left_cfg = hands_dict["HAND_LEFT"]
    right_cfg = hands_dict["HAND_RIGHT"]
    print(f"[diag] 左夹爪 gripper_config={left_cfg.gripper_config} (id, open°, close°)")
    print(f"[diag] 右夹爪 gripper_config={right_cfg.gripper_config}")

    left_agent = DobotAgent(which_hand="LEFT", dobot_config=left_cfg)
    right_agent = DobotAgent(which_hand="RIGHT", dobot_config=right_cfg)
    agent = BimanualAgent(left_agent, right_agent)

    # 松开扭矩，好让人捏扳机
    agent.set_torque(2, False)
    print("[diag] 已松开扭矩。请反复捏合/张开左右夹爪扳机，观察原始角度是否变化。Ctrl-C 停止。")
    print("[diag] 每列：raw=舵机原始角度(度)  mapped=映射到[0,1]的夹爪值")

    # 直接摸底层 driver 读原始弧度（get_joints 返回 7 值，最后一个是夹爪舵机）
    left_drv = left_agent._robot._driver
    right_drv = right_agent._robot._driver
    left_oc = left_agent._robot.gripper_open_close   # (open_rad, close_rad)
    right_oc = right_agent._robot.gripper_open_close

    def mapped(pos_rad, oc):
        g = (pos_rad - oc[0]) / (oc[1] - oc[0])
        return min(max(0.0, g), 1.0)

    try:
        while True:
            lpos = float(left_drv.get_joints()[-1])   # 弧度
            rpos = float(right_drv.get_joints()[-1])
            print(f"L: raw={np.rad2deg(lpos):7.2f}°  mapped={mapped(lpos, left_oc):.3f}   "
                  f"R: raw={np.rad2deg(rpos):7.2f}°  mapped={mapped(rpos, right_oc):.3f}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n[diag] 结束")
    finally:
        agent.set_torque(2, True)
        print("[diag] 已恢复锁定扭矩")


if __name__ == "__main__":
    main()
