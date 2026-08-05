"""遥操自检：不接 openpi，验证 leader arm 接口与对齐门限。

分三档，从零风险逐步升级，每一档确认无误再进下一档：

档位1（默认，零风险，不需要 launch_nodes）：
    python -m experiments.intervention.teleop_selftest
    只读 leader arm 关节并打印，验证主手串口/读数正常、夹爪映射 [0,1]。
    完全不连从手、不动任何机械臂。

档位2（需要 launch_nodes，只读从手不动）：
    python -m experiments.intervention.teleop_selftest --with-follower
    额外连从手服务端，每周期打印「主从最大关节差」，验证 pose_delta_to 与对齐门限。
    仍然不下发任何动作，从手一动不动。

档位3（真机低速跟随，需要 launch_nodes + 低 SpeedFactor）：
    python -m experiments.intervention.teleop_selftest --with-follower --drive
    先要求对齐达标（主从差 < 门限），达标后从手实时跟随主手，走 SafetyFilter。
    ⚠️ 务必先把 launch_nodes 侧 SpeedFactor 调低、手放急停旁。Ctrl-C 停止。

档位3 是阶段2 的核心真机验证：证明 HUMAN_ALIGN 门限 + HUMAN_CONTROL 跟随 +
SafetyFilter 三者在真机低速下正确工作，且不接 VLA、变量最少。
"""
import os
import sys
import time
from dataclasses import dataclass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

import numpy as np
import tyro

from experiments.intervention.teleop_adapter import TeleopAdapter, _ARM_JOINT_IDX

FLAG_BOTH = np.array([1, 1])


@dataclass
class Args:
    with_follower: bool = False   # 连从手服务端（只读，不动）
    drive: bool = False           # 真机低速跟随（需 --with-follower）
    unlock: bool = False          # 档位1：先松开主手扭矩，好让人徒手掰动主手验证读数是活的
    button_test: bool = False     # 黄按钮测试：启动监听线程，短按黄按钮验证解锁/锁定切换
    align_threshold_rad: float = 0.1
    control_hz: float = 10.0
    robot_port: int = 6001
    hostname: str = "127.0.0.1"
    left_z_min: float = 30.0
    right_z_min: float = 30.0
    state_mode: str = "joint"     # SafetyFilter 依赖，占位


def _fmt(a: np.ndarray) -> str:
    return np.array2string(np.asarray(a), precision=3, suppress_small=True)


def run_read_only(teleop: TeleopAdapter, unlock: bool = False):
    """档位1：只读主手，打印关节。Ctrl-C 停止。

    unlock=True 时先松开主手扭矩，让操作员徒手掰动主手，验证读数实时跟随。
    退出时恢复锁定，避免把主手留在自由状态。
    """
    print("[selftest-1] 只读 leader arm（不连从手、不动机械臂）。Ctrl-C 停止。")
    if unlock:
        teleop.unlock()
        print("[selftest-1] 已松开主手扭矩，请徒手缓慢掰动主手，观察 14 维读数是否实时跟随。")
    else:
        print("[selftest-1] 主手当前扭矩状态不变（若已锁定则掰不动）。加 --unlock 可松开。")
    print("[selftest-1] 观察：读数是否平滑跟随、夹爪是否在 [0,1]、左手动→前7维/右手动→后7维。")
    try:
        while True:
            a = teleop.read_action()
            print(f"leader 14D: {_fmt(a)}  | L_grip={a[6]:.3f} R_grip={a[13]:.3f}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n[selftest-1] 结束")
    finally:
        if unlock:
            teleop.lock()
            print("[selftest-1] 已恢复锁定主手扭矩")


def run_with_follower(teleop: TeleopAdapter, env, args: Args, unlock: bool = False):
    """档位2：连从手（只读），打印主从对齐差值。从手不动。

    unlock=True 松开主手扭矩，好让操作员摆动主手去贴近从手姿态，观察差值下降到门限内。
    退出恢复锁定。从手全程只读不下发。
    """
    print("[selftest-2] 连从手（只读，不下发）。打印主从最大关节差。Ctrl-C 停止。")
    if unlock:
        teleop.unlock()
        print("[selftest-2] 已松开主手扭矩，请缓慢摆动主手贴近从手姿态，观察差值降到门限内。")
    try:
        while True:
            follower = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
            leader = teleop.read_action()
            diff = np.abs(leader[_ARM_JOINT_IDX] - follower[_ARM_JOINT_IDX])
            delta = float(diff.max())
            flag = "✓✓✓ 达标!" if delta < args.align_threshold_rad else "…未达标"
            worst = _ARM_JOINT_IDX[int(diff.argmax())]
            print(f"主从最大关节差 {delta:.3f} rad @joint[{worst}] "
                  f"(门限 {args.align_threshold_rad}) {flag}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n[selftest-2] 结束")
    finally:
        if unlock:
            teleop.lock()
            print("[selftest-2] 已恢复锁定主手扭矩")


def run_drive(teleop: TeleopAdapter, env, args: Args):
    """档位3：对齐达标后从手低速跟随主手，走 SafetyFilter。⚠️ 真机运动。"""
    from experiments.intervention.safety_filter import SafetyFilter
    safety = SafetyFilter(env, args)
    dt = 1.0 / args.control_hz

    print("[selftest-3] ⚠️ 真机低速跟随。请先确认 launch_nodes 侧 SpeedFactor 已调低、手在急停旁。")
    print("[selftest-3] 先松开主手扭矩，请把主手摆到与从手当前姿态一致...")
    teleop.unlock()

    # 对齐阶段：等主从差 < 门限
    try:
        while True:
            follower = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
            delta = teleop.pose_delta_to(follower)
            if delta < args.align_threshold_rad:
                print(f"[selftest-3] 对齐达标 {delta:.3f} rad，3 秒后开始低速跟随（Ctrl-C 取消）")
                time.sleep(3.0)
                break
            print(f"[selftest-3] 对齐中，主从差 {delta:.3f} >= {args.align_threshold_rad}")
            time.sleep(0.3)
    except KeyboardInterrupt:
        teleop.lock()
        print("\n[selftest-3] 对齐阶段取消，已锁主手")
        return

    # 跟随阶段：last_action 从对齐时从手姿态起步
    last_action = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
    print("[selftest-3] 开始低速跟随。缓慢移动主手，从手应平滑跟随。Ctrl-C 停止。")
    try:
        while True:
            t0 = time.perf_counter()
            human = teleop.read_action()
            safe, triggered = safety.filter_human_action(human, last_action, FLAG_BOTH)
            if triggered:
                print("[selftest-3][WARN] 动作被安全过滤拦截，保持当前位姿（放慢主手）")
                env.step(last_action, FLAG_BOTH)
            else:
                env.step(safe, FLAG_BOTH)
                last_action = safe
            rest = dt - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)
    except KeyboardInterrupt:
        teleop.lock()
        print("\n[selftest-3] 跟随结束，已锁主手")


def run_button_test(teleop: TeleopAdapter):
    """黄按钮测试：监听已在 TeleopAdapter 内启动，这里持续打印锁定状态。

    短按黄按钮应看到该手 锁定<->解锁 翻转，且解锁后能徒手掰动、锁定后掰不动。
    这是"黄按钮在接管脚本里生效"的核心验证。Ctrl-C 停止。
    """
    print("[button-test] 黄按钮监听已启动。请短按左/右黄按钮，观察锁定状态翻转。")
    print("[button-test] 解锁后试着掰主手（应能动），再短按锁定（应掰不动）。Ctrl-C 停止。")
    try:
        while True:
            l, r = teleop.is_locked()
            print(f"扭矩状态  左={'锁定' if l else '解锁'}  右={'锁定' if r else '解锁'}")
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\n[button-test] 结束")
    finally:
        teleop.lock()
        print("[button-test] 已恢复锁定双手")


def main(args: Args):
    if args.drive and not args.with_follower:
        print("[selftest] --drive 需要 --with-follower")
        return

    print("[selftest] 连接 leader arm...")
    # 黄按钮测试需要监听线程；其余档位保持原行为（不自动切扭矩）
    teleop = TeleopAdapter(enable_button_monitor=args.button_test)
    print("[selftest] leader arm 连接成功")

    if args.button_test:
        run_button_test(teleop)
        return

    if not args.with_follower:
        run_read_only(teleop, unlock=args.unlock)
        return

    # 连从手服务端（需先启动 launch_nodes）
    from dobot_control.env import RobotEnv
    from dobot_control.robots.robot_node import ZMQClientRobot
    print("[selftest] 连接从手服务端...")
    robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = RobotEnv(robot_client)
    print("[selftest] 从手连接成功")

    try:
        if args.drive:
            run_drive(teleop, env, args)
        else:
            run_with_follower(teleop, env, args, unlock=args.unlock)
    finally:
        try:
            teleop.lock()
        except Exception as e:
            print(f"[selftest] 退出锁主手失败: {e!r}")
        robot_client.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
