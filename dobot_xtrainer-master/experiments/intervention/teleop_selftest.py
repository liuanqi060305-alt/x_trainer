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
    raw_keys: bool = False        # 原始按键诊断：只读 get_keys()，打印 [2,3] 原始值与变化沿，不切扭矩
    align_threshold_rad: float = 0.45  # 真机实测徒手对齐到 0.1 不现实，放宽到 0.45rad(~26°)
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
    """档位3：对齐达标后从手低速跟随主手，走 SafetyFilter。⚠️ 真机运动。

    扭矩由黄按钮控制（本函数已启用监听）。对齐流程：
      短按黄按钮解锁 → 握主手搬到对齐从手 → 短按黄按钮锁定 → 稳定达标后自动进跟随。
    进入跟随前会检测到"主手已锁定且差值达标"，给 3 秒倒计时（这期间请再短按黄按钮
    解锁主手，好开始遥操作），倒计时结束进入低速跟随。Ctrl-C 随时停止。
    """
    from experiments.intervention.safety_filter import SafetyFilter
    safety = SafetyFilter(env, args)
    dt = 1.0 / args.control_hz

    print("[selftest-3] ⚠️ 真机低速跟随。手放急停旁。扭矩由黄按钮控制。")
    print("[selftest-3] 步骤：短按黄按钮解锁 → 握主手对齐从手 → 短按黄按钮锁定 → 达标后倒计时进跟随")

    # 对齐阶段：等"主从差 < 门限 且 双手已锁定"（锁定=你搬到位并定住了）
    try:
        while True:
            follower = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
            delta = teleop.pose_delta_to(follower)
            locked = teleop.is_locked()
            both_locked = locked[0] and locked[1]
            if delta < args.align_threshold_rad and both_locked:
                print(f"[selftest-3] 对齐达标 {delta:.3f} rad 且主手已锁定，进入跟随准备。")
                break
            status = "已锁定" if both_locked else "未锁定"
            print(f"[selftest-3] 对齐中 差={delta:.3f}（门限{args.align_threshold_rad}）主手{status}")
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\n[selftest-3] 对齐阶段取消")
        return

    # 新时序：解锁主手会因重力垂一下，故不在锁定态锚定。等操作员短按黄按钮解锁、握稳
    # settle 秒后自动锚定起点（与主脚本 _step_human 一致）。锚定前从手保持不动。
    settle_s = 0.5
    print("[selftest-3] 请短按黄按钮【解锁】主手并握稳，系统将在解锁握稳后自动锚定起点。Ctrl-C 取消。")
    follower_hold = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
    try:
        while not teleop.unlocked_settled(settle_s):
            env.step(follower_hold, FLAG_BOTH)   # 锚定前从手保持不动
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\n[selftest-3] 锚定前取消")
        return

    # 增量映射：锚定起点 —— 主手当前=leader_origin，从手当前=follower_origin。
    # 此后从手目标 = follower_origin + (主手当前 - leader_origin)，只跟随相对运动，进入零跳变。
    follower_now = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
    teleop.anchor(follower_now)
    last_action = follower_now.copy()
    print(f"[selftest-3] 主手已解锁握稳，锚定起点（增量映射）。follower_origin(关节)="
          f"{_fmt(follower_now[_ARM_JOINT_IDX])}")
    print("[selftest-3] 开始低速跟随：从手只跟随主手的相对移动。")
    print("[selftest-3] 每帧打印：主手增量max | 本帧从手实际位移max（进入瞬间应≈0）。Ctrl-C 停止。")
    frame = 0
    try:
        while True:
            t0 = time.perf_counter()
            leader_delta = float(np.abs(
                teleop.read_action()[_ARM_JOINT_IDX]
                - teleop._leader_origin[_ARM_JOINT_IDX]).max())
            target = teleop.mapped_action()   # 增量映射后的从手目标
            prev = last_action.copy()
            safe, triggered = safety.filter_human_action(target, last_action, FLAG_BOTH)
            if triggered:
                print(f"[selftest-3][WARN] frame={frame} 安全过滤拦截，保持位姿（放慢主手）")
                env.step(last_action, FLAG_BOTH)
            else:
                env.step(safe, FLAG_BOTH)
                last_action = safe
            # 本帧从手位移（相邻帧差）；以及从手累计位移（相对 follower_origin）
            step_move = float(np.abs(last_action[_ARM_JOINT_IDX] - prev[_ARM_JOINT_IDX]).max())
            follower_cum = float(np.abs(
                last_action[_ARM_JOINT_IDX] - follower_now[_ARM_JOINT_IDX]).max())
            # 关键验证：主手累计增量 ≈ 从手累计位移（应 1:1 跟随）
            if frame < 10 or frame % 10 == 0:
                print(f"[selftest-3] frame={frame:4d} 主手累计增量={leader_delta:.4f} "
                      f"从手累计位移={follower_cum:.4f} 本帧步长={step_move:.4f}")
            frame += 1
            rest = dt - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)
    except KeyboardInterrupt:
        teleop.clear_anchor()
        print("\n[selftest-3] 跟随结束")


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


def run_raw_keys(teleop: TeleopAdapter):
    """原始按键诊断：只读 get_keys()，不启动监听线程、不切扭矩、不动机械臂。

    区分黄按钮失灵的两种根因：
      - 按黄按钮时，某手的 ButtonA 列（第0列）应从 1 变 0（按下）再回 1（松开）；
        若能看到 1->0->1，说明读数正常，问题在 set_torque（扭矩不生效）。
      - 若无论怎么按第0列都恒为 1（或读数根本不变 / 报错），说明 get_keys() 没读到
        按钮，问题在硬件/串口/驱动，与 set_torque 无关。
    get_keys() 返回 [2,3]：[左,右] × [ButtonA, ButtonB, sensor]。Ctrl-C 停止。
    """
    print("[raw-keys] 只读 get_keys()+关节+读线程存活。不切扭矩、不动机械臂。Ctrl-C 停止。")
    print("[raw-keys] 请：先【掰动主手】看 joint0 是否变（验证读线程活着），再【短按黄按钮】看 ButtonA 是否 1->0。")
    # 探底层读线程存活状态：driver 在 BimanualAgent -> DobotAgent._robot._driver
    def _threads_alive():
        alive = []
        for ag in (teleop._agent.agent_left, teleop._agent.agent_right):
            drv = getattr(ag._robot, "_driver", None)
            th = getattr(drv, "_reading_thread", None)
            alive.append(bool(th and th.is_alive()))
        return alive
    last = None
    try:
        while True:
            try:
                keys = np.asarray(teleop.read_keys())
                joints = teleop.read_action()
            except Exception as e:
                print(f"[raw-keys][ERR] 读取抛异常: {e!r}")
                time.sleep(0.2)
                continue
            flat = keys.reshape(-1)
            changed = "" if (last is not None and np.array_equal(flat, last)) else "  <== 按键变化"
            la, ra = int(keys[0, 0]), int(keys[1, 0])
            l_alive, r_alive = _threads_alive()
            print(f"[raw-keys] L_ButtonA={la} R_ButtonA={ra} | 读线程L={'活' if l_alive else '死'} "
                  f"R={'活' if r_alive else '死'} | joint0(左)={joints[0]:+.3f} joint7(右)={joints[7]:+.3f}"
                  f" | keys={flat.tolist()}{changed}")
            last = flat
            time.sleep(0.15)
    except KeyboardInterrupt:
        print("\n[raw-keys] 结束")


def main(args: Args):
    if args.raw_keys:
        print("[selftest] 连接 leader arm（原始按键诊断，不启监听线程）...")
        teleop = TeleopAdapter(enable_button_monitor=False)
        print("[selftest] leader arm 连接成功")
        run_raw_keys(teleop)
        return

    if args.drive and not args.with_follower:
        print("[selftest] --drive 需要 --with-follower")
        return

    print("[selftest] 连接 leader arm...")
    # 黄按钮测试和档位3跟随都需要监听线程；其余档位保持原行为（不自动切扭矩）
    teleop = TeleopAdapter(enable_button_monitor=(args.button_test or args.drive))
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
