"""阶段1：状态机 + 键盘模拟，不接真机。

只验证控制流：键盘命令驱动 ControlStateMachine 在
VLA_CONTROL -> HUMAN_ALIGN -> HUMAN_CONTROL -> HANDOFF_BACK -> VLA_CONTROL
之间正确流转，去抖/边沿/intervention_id 正常，非法转移被拦。

用法（交互）：
    python -m experiments.intervention.stage1_sim
然后按提示输入 i / c / g / e / s / q（回车）。

用法（自动自测，无需 TTY）：
    python -m experiments.intervention.stage1_sim --selftest
"""
import sys
import os
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

from experiments.intervention.control_state_machine import (
    ControlStateMachine, ControlMode, IllegalTransition)
from experiments.intervention import intervention_manager as im
from experiments.intervention.intervention_manager import InterventionManager

# 模拟对齐：进入 HUMAN_ALIGN 后需要 N 次循环才"对齐达标"，模拟人摆主手的过程
_ALIGN_LOOPS_REQUIRED = 3


def _handle_command(sm: ControlStateMachine, mgr: InterventionManager,
                    cmd: str, align_counter: dict) -> bool:
    """把一条命令施加到状态机上。返回 False 表示应退出主循环。

    这里只做状态转移 + 打印，不碰任何机器人 I/O —— 阶段1 的全部意义。
    """
    if cmd == im.CMD_EMERGENCY:
        sm.transition_to(ControlMode.EMERGENCY_STOP)
        print(">> EMERGENCY_STOP")
        return False

    if cmd == im.CMD_QUIT:
        print(">> quit requested")
        return False

    mode = sm.mode

    if cmd == im.CMD_INTERVENE:
        if mode == ControlMode.VLA_CONTROL:
            iid = mgr.begin_intervention()
            sm.transition_to(ControlMode.HUMAN_ALIGN)
            align_counter["n"] = 0
            print(f">> 接管请求 intervention_id={iid}: VLA_CONTROL -> HUMAN_ALIGN "
                  f"（请把主手摆向从手当前姿态，达标后按 c）")
        else:
            print(f"[忽略] i 仅在 VLA_CONTROL 有效，当前 {mode.name}")

    elif cmd == im.CMD_CONFIRM_ALIGN:
        if mode == ControlMode.HUMAN_ALIGN:
            if align_counter["n"] >= _ALIGN_LOOPS_REQUIRED:
                sm.transition_to(ControlMode.HUMAN_CONTROL)
                print(">> 对齐达标: HUMAN_ALIGN -> HUMAN_CONTROL（人工实时控制中）")
            else:
                print(f"[拒绝] 对齐未达标（{align_counter['n']}/{_ALIGN_LOOPS_REQUIRED}），"
                      "继续摆主手")
        else:
            print(f"[忽略] c 仅在 HUMAN_ALIGN 有效，当前 {mode.name}")

    elif cmd == im.CMD_GIVE_BACK:
        if mode == ControlMode.HUMAN_CONTROL:
            sm.transition_to(ControlMode.HANDOFF_BACK)
            print(">> 交还: HUMAN_CONTROL -> HANDOFF_BACK（清旧动作/等稳定/重新推理）")
            # 阶段1 模拟：交还瞬间即完成，直接回 VLA
            time.sleep(0.2)
            mgr.end_intervention()
            sm.transition_to(ControlMode.VLA_CONTROL)
            print(">> 交还完成: HANDOFF_BACK -> VLA_CONTROL")
        elif mode == ControlMode.HUMAN_ALIGN:
            # 对齐中按 g = 放弃接管
            mgr.end_intervention()
            sm.transition_to(ControlMode.VLA_CONTROL)
            print(">> 放弃接管: HUMAN_ALIGN -> VLA_CONTROL")
        else:
            print(f"[忽略] g 仅在 HUMAN_CONTROL/HUMAN_ALIGN 有效，当前 {mode.name}")

    elif cmd == im.CMD_SUCCESS:
        if mode == ControlMode.VLA_CONTROL:
            sm.transition_to(ControlMode.SUCCESS)
            print(">> 任务成功: -> SUCCESS")
            return False
        else:
            print(f"[忽略] s 仅在 VLA_CONTROL 有效，当前 {mode.name}")

    return True


def run_interactive():
    sm = ControlStateMachine()
    mgr = InterventionManager()
    mgr.start()
    align_counter = {"n": 0}

    print(im.HELP_TEXT)
    print(f"[stage1] 初始状态: {sm.mode.name}")
    print("[stage1] 提示：进入 HUMAN_ALIGN 后需空转几周期模拟对齐，再按 c 才会放行。")

    try:
        while True:
            # 模拟对齐进度：HUMAN_ALIGN 下每个循环累加，达标后 c 才放行
            if sm.mode == ControlMode.HUMAN_ALIGN:
                align_counter["n"] += 1

            cmd = mgr.take()
            if cmd is not None:
                if not _handle_command(sm, mgr, cmd, align_counter):
                    break
            if mgr.eof:
                print("[stage1] stdin 关闭，退出")
                break
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[stage1] Ctrl-C 退出")

    print(f"[stage1] 结束状态: {sm.mode.name}")
    print(f"[stage1] 状态历史: {[m.name for m in sm.history]}")


def run_selftest() -> int:
    """不依赖 TTY 的自测：直接驱动状态机走一条完整链路 + 非法转移拦截。"""
    ok = True

    # 1) 完整链路
    sm = ControlStateMachine()
    assert sm.mode == ControlMode.VLA_CONTROL
    sm.transition_to(ControlMode.HUMAN_ALIGN)
    sm.transition_to(ControlMode.HUMAN_CONTROL)
    sm.transition_to(ControlMode.HANDOFF_BACK)
    sm.transition_to(ControlMode.VLA_CONTROL)
    expected = [ControlMode.VLA_CONTROL, ControlMode.HUMAN_ALIGN,
                ControlMode.HUMAN_CONTROL, ControlMode.HANDOFF_BACK,
                ControlMode.VLA_CONTROL]
    if sm.history != expected:
        print(f"[FAIL] 链路不符: {[m.name for m in sm.history]}")
        ok = False
    else:
        print("[PASS] 完整链路 VLA->ALIGN->HUMAN->HANDOFF->VLA")

    # 2) 急停随时可进
    sm2 = ControlStateMachine()
    sm2.transition_to(ControlMode.HUMAN_ALIGN)
    sm2.transition_to(ControlMode.EMERGENCY_STOP)
    if sm2.mode == ControlMode.EMERGENCY_STOP and sm2.is_terminal():
        print("[PASS] 急停从任意态可进且为终态")
    else:
        print("[FAIL] 急停行为异常")
        ok = False

    # 3) 非法转移被拦
    sm3 = ControlStateMachine()
    try:
        sm3.transition_to(ControlMode.HANDOFF_BACK)  # VLA 不能直接 HANDOFF
        print("[FAIL] 非法转移未被拦截")
        ok = False
    except IllegalTransition:
        print("[PASS] 非法转移 VLA_CONTROL->HANDOFF_BACK 被拦截")

    # 4) 放弃接管 ALIGN->VLA
    sm4 = ControlStateMachine()
    sm4.transition_to(ControlMode.HUMAN_ALIGN)
    sm4.transition_to(ControlMode.VLA_CONTROL)
    print("[PASS] 放弃接管 ALIGN->VLA 合法")

    # 5) intervention_id 自增
    mgr = InterventionManager()
    a = mgr.begin_intervention()
    mgr.end_intervention()
    b = mgr.begin_intervention()
    if a == 1 and b == 2:
        print("[PASS] intervention_id 每次接管自增")
    else:
        print(f"[FAIL] intervention_id 异常: {a}, {b}")
        ok = False

    # 6) 去抖：窗内重复同命令被丢
    mgr2 = InterventionManager(debounce_ms=100)
    first = mgr2._accept(im.CMD_INTERVENE)
    second = mgr2._accept(im.CMD_INTERVENE)  # 立即重复
    if first and not second:
        print("[PASS] 去抖丢弃窗内重复命令")
    else:
        print(f"[FAIL] 去抖异常: {first}, {second}")
        ok = False

    print("\n[selftest] " + ("全部通过" if ok else "存在失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(run_selftest())
    run_interactive()
