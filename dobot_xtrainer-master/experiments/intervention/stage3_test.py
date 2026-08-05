"""阶段3 离线测试：接管开始清空 VLA 动作队列 + 钉住当前位置 + 旧动作不再执行。

不接真机、不连 openpi、不连主手：用 fake env/vla/teleop/safety/mgr 依赖注入到
InterventionRuntime，验证 _maybe_enter_intervention 的行为。对应验收测试 2、5：
    测试2：VLA 执行 chunk 中按 i，下一控制周期停 VLA 动作，旧 chunk 剩余不再执行。
    测试5：接管前未执行的旧动作，交还后也不执行。

用法：
    python -m experiments.intervention.stage3_test
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "third_party"))

import numpy as np

from experiments.client_xtrainer_intervention import InterventionRuntime, Args, FLAG_BOTH
from experiments.intervention.control_state_machine import ControlMode
from experiments.intervention import intervention_manager as im

STATE_DIM = 14


# ---------- Fake 依赖 ----------
class FakeVLA:
    """假 VLA：本地队列 + 记录 clear/invalidate 调用。不连 websocket。"""
    def __init__(self):
        self._queue = []
        self.cleared_count = 0
        self.invalidate_called = 0

    def has_actions(self):
        return len(self._queue) > 0

    def queue_len(self):
        return len(self._queue)

    def fill_queue(self, chunk, exe_chunk=0):
        n = len(chunk) if exe_chunk == 0 else min(exe_chunk, len(chunk))
        self._queue = [np.asarray(chunk[i], dtype=np.float32) for i in range(n)]

    def pop_action(self):
        return self._queue.pop(0) if self._queue else None

    def clear_action_queue(self):
        n = len(self._queue)
        self._queue = []
        self.cleared_count += n
        return n

    def invalidate_pending(self):
        self.invalidate_called += 1


class FakeEnv:
    """假 env：记录所有下发，get_obs 返回可控的当前关节。"""
    def __init__(self):
        self.cur = np.zeros(STATE_DIM, dtype=np.float32)
        self.sent = []          # 所有下发的 action
    def step(self, action, flag):
        self.sent.append(np.asarray(action, dtype=np.float32).copy())
        self.cur = np.asarray(action, dtype=np.float32).copy()
        return {"joint_positions": self.cur.copy()}
    def get_obs(self):
        return {"joint_positions": self.cur.copy()}
    def set_do_status(self, *a):
        pass
    def get_XYZrxryrz_state(self):
        return np.zeros(12, dtype=float)


class FakeTeleop:
    def lock(self): pass
    def unlock(self): pass
    def is_locked(self, hand=None): return [True, True] if hand is None else True
    def pose_delta_to(self, follower): return 1.0   # 恒未达标，align 不会误进 HUMAN
    def has_anchor(self): return False


class FakeSafety:
    """假 safety：不拦截，原样返回。"""
    def filter_vla_action(self, action):
        return np.asarray(action, dtype=np.float32), False
    def emergency_stop(self): pass


class FakeMgr:
    """假命令管理器：可编程注入一条命令。"""
    def __init__(self):
        self._pending = None
        self._iid = 0
        self.eof = False
    def inject(self, cmd):
        self._pending = cmd
    def peek(self):
        return self._pending
    def take(self):
        c, self._pending = self._pending, None
        return c
    def begin_intervention(self):
        self._iid += 1
        return self._iid
    def end_intervention(self): pass


def _make_runtime():
    args = Args()
    args.control_hz = 1000.0   # 测试不真等
    env = FakeEnv()
    vla = FakeVLA()
    rt = InterventionRuntime(args, env, vla, FakeTeleop(), FakeSafety(), FakeMgr())
    rt.last_action = np.zeros(STATE_DIM, dtype=np.float32)
    rt.obs = {"joint_positions": np.zeros(STATE_DIM, dtype=np.float32)}
    return rt, env, vla


def run():
    ok = True

    # ---- 场景：VLA 正在执行一个 10 帧 chunk，执行到第 3 帧时操作员按 i ----
    rt, env, vla = _make_runtime()
    # 造一个 10 帧递增 chunk（每帧关节值 = 帧号，便于追踪"旧动作"）
    chunk = np.array([[float(i)] * STATE_DIM for i in range(10)], dtype=np.float32)
    vla.fill_queue(chunk, exe_chunk=0)

    # 执行前 3 帧（模拟 chunk 执行中）
    for _ in range(3):
        rt._step_vla()
    executed_before = len(env.sent)
    remaining = vla.queue_len()
    print(f"[场景] 已执行 {executed_before} 帧，队列剩余 {remaining} 帧")
    assert remaining == 7, f"应剩 7 帧，实际 {remaining}"

    # 操作员按 i：下一个 _step_vla 应触发接管
    env.cur = np.array([2.0] * STATE_DIM, dtype=np.float32)  # 当前从手停在第2帧位置
    rt.mgr.inject(im.CMD_INTERVENE)
    sent_before_takeover = len(env.sent)
    rt._step_vla()

    # 验证1：状态切到 HUMAN_ALIGN
    if rt.sm.mode == ControlMode.HUMAN_ALIGN:
        print("[PASS] 接管后状态 -> HUMAN_ALIGN")
    else:
        print(f"[FAIL] 状态应为 HUMAN_ALIGN，实际 {rt.sm.mode.name}"); ok = False

    # 验证2：本地队列被清空（测试2/5 核心：旧 chunk 剩余不再执行）
    if vla.queue_len() == 0:
        print(f"[PASS] 接管清空队列，丢弃 {vla.cleared_count - 0} 帧（原剩 7 帧）")
    else:
        print(f"[FAIL] 队列未清空，剩 {vla.queue_len()}"); ok = False

    # 验证3：invalidate_pending 被调用
    if vla.invalidate_called >= 1:
        print("[PASS] invalidate_pending 已调用（旧推理结果失效）")
    else:
        print("[FAIL] invalidate_pending 未调用"); ok = False

    # 验证4：接管这一步"钉住当前位置"——最后一帧下发 == 当前从手实际位置(2.0)，
    #        而不是旧 chunk 的下一帧(第3帧=3.0)
    last_sent = env.sent[-1]
    if np.allclose(last_sent, 2.0):
        print("[PASS] 接管瞬间钉住当前实际位置(2.0)，未执行旧 chunk 下一帧(3.0)")
    else:
        print(f"[FAIL] 钉住位置错误，最后下发 {last_sent[0]}，应为 2.0"); ok = False

    # 验证5：接管后再走几个 align 步，绝不能冒出 VLA 旧动作（3.0~9.0）
    rt.obs = {"joint_positions": env.cur.copy()}
    for _ in range(5):
        rt._step_align()
    tail = np.array(env.sent[sent_before_takeover:])
    # align 期间所有下发都应是钉住的当前位置(2.0)，不含旧 chunk 值 3~9
    leaked = [v[0] for v in tail if v[0] >= 2.5]
    if not leaked:
        print("[PASS] 接管后 align 期间无旧 VLA 动作泄漏（从手保持钉住位置）")
    else:
        print(f"[FAIL] 检测到旧动作泄漏: {leaked}"); ok = False

    print("\n[stage3-test] " + ("全部通过" if ok else "存在失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
