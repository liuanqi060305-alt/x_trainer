"""统一安全过滤：VLA 动作与人工动作走同一入口。

本模块**不重写**任何限位逻辑，只把现有实现薄封装成一个统一过滤点，落实方案
§8「无论动作来自 VLA 还是人工，都必须经过同一 Safety Filter」：

    - clip_gripper           —— 夹爪限幅 [0,1]           (client_xtrainer_dual)
    - check_safety           —— 关节软限位 + 工作空间限位  (client_xtrainer_dual)
    - servo_action_check     —— 单步增量限幅 + 2π 反向解缠 (manipulate_utils)
    - trigger_protection_stop—— 红灯 + 停机               (client_xtrainer_dual)

复用而非拷贝：限位阈值、越界打印、三色灯逻辑全部沿用原实现，改一处两边一致。
"""
import os
import sys

import numpy as np

# 允许作为脚本或包被导入：把仓库根加入 sys.path（与 client_xtrainer_dual 同款 bootstrap）
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _BASE_DIR not in sys.path:
    sys.path.append(_BASE_DIR)

from experiments.client_xtrainer_dual import (
    check_safety,
    clip_gripper,
    trigger_protection_stop,
    STATE_DIM,
    LEFT_GRIPPER_IDX,
    RIGHT_GRIPPER_IDX,
)
from scripts.manipulate_utils import servo_action_check


class SafetyFilter:
    """所有下发前动作的唯一过滤入口。VLA 与人工共用，保证限位口径一致。

    约定：check_safety 返回 True = 触发保护（应停机）。本类的 filter_* 方法返回
    (safe_action, triggered)：triggered=True 时主循环应停机，不得下发该动作。
    """

    def __init__(self, env, args):
        self._env = env
        self._args = args

    # ---------- NaN/Inf 兜底（方案 §8：NaN/Inf 检查）----------
    @staticmethod
    def _finite_or_raise(action: np.ndarray, source: str) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.shape != (STATE_DIM,):
            raise ValueError(f"[{source}] action expected ({STATE_DIM},), got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"[{source}] action 含 NaN/Inf: {a}")
        return a

    # ---------- VLA 动作过滤 ----------
    def filter_vla_action(self, action: np.ndarray, last_action=None):
        """VLA 动作：单步增量限幅（防 VLA 抽风猛弹）+ 夹爪限幅 + 限位检查。

        关键安全网（真机发现 VLA 会偶发输出跳变很大但仍在绝对限位内的 action，
        check_safety 拦不住 → 单帧猛弹）：传入 last_action 时，对每个手臂关节把本步
        增量裁剪到 ±vla_max_step_rad 以内（夹爪不限，可瞬间开合）。裁剪是逐关节 clamp
        而非停机——VLA 采集不因偶发大动作中断整条，只是那一帧走小一点、朝目标缓行。
        返回 (safe_action, triggered)：triggered 仅由 check_safety 决定。
        调用方应记 executed_action=返回值、proposed_vla_action=原始 action（数据仍诚实）。
        """
        a = self._finite_or_raise(action, "vla")
        max_step = getattr(self._args, "vla_max_step_rad", 0.0)
        if last_action is not None and max_step and max_step > 0:
            prev = np.asarray(last_action, dtype=np.float32).reshape(-1)
            delta = a - prev
            clamped = 0
            for j in range(STATE_DIM):
                if j in (LEFT_GRIPPER_IDX, RIGHT_GRIPPER_IDX):
                    continue   # 夹爪不做增量限幅
                if abs(delta[j]) > max_step:
                    a[j] = prev[j] + np.sign(delta[j]) * max_step
                    clamped += 1
            if clamped:
                mx = float(np.abs(delta[[k for k in range(STATE_DIM)
                                        if k not in (LEFT_GRIPPER_IDX, RIGHT_GRIPPER_IDX)]]).max())
                print(f"[Safety][VLA] 单步增量过大，已限幅 {clamped} 个关节 "
                      f"(最大跳 {mx:.3f}rad/{np.rad2deg(mx):.1f}°, 门限 {max_step:.3f}rad)")
        a = clip_gripper(a)
        triggered = check_safety(self._env, a, self._args)
        return a, bool(triggered)

    # ---------- 人工动作过滤 ----------
    def filter_human_action(self, action: np.ndarray, last_action: np.ndarray,
                            flag_in: np.ndarray):
        """人工动作：先 servo 单步增量限幅（含 2π 解缠），再夹爪限幅 + 限位检查。

        servo_action_check 返回 (err, action)：err==0 表示单步跳变过大（应停机）。
        它可能就地把某关节做 ±2π 解缠后放行（主手过零点的正常情况）。
        返回 (safe_action, triggered)：单步过大或限位触发都会使 triggered=True。
        """
        a = self._finite_or_raise(action, "human")
        err, a = servo_action_check(a, np.asarray(last_action, dtype=np.float32), flag_in)
        if err == 0:
            # 单步增量过大：不下发，交主循环停机（避免人手抖动/丢步导致猛跳）
            return np.asarray(a, dtype=np.float32), True
        a = clip_gripper(np.asarray(a, dtype=np.float32))
        triggered = check_safety(self._env, a, self._args)
        return a, bool(triggered)

    # ---------- 急停 ----------
    def emergency_stop(self):
        """红灯 + 停机。封装 trigger_protection_stop，供状态机 EMERGENCY_STOP 调用。"""
        trigger_protection_stop(self._env)
