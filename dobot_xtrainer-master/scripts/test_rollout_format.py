"""无硬件冒烟测试（录制格式）：验证 RolloutRecorder 产出的格式与下游假设一致。

检查项（对应 docs/vla_rollout数据采集.md §6）：
1. 目录结构、帧号从 0 连续无空洞、四个目录帧号集合完全相同
2. pkl 键齐全，control 与 joint_positions 维度正确
3. control[t] ≈ joint_positions[t+1]（converter 假设的关系）
4. 夹爪维（6/13）被 action 覆写，不是常量 1.0
5. meta.json 原子写入且标签正确
6. episode 切换时尾帧不会串到下一个 episode
7. 1 秒内连续两次 start_episode 不撞目录
"""
import glob
import json
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.rollout_recorder import RolloutRecorder, apply_gripper_from_action

STATE_DIM = 14
L_G, R_G = 6, 13
FAILED = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


class FakeEnv:
    """模拟 RobotEnv：step 返回「施加 action 之后」的关节角，夹爪恒为 1.0。"""

    def __init__(self):
        self.q = np.zeros(STATE_DIM, dtype=np.float64)
        self.q[:] = 0.1

    def _obs(self):
        jp = self.q.copy()
        jp[L_G] = 1.0   # 与真机一致：读回的夹爪恒为 1.0
        jp[R_G] = 1.0
        return {
            "joint_positions": jp,
            "joint_velocities": jp.copy(),
            "ee_pos_quat": np.zeros(14),
            "gripper_position": np.array([1.0, 1.0]),
        }

    def get_obs(self):
        return self._obs()

    def step(self, action, flag_in):
        # 真机 ServoJ 跟随：下一次读到的关节角就是本次下发的目标
        self.q = np.asarray(action, dtype=np.float64).copy()
        return self._obs()


def fake_images():
    return tuple(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(3))


def run_episode(rec, env, n_frames, last_action):
    obs = env.get_obs()
    apply_gripper_from_action(obs, last_action)
    for i in range(n_frames):
        action = last_action.copy()
        action[:6] += 0.002 * (i + 1)
        action[7:13] += 0.002 * (i + 1)
        action[L_G] = 0.5 + 0.001 * i     # 夹爪连续变化，便于验证覆写生效
        action[R_G] = 0.4 + 0.001 * i
        rec.add_frame(obs, action, fake_images())
        obs = env.step(action, np.array([1, 1]))
        apply_gripper_from_action(obs, action)
        last_action = action
    return last_action


def main():
    root = tempfile.mkdtemp(prefix="rollout_smoke_")
    save_dir = os.path.join(root, "collect_data")
    env = FakeEnv()
    rec = RolloutRecorder(save_dir, queue_size=32, writer_threads=2)

    last_action = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
    last_action[L_G] = 1.0
    last_action[R_G] = 1.0

    print("\n=== episode 1 (success), 40 frames ===")
    ep1 = rec.start_episode()
    last_action = run_episode(rec, env, 40, last_action)
    rec.end_episode(success=True, reason="operator")

    print("\n=== episode 2 (fail), 15 frames — 紧接着 start，验证不撞目录/不串帧 ===")
    ep2 = rec.start_episode()
    run_episode(rec, env, 15, last_action)
    rec.end_episode(success=False, reason="operator")
    rec.close()

    print("\n=== 校验 ===")
    check(ep1 != ep2, f"两条 episode 目录名不同（1秒内也不撞）: {ep1} vs {ep2}")

    for ep, n_exp, succ in ((ep1, 40, True), (ep2, 15, False)):
        d = os.path.join(save_dir, ep)
        print(f"\n-- {ep} (期望 {n_exp} 帧, success={succ}) --")

        idx_sets = {}
        for sub, ext in (("observation", ".pkl"), ("topImg", ".jpg"),
                         ("leftImg", ".jpg"), ("rightImg", ".jpg")):
            files = glob.glob(os.path.join(d, sub, "*" + ext))
            idx_sets[sub] = {int(os.path.basename(f).split(".")[0]) for f in files}

        check(all(len(v) == n_exp for v in idx_sets.values()),
              f"四个目录帧数均为 {n_exp}: {[(k, len(v)) for k, v in idx_sets.items()]}")
        check(len(set(map(frozenset, idx_sets.values()))) == 1,
              "四个目录帧号集合完全相同（converter 数量相等但集合不同会崩）")
        obs_idx = idx_sets["observation"]
        check(obs_idx == set(range(n_exp)),
              f"帧号从 0 连续到 {n_exp - 1} 且无空洞")

        # pkl 内容与时序关系
        frames = []
        for i in sorted(obs_idx):
            with open(os.path.join(d, "observation", f"{i}.pkl"), "rb") as f:
                frames.append(pickle.load(f))

        need = {"joint_positions", "control", "joint_velocities",
                "ee_pos_quat", "gripper_position"}
        check(need.issubset(frames[0].keys()),
              f"pkl 键齐全（缺: {need - set(frames[0].keys())}）")
        check(frames[0]["control"].shape == (STATE_DIM,)
              and frames[0]["joint_positions"].shape == (STATE_DIM,),
              "control / joint_positions 均为 14 维")

        # control[t] ≈ joint_positions[t+1]
        errs, grip_exact = [], True
        for t in range(len(frames) - 1):
            c = np.asarray(frames[t]["control"], dtype=np.float64)
            q = np.asarray(frames[t + 1]["joint_positions"], dtype=np.float64)
            errs.append(np.abs(c - q).max())
            if not (c[L_G] == q[L_G] and c[R_G] == q[R_G]):
                grip_exact = False
        check(max(errs) < 0.02,
              f"control[t] ≈ joint_positions[t+1]，逐维最大误差 {max(errs):.2e} < 0.02")
        check(grip_exact, "夹爪维 control[t] == joint_positions[t+1] 精确相等")

        # 夹爪覆写生效：不是常量 1.0
        gl = np.array([f["joint_positions"][L_G] for f in frames])
        gr = np.array([f["joint_positions"][R_G] for f in frames])
        check(gl.std() > 1e-6 and gr.std() > 1e-6,
              f"夹爪维已被 action 覆写（非常量）：left std={gl.std():.4f}")
        check(not np.allclose(gl, 1.0), "夹爪维不是读回的常量 1.0")

        # meta.json
        mp = os.path.join(d, "meta.json")
        check(os.path.exists(mp), "meta.json 存在（存在即代表完整且已标注）")
        with open(mp) as f:
            meta = json.load(f)
        check(meta["success"] is succ, f"meta.success == {succ}")
        check(meta["frames"] == n_exp, f"meta.frames == {n_exp}")
        check(not meta["writer_failed"], "writer 无故障")
        check(meta["queue_drained"], "队列已排空")
        check(not glob.glob(os.path.join(d, "*.tmp")), "无残留 .tmp（原子写）")
        # timestamp 键用于事后判断 chunk 边界的非均匀帧率
        check("timestamp" in frames[0], "pkl 含 timestamp 键")

    # 根目录 CSV 索引
    csv_path = os.path.join(save_dir, "episode_success.csv")
    check(os.path.exists(csv_path), "episode_success.csv 已写入")
    with open(csv_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    check(len(lines) == 3, f"CSV 含表头 + 2 条记录（实际 {len(lines)} 行）")
    print("  CSV:", " | ".join(lines))

    shutil.rmtree(root)
    print("\n" + ("=" * 60))
    if FAILED:
        print(f"{len(FAILED)} 项失败:")
        for m in FAILED:
            print("  -", m)
        return 1
    print("全部检查通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
