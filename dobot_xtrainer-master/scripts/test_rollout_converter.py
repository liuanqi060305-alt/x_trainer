"""验证录制产物能被真实 converter 的完整性检查接受。

直接调用 openpi-rlt 的 convert_xtrainer_to_lerobot 内部函数（不依赖 lerobot 安装），
确认：_find_episode_dirs 能发现两条 episode、_episode_is_intact 全部通过、
_frame_indices 从 0 连续、_assemble_state/_assemble_action 能正确解出 14 维。
"""
import importlib.util
import os
import pathlib
import pickle
import shutil
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.rollout_recorder import RolloutRecorder, apply_gripper_from_action

# openpi-rlt 侧的 converter 路径，可用环境变量覆盖
CONV = os.environ.get(
    "XTRAINER_CONVERTER",
    "/home/iml/guisen/openpi-rlt/examples/xtrainer/convert_xtrainer_to_lerobot.py")
STATE_DIM, L_G, R_G = 14, 6, 13
FAILED = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def load_converter():
    """加载 converter 模块，用 stub 顶掉 lerobot/PIL/tyro 依赖以便只测完整性逻辑。"""
    for name, attrs in {
        "lerobot": {},
        "lerobot.common": {},
        "lerobot.common.datasets": {},
        "lerobot.common.datasets.lerobot_dataset": {
            "HF_LEROBOT_HOME": pathlib.Path("/tmp/_hf"),
            "LeRobotDataset": object,
        },
        "tyro": {"cli": lambda f: f},
    }.items():
        if name not in sys.modules:
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            sys.modules[name] = m
    spec = importlib.util.spec_from_file_location("conv", CONV)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeEnv:
    def __init__(self):
        self.q = np.full(STATE_DIM, 0.1)

    def _obs(self):
        jp = self.q.copy()
        jp[L_G] = jp[R_G] = 1.0
        return {"joint_positions": jp, "joint_velocities": jp.copy(),
                "ee_pos_quat": np.zeros(14), "gripper_position": np.array([1.0, 1.0])}

    def get_obs(self):
        return self._obs()

    def step(self, action, flag_in):
        self.q = np.asarray(action, dtype=np.float64).copy()
        return self._obs()


def main():
    root = tempfile.mkdtemp(prefix="rollout_conv_")
    save_dir = os.path.join(root, "collect_data")
    env = FakeEnv()
    rec = RolloutRecorder(save_dir, queue_size=32, writer_threads=2)

    la = np.asarray(env.get_obs()["joint_positions"], dtype=np.float32)
    la[L_G] = la[R_G] = 1.0
    eps = []
    for n in (30, 12):
        eps.append(rec.start_episode())
        obs = env.get_obs()
        apply_gripper_from_action(obs, la)
        for i in range(n):
            a = la.copy()
            a[:6] += 0.002 * (i + 1)
            a[7:13] += 0.002 * (i + 1)
            a[L_G] = 0.5 + 0.001 * i
            a[R_G] = 0.4 + 0.001 * i
            rec.add_frame(obs, a, tuple(
                np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(3)))
            obs = env.step(a, np.array([1, 1]))
            apply_gripper_from_action(obs, a)
            la = a
        rec.end_episode(success=(n == 30), reason="operator")
    rec.close()

    print("\n=== 用真实 converter 逻辑校验 ===")
    conv = load_converter()
    raw = pathlib.Path(save_dir)

    found = conv._find_episode_dirs(raw)
    check(len(found) == 2, f"_find_episode_dirs 发现 2 条 episode（实际 {len(found)}）")
    check({d.name for d in found} == set(eps), "发现的 episode 目录名与录制一致")

    for d, n_exp in zip(sorted(found), (30, 12)):
        idxs = conv._frame_indices(d)
        check(idxs == list(range(n_exp)),
              f"{d.name}: _frame_indices 为 0..{n_exp - 1} 连续")
        check(conv._episode_is_intact(d, idxs) is True,
              f"{d.name}: _episode_is_intact 通过（不会被 SKIP）")

        with open(d / "observation" / "0.pkl", "rb") as f:
            obs0 = pickle.load(f)
        st = conv._assemble_state(obs0)
        ac = conv._assemble_action(obs0)
        check(st.shape == (14,) and st.dtype == np.float32,
              f"{d.name}: _assemble_state -> float32 (14,)")
        check(ac.shape == (14,) and ac.dtype == np.float32,
              f"{d.name}: _assemble_action -> float32 (14,)")
        # converter 只按名取键，多出来的 timestamp 不应干扰
        check("timestamp" in obs0, f"{d.name}: 额外 timestamp 键存在且不影响 converter")

        # 图像可被 PIL 正常读出且尺寸正确
        from PIL import Image
        for cam, key in (("topImg", "image"), ("leftImg", "left_wrist_image"),
                         ("rightImg", "right_wrist_image")):
            im = Image.open(d / cam / "0.jpg")
            check(im.size == (640, 480), f"{d.name}/{cam}: 640x480（-> {key}）")

    shutil.rmtree(root, ignore_errors=True)
    print("\n" + "=" * 60)
    if FAILED:
        print(f"{len(FAILED)} 项失败:")
        for m in FAILED:
            print("  -", m)
        return 1
    print("converter 端到端校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
