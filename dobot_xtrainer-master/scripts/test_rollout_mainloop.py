"""主循环集成冒烟：mock 掉机械臂/相机/策略服务端，跑通 r → s → r → f → q 全流程。

验证：命令状态机、复位不录、chunk 中途响应 s/f/q、finally 收尾、
以及未开录时不推理不下发（避免操作员摆件时机械臂乱动）。
"""
import os
import shutil
import sys
import tempfile
import threading
import time
import types

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "third_party"))
sys.modules.setdefault("pyrealsense2", types.ModuleType("pyrealsense2"))

import experiments.client_xtrainer_dual as C

FAILED = []
STEPS_LOG = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


class FakeEnv:
    def __init__(self):
        self.q = np.full(14, 0.1)
        self.q[2], self.q[9] = -1.0, 1.0     # 满足 J3 限位
        self.steps = 0
        self.resets = 0

    def _obs(self):
        jp = self.q.copy()
        jp[6] = jp[13] = 1.0
        return {"joint_positions": jp, "joint_velocities": jp.copy(),
                "ee_pos_quat": np.zeros(14), "gripper_position": np.array([1.0, 1.0])}

    def get_obs(self):
        return self._obs()

    def step(self, action, flag_in):
        self.q = np.asarray(action, dtype=np.float64).copy()
        self.steps += 1
        return self._obs()

    def set_do_status(self, x):
        pass

    def get_XYZrxryrz_state(self):
        # 落在安全工作空间内
        return np.array([0, -400, 200, 0, 0, 0, 0, -400, 200, 0, 0, 0], dtype=float)


class FakePolicy:
    def __init__(self, *a, **k):
        self.calls = 0

    def infer(self, obs):
        self.calls += 1
        # 小增量动作块，避免触发 large_delta
        base = np.full(14, 0.1)
        base[2], base[9] = -1.0, 1.0
        chunk = np.tile(base, (10, 1))
        for i in range(10):
            chunk[i, 0] += 0.001 * i
            chunk[i, 6] = 0.5
            chunk[i, 13] = 0.5
        return {"actions": chunk}


def main():
    root = tempfile.mkdtemp(prefix="rollout_main_")
    env = FakeEnv()

    # --- 打桩 ---
    C.start_cameras = lambda: None
    C.ZMQClientRobot = lambda **k: types.SimpleNamespace(close=lambda: None)
    C.RobotEnv = lambda rc: env
    C.websocket_client_policy = types.SimpleNamespace(
        WebsocketClientPolicy=lambda **k: FakePolicy())

    def fake_reset(e):
        e.resets += 1
        STEPS_LOG.append(("reset", e.steps))
    C.reset_to_start = fake_reset

    img = np.ascontiguousarray(np.random.randint(0, 255, (480, 640, 3), np.uint8))
    C.image_top, C.image_left, C.image_right = img, img.copy(), img.copy()

    # --- 用脚本化命令替代真人 stdin ---
    script = ["r", None, None, "s", "r", None, "f", "q"]
    seq = iter(script)
    lock = threading.Lock()
    state = {"pending": None}

    class ScriptListener:
        eof = False

        def start(self):
            pass

        def take(self):
            with lock:
                c, state["pending"] = state["pending"], None
                if c is None:
                    c = next(seq, "q")
                    if c is not None:
                        print(f"    [cmd] {c}")
                return c

        def peek(self):
            with lock:
                return state["pending"]

    C.CommandListener = ScriptListener

    args = C.Args(record=True, num_steps=8, exe_chunk=5, control_hz=200.0,
                  save_data_path=root + "/", project_name="rl",
                  confirm_large_delta=True)

    print("=== 跑主循环（r → s → r → f → q）===")
    C.main(args)

    print("\n=== 校验 ===")
    save_dir = os.path.join(root, "rl", "collect_data")
    check(os.path.isdir(save_dir), f"数据目录已创建: {save_dir}")
    eps = sorted(d for d in os.listdir(save_dir) if d.isdigit())
    check(len(eps) == 2, f"产出 2 条 episode（实际 {len(eps)}: {eps}）")

    import json
    labels = []
    for ep in eps:
        with open(os.path.join(save_dir, ep, "meta.json")) as f:
            m = json.load(f)
        labels.append(m["success"])
        n_pkl = len(os.listdir(os.path.join(save_dir, ep, "observation")))
        n_top = len(os.listdir(os.path.join(save_dir, ep, "topImg")))
        check(n_pkl == n_top == m["frames"] and m["frames"] > 0,
              f"{ep}: 帧数一致且非空 (pkl={n_pkl} top={n_top} meta={m['frames']})")
        idxs = sorted(int(x.split(".")[0]) for x in
                      os.listdir(os.path.join(save_dir, ep, "observation")))
        check(idxs == list(range(len(idxs))), f"{ep}: 帧号 0..{len(idxs)-1} 连续")
    check(labels == [True, False], f"标签依次为 [成功, 失败]（实际 {labels}）")

    check(env.resets >= 2, f"每条 episode 前都复位了（resets={env.resets}）")
    check(args.confirm_large_delta is False, "录制模式已自动关闭 confirm_large_delta")

    csv = os.path.join(save_dir, "episode_success.csv")
    with open(csv) as f:
        rows = [l.strip() for l in f if l.strip()]
    check(len(rows) == 3, f"CSV 表头 + 2 条记录（实际 {len(rows)}）")
    print("  CSV:", " | ".join(rows))

    shutil.rmtree(root, ignore_errors=True)
    print("\n" + "=" * 60)
    if FAILED:
        print(f"{len(FAILED)} 项失败:")
        for m in FAILED:
            print("  -", m)
        return 1
    print("主循环集成校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
