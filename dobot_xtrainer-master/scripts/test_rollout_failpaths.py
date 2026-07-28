"""验证故障路径：残帧截断、writer 故障、中断收尾、图像快照隔离。"""
import glob
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments.rollout_recorder as rr
from experiments.rollout_recorder import RolloutRecorder

FAILED = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def mkobs():
    jp = np.full(14, 0.1)
    return {"joint_positions": jp, "joint_velocities": jp.copy(),
            "ee_pos_quat": np.zeros(14), "gripper_position": np.array([1.0, 1.0])}


def imgs():
    return tuple(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(3))


def t_truncate(root):
    """人为制造残帧（有图无 pkl），验证收尾时被截断到公共最小帧数。"""
    print("\n=== 残帧截断 ===")
    sd = os.path.join(root, "trunc")
    rec = RolloutRecorder(sd, writer_threads=1)
    ep = rec.start_episode()
    a = np.full(14, 0.2, dtype=np.float32)
    for _ in range(10):
        rec.add_frame(mkobs(), a, imgs())
    time.sleep(0.5)
    d = os.path.join(sd, ep)
    # 模拟被 kill 在写 pkl 之前：补 3 张图但不补 pkl
    for cam in ("topImg", "leftImg", "rightImg"):
        import cv2
        cv2.imwrite(os.path.join(d, cam, "10.jpg"),
                    np.zeros((480, 640, 3), dtype=np.uint8))
    rec.end_episode(success=True, reason="test")
    rec.close()

    n_pkl = len(glob.glob(os.path.join(d, "observation", "*.pkl")))
    n_top = len(glob.glob(os.path.join(d, "topImg", "*.jpg")))
    check(n_pkl == n_top == 10, f"残帧已截断，四目录一致为 10（pkl={n_pkl} top={n_top}）")
    with open(os.path.join(d, "meta.json")) as f:
        check(json.load(f)["frames"] == 10, "meta.frames 记录截断后的真实帧数")


def t_writer_fail(root):
    """writer 线程写盘失败时，必须置 writer_failed 而不是静默丢帧或永久阻塞。"""
    print("\n=== writer 故障可见性 ===")
    sd = os.path.join(root, "wfail")
    rec = RolloutRecorder(sd, queue_size=4, writer_threads=1)
    rec.start_episode()
    orig = rr.cv2.imwrite
    rr.cv2.imwrite = lambda *a, **k: False   # 模拟磁盘满 / 路径不可写
    try:
        a = np.full(14, 0.2, dtype=np.float32)
        t0 = time.time()
        for _ in range(40):
            rec.add_frame(mkobs(), a, imgs())
            if rec.writer_failed:
                break
        elapsed = time.time() - t0
        check(rec.writer_failed, "writer 故障已被检测到（主循环可据此停机）")
        check(elapsed < 20, f"未永久阻塞控制环（耗时 {elapsed:.1f}s）")
        check(rec.writer_error is not None, f"保留了错误对象: {type(rec.writer_error).__name__}")
    finally:
        rr.cv2.imwrite = orig
    rec.end_episode(success=False, reason="writer_failed")
    rec.close()
    with open(os.path.join(sd, rec_last_ep(sd), "meta.json")) as f:
        m = json.load(f)
    check(m["writer_failed"] is True and m["success"] is False,
          "meta 记录了 writer_failed 且标签为失败")


def rec_last_ep(sd):
    return sorted(d for d in os.listdir(sd) if d.isdigit())[-1]


def t_abort(root):
    """中断（未调 end_episode 就退出）后，目录不该留下无 meta.json 的 episode。"""
    print("\n=== 中断收尾（无 meta.json 必须视为丢弃）===")
    sd = os.path.join(root, "abort")
    rec = RolloutRecorder(sd, writer_threads=1)
    ep = rec.start_episode()
    a = np.full(14, 0.2, dtype=np.float32)
    for _ in range(5):
        rec.add_frame(mkobs(), a, imgs())
    # 模拟 finally 里的收尾（client 的 finally 就是这么做的）
    rec.end_episode(success=False, reason="aborted")
    rec.close()
    d = os.path.join(sd, ep)
    check(os.path.exists(os.path.join(d, "meta.json")), "中断路径也写出了 meta.json")
    with open(os.path.join(d, "meta.json")) as f:
        m = json.load(f)
    check(m["success"] is False and m["end_reason"] == "aborted",
          "中断的 episode 标记为失败(aborted)，不会被下游当成成功")


def t_snapshot(root):
    """入队后修改原 obs / 图像，不应影响已落盘内容（深快照隔离）。"""
    print("\n=== 快照隔离 ===")
    import pickle
    sd = os.path.join(root, "snap")
    rec = RolloutRecorder(sd, writer_threads=1)
    ep = rec.start_episode()
    obs = mkobs()
    a = np.full(14, 0.7, dtype=np.float32)
    im = imgs()
    first_px = im[0][0, 0].copy()
    rec.add_frame(obs, a, im)
    # 入队后立刻改原对象：模拟主循环的夹爪覆写与相机线程刷新
    obs["joint_positions"][:] = 999.0
    im[0][:, :, :] = 0
    a[:] = -1.0
    time.sleep(0.5)
    rec.end_episode(success=True, reason="test")
    rec.close()
    d = os.path.join(sd, ep)
    with open(os.path.join(d, "observation", "0.pkl"), "rb") as f:
        saved = pickle.load(f)
    check(not np.any(saved["joint_positions"] == 999.0),
          "落盘 obs 未被入队后的修改污染")
    check(np.allclose(saved["control"], 0.7), "落盘 control 未被入队后的修改污染")
    import cv2
    px = cv2.imread(os.path.join(d, "topImg", "0.jpg"))[0, 0]
    check(px.mean() > 0 and abs(int(px.mean()) - int(first_px.mean())) < 40,
          f"落盘图像是入队时刻的快照（非置零后的）px={px} orig={first_px}")


def main():
    root = tempfile.mkdtemp(prefix="rollout_fail_")
    try:
        t_truncate(root)
        t_writer_fail(root)
        t_abort(root)
        t_snapshot(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("\n" + "=" * 60)
    if FAILED:
        print(f"{len(FAILED)} 项失败:")
        for m in FAILED:
            print("  -", m)
        return 1
    print("故障路径校验通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
