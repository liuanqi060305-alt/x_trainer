"""VLA rollout 数据录制器。

在策略推理执行时，把每个控制帧的 obs / action / 三路图像落盘，格式与人工遥操作采集
（`experiments/run_control.py`）一致，并额外记录 per-episode 成功标签，供 openpi-rlt
离线 actor-critic 使用。

设计要点（详见 docs/vla_rollout数据采集.md）：
- 主循环只做「快照 + 入队」，实际编码落盘在 writer 线程，避免拖慢 30Hz 控制环。
- 队列项自包含：入队时四个绝对路径已算完，writer 不读任何可变状态。否则 episode
  切换瞬间队列里的尾帧会被写进下一个 episode 的目录。
- 队列满不丢帧（丢帧造成帧号空洞，整条 episode 会被下游判废），但 put 带超时；
  writer 线程死掉时置 failed 事件，由主循环发现并停机，而不是让控制环永久阻塞。
- meta.json 原子写、且在队列排空后才写：它的存在即代表「这条 episode 完整且已标注」。
  下游必须把「无 meta.json」当作 skip 而非 success（因为 Episode.success 默认 True）。
"""
import csv
import json
import os
import pickle
import queue
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

# 与采集侧一致的目录名
IMG_DIRS = ("topImg", "leftImg", "rightImg")
OBS_DIR = "observation"

# 夹爪在 14 维 qpos 中的索引
LEFT_GRIPPER_IDX = 6
RIGHT_GRIPPER_IDX = 13

_SENTINEL = object()


class RolloutRecorder:
    """把推理 rollout 逐帧落盘，每条 episode 一个时间戳目录。

    典型用法：
        rec = RolloutRecorder(save_dir)
        rec.start_episode()
        rec.add_frame(obs, action, (top, left, right))   # 每个控制帧
        rec.end_episode(success=True, reason="operator_ok")
        rec.close()
    """

    def __init__(self, save_dir: str, queue_size: int = 32, writer_threads: int = 2,
                 put_timeout: float = 0.5):
        self.save_dir = os.path.abspath(save_dir)
        os.makedirs(self.save_dir, exist_ok=True)

        self._q: "queue.Queue" = queue.Queue(maxsize=queue_size)
        self._put_timeout = put_timeout
        self._writer_failed = threading.Event()
        self._writer_error: Optional[BaseException] = None

        # 仅主循环访问，无需加锁
        self._ep_dir: Optional[str] = None
        self._ep_id: Optional[str] = None
        self._idx = 0
        self._last_dt = 0            # 保证时间戳目录名单调递增
        self._accepting = False      # 收尾时置 False，add_frame 直接返回
        self._queue_high_water = 0
        self._frame_wall_times: list = []

        self._threads = [
            threading.Thread(target=self._writer_loop, name=f"rollout-writer-{i}", daemon=True)
            for i in range(max(1, writer_threads))
        ]
        for t in self._threads:
            t.start()

    # ---------- 对外状态 ----------

    @property
    def recording(self) -> bool:
        return self._ep_dir is not None and self._accepting

    @property
    def writer_failed(self) -> bool:
        return self._writer_failed.is_set()

    @property
    def writer_error(self) -> Optional[BaseException]:
        return self._writer_error

    @property
    def episode_id(self) -> Optional[str]:
        return self._ep_id

    @property
    def frame_count(self) -> int:
        return self._idx

    # ---------- episode 生命周期 ----------

    def start_episode(self) -> str:
        """新建一个 episode 目录并开始接收帧。返回 episode id（时间戳字符串）。"""
        if self._ep_dir is not None:
            raise RuntimeError("上一条 episode 尚未 end_episode，不能重复 start")

        # 秒级时间戳会在 1 秒内撞车，而目录已存在时 makedirs(exist_ok) 是 no-op，
        # 会导致两条 episode 静默共用目录。用单调递增保证唯一，且保持纯数字
        # （scripts/4_collect2train_data.py 会对目录名做 int() 排序）。
        dt = int(time.strftime("%Y%m%d%H%M%S", time.localtime()))
        if dt <= self._last_dt:
            dt = self._last_dt + 1
        self._last_dt = dt

        ep_id = str(dt)
        ep_dir = os.path.join(self.save_dir, ep_id)
        os.makedirs(os.path.join(ep_dir, OBS_DIR), exist_ok=True)
        for d in IMG_DIRS:
            os.makedirs(os.path.join(ep_dir, d), exist_ok=True)

        self._ep_dir = ep_dir
        self._ep_id = ep_id
        self._idx = 0
        self._queue_high_water = 0
        self._frame_wall_times = []
        self._accepting = True
        print(f"[rollout] start episode {ep_id} -> {ep_dir}")
        return ep_id

    def add_frame(self, obs: Dict[str, Any], action: np.ndarray,
                  images: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        """入队一帧。images 顺序为 (top, left, right)。

        必须在下发 action 之前调用（「先存后 step」），使 obs 是施加 action 之前的状态，
        从而满足下游假设的 control[t] ≈ joint_positions[t+1]。
        """
        if not self._accepting or self._ep_dir is None:
            return
        if self._writer_failed.is_set():
            # 让调用方通过 writer_failed 决策，这里不再堆积
            return

        idx = self._idx
        ep_dir = self._ep_dir

        # 深快照：浅拷贝会与主循环共享 ndarray，随后的夹爪覆写会与 writer 线程竞争同一块内存
        obs_snap = {k: np.array(v, copy=True) for k, v in obs.items()}
        obs_snap["control"] = np.array(action, copy=True)
        obs_snap["timestamp"] = time.time()  # chunk 边界上帧率不均匀，留时间戳便于事后判断

        # 图像必须真拷贝，且必须显式指定 copy=True：
        # np.ascontiguousarray 对已连续的输入会**返回同一对象**（不拷贝），而相机线程
        # 现在存的正是连续数组，用它会得到一个别名而非快照。
        # 连续数组的拷贝很便宜（三路约 0.07ms），换来的是「入队即定格」的确定语义。
        imgs = tuple(np.array(im, copy=True, order="C") for im in images)

        # 路径在入队时全部算完，writer 不碰任何可变状态
        item = (
            os.path.join(ep_dir, OBS_DIR, f"{idx}.pkl"),
            tuple(os.path.join(ep_dir, d, f"{idx}.jpg") for d in IMG_DIRS),
            obs_snap,
            imgs,
        )

        try:
            self._q.put(item, timeout=self._put_timeout)
        except queue.Full:
            # 不丢帧：宁可让上层停机，也不产出带空洞的 episode
            self._writer_failed.set()
            self._writer_error = RuntimeError(
                "rollout 写盘队列持续满（writer 线程可能已死或磁盘过慢）")
            print("[rollout][ERROR] 队列满且超时，中止录制")
            return

        self._idx += 1
        self._queue_high_water = max(self._queue_high_water, self._q.qsize())
        self._frame_wall_times.append(obs_snap["timestamp"])

    def end_episode(self, success: bool, reason: str = "",
                    extra_meta: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """收尾当前 episode：排空队列 → 截断残帧 → 原子写 meta.json。

        extra_meta：可选,合并进 meta.json 的额外字段(如接管场景的 intervention_events /
        total_steps / final_state)。固定字段优先,extra_meta 不覆盖它们。
        返回 episode 目录路径；没有进行中的 episode 时返回 None。
        """
        if self._ep_dir is None:
            return None

        ep_dir, ep_id = self._ep_dir, self._ep_id
        self._accepting = False          # 1) 停止接收新帧

        drained = self._drain(timeout=30.0)  # 2) 等 writer 排空
        n_kept = self._truncate_ragged(ep_dir)  # 3) 截断到四个目录的公共最小帧数

        hz, max_gap = self._rate_stats()
        meta = {
            "episode_id": ep_id,
            "success": bool(success),
            "end_reason": reason,
            "frames": n_kept,
            "frames_enqueued": self._idx,
            "queue_high_water": self._queue_high_water,
            "achieved_hz": hz,
            "max_frame_gap_s": max_gap,
            "queue_drained": drained,
            "writer_failed": self._writer_failed.is_set(),
        }
        if extra_meta:
            # 额外字段合并,但固定字段(上面那些)不被覆盖,保证下游解析口径稳定
            for k, v in extra_meta.items():
                meta.setdefault(k, v)
        self._write_meta_atomic(ep_dir, meta)   # 4) 原子写，存在即代表完整且已标注
        self._append_index_csv(meta)

        print(f"[rollout] end episode {ep_id}: success={success} reason={reason} "
              f"frames={n_kept} hz={hz} qhw={self._queue_high_water}")

        self._ep_dir = None
        self._ep_id = None
        return ep_dir

    def discard_episode(self, reason: str = "") -> None:
        """丢弃当前 episode：停止接收帧、排空队列后删掉整个 episode 目录，不写 meta.json。

        用于「只保存成功数据」的场景(接管脚本按 q 放弃本条)。与 end_episode 的区别：
        不落 meta.json、不进 episode_success.csv、物理删除目录，事后目录里不留半条数据。
        必须先排空 writer 队列再删,否则 writer 线程可能在删除后又往回写、重建残目录。
        """
        if self._ep_dir is None:
            return
        ep_dir, ep_id = self._ep_dir, self._ep_id
        self._accepting = False
        self._drain(timeout=30.0)   # 等 writer 把在途帧写完(或队列空),避免删后重建
        try:
            import shutil
            shutil.rmtree(ep_dir, ignore_errors=True)
        except Exception as e:  # noqa: BLE001
            print(f"[rollout][WARN] 丢弃 episode {ep_id} 删目录失败: {e!r}")
        print(f"[rollout] discard episode {ep_id}: reason={reason}（已删除，不保存）")
        self._ep_dir = None
        self._ep_id = None

    def close(self) -> None:
        """停止 writer 线程（应在 end_episode 之后调用）。"""
        for _ in self._threads:
            try:
                self._q.put_nowait(_SENTINEL)
            except queue.Full:
                pass
        for t in self._threads:
            t.join(timeout=5.0)

    # ---------- 内部 ----------

    def _drain(self, timeout: float) -> bool:
        """等队列排空。返回是否在超时内排空。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._q.unfinished_tasks == 0:
                return True
            if self._writer_failed.is_set() and self._q.empty():
                return False
            time.sleep(0.02)
        print("[rollout][WARN] 排空队列超时，可能有帧未落盘")
        return False

    @staticmethod
    def _count(d: str, ext: str) -> int:
        if not os.path.isdir(d):
            return 0
        return sum(1 for f in os.listdir(d) if f.endswith(ext))

    def _truncate_ragged(self, ep_dir: str) -> int:
        """把 episode 截断到四个目录的公共最小帧数，删掉参差的尾部。

        writer 把 pkl 放在最后写，所以「有图无 pkl」的残帧会被这一步清掉。
        下游 converter 只查数量相等，不查空洞，所以这里必须自己保证一致。
        """
        counts = [self._count(os.path.join(ep_dir, OBS_DIR), ".pkl")]
        counts += [self._count(os.path.join(ep_dir, d), ".jpg") for d in IMG_DIRS]
        n = min(counts)

        if max(counts) != n:
            print(f"[rollout] 截断参差尾帧: counts={counts} -> {n}")
        for idx in range(n, max(counts)):
            for path in [os.path.join(ep_dir, OBS_DIR, f"{idx}.pkl")] + \
                        [os.path.join(ep_dir, d, f"{idx}.jpg") for d in IMG_DIRS]:
                if os.path.exists(path):
                    os.remove(path)
        return n

    def _rate_stats(self):
        ts = self._frame_wall_times
        if len(ts) < 2:
            return None, None
        gaps = np.diff(np.asarray(ts))
        span = ts[-1] - ts[0]
        hz = round(float((len(ts) - 1) / span), 2) if span > 0 else None
        return hz, round(float(gaps.max()), 3)

    @staticmethod
    def _write_meta_atomic(ep_dir: str, meta: dict) -> None:
        path = os.path.join(ep_dir, "meta.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _append_index_csv(self, meta: dict) -> None:
        """根目录索引，仅便于人工查阅；真值来源是每个 episode 的 meta.json。"""
        path = os.path.join(self.save_dir, "episode_success.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["episode_id", "success", "end_reason", "frames"])
            w.writerow([meta["episode_id"], int(meta["success"]),
                        meta["end_reason"], meta["frames"]])

    def _writer_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is _SENTINEL:
                self._q.task_done()
                return
            try:
                pkl_path, img_paths, obs_snap, imgs = item
                # 先写图，pkl 最后写：这样「有图无 pkl」即可判定为残帧
                for path, im in zip(img_paths, imgs):
                    if not cv2.imwrite(path, im):
                        raise IOError(f"cv2.imwrite 失败: {path}")
                with open(pkl_path, "wb") as f:
                    pickle.dump(obs_snap, f)
            except BaseException as e:  # noqa: BLE001 - 线程内必须兜住一切
                if self._writer_error is None:
                    self._writer_error = e
                self._writer_failed.set()
                print(f"[rollout][ERROR] writer 线程异常: {e!r}")
            finally:
                self._q.task_done()


def apply_gripper_from_action(obs: Dict[str, Any], action: np.ndarray) -> Dict[str, Any]:
    """把 action 的夹爪值写进 obs 的 6/13 位，与采集侧 run_control.py:461-462 一致。

    从机器人读回的夹爪恒为 1.0（dobot.py 里 gripper_pos 硬编码），不覆写则 qpos 的
    夹爪维度是常量废数据，而夹爪正是任务成败的关键维度。就地修改并返回同一个 obs。
    """
    jp = obs.get("joint_positions")
    if jp is None:
        return obs
    jp[LEFT_GRIPPER_IDX] = action[LEFT_GRIPPER_IDX]
    jp[RIGHT_GRIPPER_IDX] = action[RIGHT_GRIPPER_IDX]
    return obs
