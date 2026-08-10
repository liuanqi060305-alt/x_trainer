"""从人工接管数据生成带「接管标注」的回放视频。

在三路相机横向拼接的基础上，叠加每帧的控制来源：
  - 人接管帧(is_human==1 / action_source=="human")：红色粗边框 + "HUMAN TAKEOVER"
  - VLA 自主帧：绿色 "VLA"
底部进度条按帧标红/绿，一眼看出整条 episode 里哪几段是人做的。

数据来源：experiments/client_xtrainer_intervention.py 录制的 episode 目录，
每帧 observation/<i>.pkl 含 is_human / action_source / control_mode / intervention_id。
兼容旧数据（无 is_human 时回退用 action_source 判断）。

用法：
    python scripts/replay_intervention.py <episode目录> [--fps 10] [--out x.mp4]
    默认 fps=10（对齐 control_hz=10）；默认输出 <目录>/replay_labeled.mp4
"""
import os
import argparse
import pickle
import cv2
import numpy as np

CAMS = ["topImg", "leftImg", "rightImg"]   # 拼接顺序：上 / 左 / 右
W, H = 640, 480
BAR_H = 24                                  # 底部进度条高度


def frame_indices(traj_dir):
    d = os.path.join(traj_dir, "topImg")
    if not os.path.isdir(d):
        raise SystemExit(f"[ERROR] 找不到 topImg 目录: {d}")
    idxs = [int(f[:-4]) for f in os.listdir(d) if f.endswith(".jpg")]
    return sorted(idxs)


def load_labels(traj_dir, idxs):
    """读每帧 pkl 的接管标签，返回 {i: (is_human, source, iid)}。"""
    labels = {}
    obs_dir = os.path.join(traj_dir, "observation")
    for i in idxs:
        p = os.path.join(obs_dir, f"{i}.pkl")
        is_human, source, iid = 0, "?", 0
        if os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    o = pickle.load(f)
                source = str(o.get("action_source", "?"))
                if "is_human" in o:
                    is_human = int(o["is_human"])
                else:                       # 旧数据回退：用 action_source 判
                    is_human = int(source == "human")
                iid = int(o.get("intervention_id", 0))
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] 读 {p} 失败: {e!r}")
        labels[i] = (is_human, source, iid)
    return labels


def load_stitched(traj_dir, i, label):
    """读第 i 帧三路图横拼，叠加接管标注。缺帧黑底占位。"""
    is_human, source, iid = label
    imgs = []
    for cam in CAMS:
        p = os.path.join(traj_dir, cam, f"{i}.jpg")
        im = cv2.imread(p)
        if im is None:
            im = np.zeros((H, W, 3), dtype=np.uint8)
            cv2.putText(im, f"MISSING {cam}/{i}", (20, H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            im = cv2.resize(im, (W, H))
        cv2.putText(im, cam, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        imgs.append(im)
    canvas = np.concatenate(imgs, axis=1)   # (H, W*3, 3)
    fullw = canvas.shape[1]

    # 接管标注：人接管红框 + HUMAN，VLA 绿字
    if is_human:
        color = (0, 0, 255)                 # BGR 红
        tag = f"HUMAN TAKEOVER (id={iid})"
        cv2.rectangle(canvas, (0, 0), (fullw - 1, H - 1), color, 8)
    else:
        color = (0, 200, 0)                 # 绿
        tag = "VLA"
    cv2.putText(canvas, tag, (fullw // 2 - 160, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    cv2.putText(canvas, f"frame {i} | {source}", (10, H - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return canvas


def make_bar(idxs, labels, fullw):
    """整条 episode 的时间进度条：每帧一列，人接管红、VLA 绿。"""
    n = len(idxs)
    bar = np.zeros((BAR_H, fullw, 3), dtype=np.uint8)
    for col in range(fullw):
        i = idxs[min(int(col / fullw * n), n - 1)]
        is_human = labels[i][0]
        bar[:, col] = (0, 0, 255) if is_human else (0, 160, 0)
    return bar


def render_labeled_video(traj_dir, fps=10.0, out=None, verbose=True):
    """给一条 episode 目录生成带接管标注的 mp4。返回输出路径(无帧则返回 None)。

    可被脚本 main 调用，也可被录制脚本在按 s 存盘后自动调用（见
    client_xtrainer_intervention._end_or_discard_episode）。
    """
    traj_dir = traj_dir.rstrip("/")
    out_path = out or os.path.join(traj_dir, "replay_labeled.mp4")
    idxs = frame_indices(traj_dir)
    if not idxs:
        if verbose:
            print(f"[replay_intervention][WARN] {traj_dir} 下没有帧，跳过")
        return None

    labels = load_labels(traj_dir, idxs)
    n_human = sum(labels[i][0] for i in idxs)
    fullw = W * len(CAMS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (fullw, H + BAR_H))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频: {out_path}")

    if verbose:
        print(f"[replay_intervention] {traj_dir}")
        print(f"  帧数={len(idxs)}  人接管={n_human}  VLA={len(idxs)-n_human}  "
              f"fps={fps}  -> {out_path}")

    bar = make_bar(idxs, labels, fullw)
    for pos, i in enumerate(idxs):
        canvas = load_stitched(traj_dir, i, labels[i])
        # 底部进度条 + 当前位置游标（白色竖线）
        b = bar.copy()
        cur = int(pos / len(idxs) * fullw)
        cv2.line(b, (cur, 0), (cur, BAR_H), (255, 255, 255), 2)
        frame = np.concatenate([canvas, b], axis=0)
        writer.write(frame)
        if verbose and pos % 100 == 0:
            print(f"  写入 {pos}/{len(idxs)}")
    writer.release()
    if verbose:
        print(f"[replay_intervention] 完成: {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj_dir", help="episode 目录")
    ap.add_argument("--fps", type=float, default=10.0, help="帧率(默认10, 对齐 control_hz)")
    ap.add_argument("--out", default=None, help="输出 mp4 路径")
    args = ap.parse_args()
    render_labeled_video(args.traj_dir, fps=args.fps, out=args.out)


if __name__ == "__main__":
    main()
