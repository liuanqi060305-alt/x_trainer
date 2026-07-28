#!/usr/bin/env python3
"""校验 VLA rollout 录制产物（report-only，绝不删任何东西）。

为什么不直接用 scripts/check_episodes.py：
  1. 它有 4 处硬编码（DATA_DIR、"2026*" glob、[:101] 上限、以及写死 plug_and_unplug_task
     的待删列表与删除脚本输出路径），指向 rollout 目录会生成一个指向人工示教数据的
     delete_bad_episodes.sh。
  2. 它把帧长 300-800 之外的一律判为 abnormal。而 rollout 里「操作员按 f 提前终止的短
     episode」恰恰是有价值的负样本，不该被当垃圾。

本脚本只报告，不产出删除脚本。检查项：
  - 帧号从 0 连续无空洞
  - observation/ 与三路图像的帧号集合完全相同（converter 数量相等但集合不同会直接崩）
  - 无 0 字节文件（converter 只查第 0 帧图像）
  - meta.json 存在且含 success 标签（缺 meta.json 的 episode 下游必须 skip 而非当成功）
  - control[t] ≈ joint_positions[t+1]（converter 假设的时序关系）
  - 夹爪维非常量（读回恒为 1.0，未被 action 覆写就是废数据）

用法：
  python scripts/check_rollout_episodes.py --data_dir <rollout collect_data 目录>
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np

IMG_DIRS = ("topImg", "leftImg", "rightImg")
L_G, R_G = 6, 13


def frame_idx(d, ext):
    if not os.path.isdir(d):
        return set()
    out = set()
    for f in glob.glob(os.path.join(d, "*" + ext)):
        try:
            out.add(int(os.path.basename(f).split(".")[0]))
        except ValueError:
            pass
    return out


def check_episode(ep_dir):
    """返回 (issues, info)。issues 非空即该 episode 有问题。"""
    issues, info = [], {}

    sets = {"observation": frame_idx(os.path.join(ep_dir, "observation"), ".pkl")}
    for cam in IMG_DIRS:
        sets[cam] = frame_idx(os.path.join(ep_dir, cam), ".jpg")
    info["counts"] = {k: len(v) for k, v in sets.items()}

    obs_idx = sets["observation"]
    if not obs_idx:
        return ["observation/ 为空"], info

    # 帧号连续性
    n = len(obs_idx)
    if obs_idx != set(range(n)):
        missing = sorted(set(range(max(obs_idx) + 1)) - obs_idx)[:10]
        issues.append(f"帧号不是 0..{n-1} 连续（缺失示例 {missing}）")

    # 四目录帧号集合必须完全相同
    for cam in IMG_DIRS:
        if sets[cam] != obs_idx:
            only_img = sorted(sets[cam] - obs_idx)[:5]
            only_obs = sorted(obs_idx - sets[cam])[:5]
            issues.append(f"{cam} 与 observation 帧号集合不同"
                          f"（仅图像 {only_img} / 仅 obs {only_obs}）"
                          f"[注意：数量相等但集合不同会让 converter 抛 FileNotFoundError]")

    # 0 字节文件
    empties = []
    for i in sorted(obs_idx):
        for p in [os.path.join(ep_dir, "observation", f"{i}.pkl")] + \
                 [os.path.join(ep_dir, c, f"{i}.jpg") for c in IMG_DIRS]:
            if os.path.exists(p) and os.path.getsize(p) == 0:
                empties.append(os.path.relpath(p, ep_dir))
    if empties:
        issues.append(f"{len(empties)} 个 0 字节文件，示例 {empties[:3]}")

    # meta.json / 成功标签
    mp = os.path.join(ep_dir, "meta.json")
    if not os.path.exists(mp):
        issues.append("缺 meta.json —— 下游必须视为 skip，绝不能当成 success")
    else:
        try:
            with open(mp) as f:
                meta = json.load(f)
            info["success"] = meta.get("success")
            info["end_reason"] = meta.get("end_reason", "")
            info["achieved_hz"] = meta.get("achieved_hz")
            info["max_gap_s"] = meta.get("max_frame_gap_s")
            if "success" not in meta:
                issues.append("meta.json 缺 success 字段")
            if meta.get("writer_failed"):
                issues.append("meta.writer_failed=True（录制期间写盘出过错）")
            if meta.get("frames") != len(obs_idx):
                issues.append(f"meta.frames={meta.get('frames')} 与实际 {len(obs_idx)} 不符")
        except Exception as e:  # noqa: BLE001
            issues.append(f"meta.json 解析失败: {e!r}")

    # 时序关系 + 夹爪
    try:
        frames = []
        for i in sorted(obs_idx):
            with open(os.path.join(ep_dir, "observation", f"{i}.pkl"), "rb") as f:
                frames.append(pickle.load(f))
        need = {"joint_positions", "control"}
        miss = need - set(frames[0].keys())
        if miss:
            issues.append(f"pkl 缺键 {miss}")
        else:
            errs = []
            grip_bad = 0
            for t in range(len(frames) - 1):
                c = np.asarray(frames[t]["control"], dtype=np.float64)
                q = np.asarray(frames[t + 1]["joint_positions"], dtype=np.float64)
                errs.append(np.abs(c - q).max())
                if not (c[L_G] == q[L_G] and c[R_G] == q[R_G]):
                    grip_bad += 1
            if errs:
                info["max_ctrl_err"] = round(float(max(errs)), 5)
                if max(errs) >= 0.02:
                    issues.append(f"control[t] 与 joint_positions[t+1] 偏差过大 "
                                  f"({max(errs):.4f} >= 0.02)，可能存/step 顺序反了")
                if grip_bad:
                    issues.append(f"{grip_bad} 帧夹爪维 control[t] != joint_positions[t+1]")
            gl = np.array([f["joint_positions"][L_G] for f in frames])
            info["grip_std"] = round(float(gl.std()), 5)
            if gl.std() < 1e-9:
                issues.append(f"左夹爪维恒定为 {gl[0]:.3f} —— 未被 action 覆写，是废数据")
    except Exception as e:  # noqa: BLE001
        issues.append(f"读取 pkl 失败: {e!r}")

    return issues, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="rollout 的 collect_data 目录")
    a = ap.parse_args()

    eps = sorted(d for d in glob.glob(os.path.join(a.data_dir, "*"))
                 if os.path.isdir(d) and os.path.basename(d).isdigit())
    if not eps:
        print(f"在 {a.data_dir} 下没找到 episode 目录（应为纯数字时间戳）")
        return 1

    print(f"检查 {len(eps)} 条 episode（report-only，不删除任何文件）\n")
    bad, n_succ, n_fail, frames_all = [], 0, 0, []
    for d in eps:
        name = os.path.basename(d)
        issues, info = check_episode(d)
        frames_all.append(info["counts"].get("observation", 0))
        if info.get("success") is True:
            n_succ += 1
        elif info.get("success") is False:
            n_fail += 1
        tag = "OK  " if not issues else "BAD "
        extra = (f"success={info.get('success')} reason={info.get('end_reason','')} "
                 f"hz={info.get('achieved_hz')} err={info.get('max_ctrl_err')} "
                 f"gripstd={info.get('grip_std')}")
        print(f"[{tag}] {name}  frames={info['counts'].get('observation', 0)}  {extra}")
        for it in issues:
            print(f"         - {it}")
        if issues:
            bad.append(name)

    print("\n" + "=" * 70)
    print(f"总计 {len(eps)} 条：成功 {n_succ} / 失败 {n_fail} / 无标签 {len(eps)-n_succ-n_fail}")
    if frames_all:
        print(f"帧长：min={min(frames_all)} max={max(frames_all)} "
              f"mean={np.mean(frames_all):.0f}")
        print("（注：短 episode 多为操作员提前判失败，属正常负样本，不按 300-800 判废）")
    if bad:
        print(f"\n有问题的 {len(bad)} 条：{', '.join(bad)}")
        print("本脚本只报告，请人工确认后再决定如何处理。")
        return 1
    print("\n全部 episode 通过检查")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
