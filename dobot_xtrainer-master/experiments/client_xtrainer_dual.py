"""XTrainer(Dobot Nova 双臂) openpi 策略推理客户端。

核心思路：
- I/O 沿用本项目：RealSense 三路相机后台线程 + ZMQClientRobot/RobotEnv 读写机械臂。
- 策略调用沿用 openpi：WebsocketClientPolicy.infer(obs) -> action chunk，逐帧下发。
- 保留 run_inference.py 的安全保护（关节增量、J3/J4 限位、XYZ 工作空间限位、三色灯报警）。

维度约定（14 维，与本项目 hdf5 训练数据 qpos 一致）：
    [L_j1..j6, L_gripper, R_j1..j6, R_gripper]
    关节单位为弧度，夹爪为 0~1 归一化，夹爪位于索引 6、13。

state_mode:
    "joint" —— state 取关节角(env.get_obs)，可完整闭环。
    "eef"   —— state 取末端位姿(env.get_XYZrxryrz_state, 12维) + 两臂夹爪补齐为 14 维。
    注意：无论 state_mode 为何，本版本 action 下发只支持关节空间（走 ServoJ）。
    若模型 action 输出为 eef，会抛 NotImplementedError（见 execute_action_chunk）。

运行前提：先在另一终端启动从手服务端 `python experiments/launch_nodes.py`，
并启动 openpi 策略服务端（websocket）。
"""
import sys
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
# 集成到本项目的 openpi 客户端（third_party/openpi_client）
sys.path.append(os.path.join(BASE_DIR, "third_party"))

import time
import threading

import cv2
import numpy as np
import tyro

from dobot_control.env import RobotEnv
from dobot_control.robots.robot_node import ZMQClientRobot
from dobot_control.cameras.realsense_camera import RealSenseCamera
from scripts.manipulate_utils import load_ini_data_camera, load_ini_data_hands

from openpi_client import image_tools
from openpi_client import websocket_client_policy

from experiments.rollout_recorder import RolloutRecorder, apply_gripper_from_action
from experiments import rollout_control
from experiments.rollout_control import CommandListener


# =========================
# 1. 参数定义
# =========================
@dataclass
class Args:
    # 策略服务端（openpi websocket）。https/http 会被自动改写为 wss/ws。
    host: str = "https://member.aicloud.szu.edu.cn:11443/inf-app/a20575769530593280343986/"
    # 端口。host 里已带端口（如 :11443）时留 None 即可，避免重复拼接。
    port: int | None = None
    api_key: str | None = None
    prompt: str = "Mating assembly of yellow male pin and blue female sleeve."

    # 从手机械臂服务端（本项目 ZMQ）
    robot_port: int = 6001
    hostname: str = "127.0.0.1"

    # state 语义标志：模型观测用关节还是末端位姿
    state_mode: Literal["joint", "eef"] = "joint"

    # 图像输入尺寸（pi0/pi0.5 常用 224）
    image_height: int = 224
    image_width: int = 224
    show_img: bool = True

    # 动作块执行：每个 chunk 只执行前 exe_chunk 帧（0 表示整块执行）
    exe_chunk: int = 25
    control_hz: float = 25.0
    num_steps: int = 9000

    # 是否启用大关节增量时的人工确认（run_inference.py 原有行为）
    confirm_large_delta: bool = True

    # 推理时的末端工作空间 Z 下限（mm），左右臂可分别放宽。仅影响本推理脚本的
    # check_safety，不改动采集/其他脚本。默认 42 与 run_inference.py 一致。
    left_z_min: float = 30.0
    right_z_min: float = 30.0

    # ---- VLA rollout 录制（见 docs/vla_rollout数据采集.md）----
    # 开启后按操作员命令分段录制：r=复位并开始, s=成功结束, f=失败结束, q=退出。
    record: bool = False
    save_data_path: str = str(Path(__file__).parent.parent.parent) + "/datasets/"
    project_name: str = "vla_rollout"
    # 队列容量按实测定：单张 jpg 约 2.1ms，单 writer 线程即可支撑 ~50 帧/s > 30Hz。
    # 32 帧 ≈ 88MB 图像积压；不要设大，深队列只会把故障掩盖成 RSS 膨胀。
    record_queue_size: int = 32
    writer_threads: int = 2
    # 首帧关节增量阈值（rad）。录制模式下超过即判失败并停机，见下方 execute 逻辑。
    large_delta_rad: float = 0.5


# 维度/索引常量（14 维双臂）
STATE_DIM = 14
LEFT_GRIPPER_IDX = 6
RIGHT_GRIPPER_IDX = 13


def to_ws(host: str) -> str:
    """把 http(s):// 地址改写成 ws(s):// 供 WebsocketClientPolicy 使用。

    WebsocketClientPolicy 只识别以 "ws" 开头的 host，否则会在前面补 "ws://"，
    导致 https 地址被拼成畸形的 "ws://https://..."。这里先做协议改写规避。
    """
    if host.startswith("https://"):
        return "wss://" + host[len("https://"):]
    if host.startswith("http://"):
        return "ws://" + host[len("http://"):]
    return host


# =========================
# 2. 相机层（沿用 run_inference.py 的三路后台线程）
# =========================
image_left, image_right, image_top, thread_run = None, None, None, None


def run_thread_cam(rs_cam, which_cam):
    """三路相机后台取流。

    存入全局的是**连续数组**（np.ascontiguousarray），不是 `[:, :, ::-1]` 的 view。
    两个原因（见 docs/vla_rollout数据采集.md §3.4）：
    1. `np.asanyarray(color_frame.get_data())` 可能直接包住 librealsense 的帧缓冲，
       切片只产生 view。左相机 flip=False 时没有 cv2.rotate 的隐式拷贝，
       retained view 会别名一块被驱动回收复用的内存。
    2. 录制时主循环要按帧快照，拷非连续 view 三路要 2.3ms；先转连续后只需 0.07ms。
    注意：图像视野保持原样（不裁剪），已核实与当前训练数据一致。
    """
    global image_left, image_right, image_top, thread_run
    if which_cam == 1:
        while thread_run:
            img, _ = rs_cam.read()
            image_left = np.ascontiguousarray(img[:, :, ::-1])
    elif which_cam == 2:
        while thread_run:
            img, _ = rs_cam.read()
            image_right = np.ascontiguousarray(img[:, :, ::-1])
    elif which_cam == 0:
        while thread_run:
            img_src, _ = rs_cam.read()
            image_top = np.ascontiguousarray(img_src[:, :, ::-1])  # top 相机
    else:
        print("Camera index error!")


def start_cameras():
    """启动三路 RealSense 后台线程，返回相机对象列表。"""
    global thread_run
    thread_run = True
    camera_dict = load_ini_data_camera()
    rs_top = RealSenseCamera(flip=True, device_id=camera_dict["top"])
    rs_left = RealSenseCamera(flip=False, device_id=camera_dict["left"])
    rs_right = RealSenseCamera(flip=True, device_id=camera_dict["right"])
    threading.Thread(target=run_thread_cam, args=(rs_top, 0), daemon=True).start()
    threading.Thread(target=run_thread_cam, args=(rs_left, 1), daemon=True).start()
    threading.Thread(target=run_thread_cam, args=(rs_right, 2), daemon=True).start()
    time.sleep(2)
    print("camera thread init success...")


def preprocess_image(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """openpi 推荐预处理：resize_with_pad + convert_to_uint8。"""
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, out_h, out_w))


# =========================
# 3. 观测构造
# =========================
def get_state(env: RobotEnv, args: Args, last_action: np.ndarray) -> np.ndarray:
    """按 state_mode 取模型输入 state，统一返回 14 维 float32。

    joint 模式：不重新读机械臂，整个 qpos 直接用上一步下发的 action 拼（开环本体感知）。
                正常 ServoJ 跟随下与真实关节差异极小，省去每周期一次 get_obs RPC。
                首帧的 last_action 由复位后的目标位姿给定（见 main）。
    eef   模式：末端位姿无法从 last_action 反推，仍读真实 get_XYZrxryrz_state (12维)，
                两臂夹爪用上一次 action 补齐为 14 维。
    注意：无论哪种模式，check_safety 仍读真实末端位姿做工作空间越界保护，安全为闭环。
    """
    if args.state_mode == "joint":
        state = np.asarray(last_action, dtype=np.float32).copy()
    elif args.state_mode == "eef":
        pose = np.asarray(env.get_XYZrxryrz_state(), dtype=np.float32)  # 12 维: 左6 + 右6
        if pose.shape != (12,):
            raise ValueError(f"eef pose expected shape (12,), got {pose.shape}")
        # 夹爪不在 eef 位姿里，用上一次 action 的夹爪值补齐 -> 14 维
        left_pose, right_pose = pose[:6], pose[6:]
        state = np.concatenate([
            left_pose,
            [last_action[LEFT_GRIPPER_IDX]],
            right_pose,
            [last_action[RIGHT_GRIPPER_IDX]],
        ]).astype(np.float32)
    else:
        raise ValueError(f"Unknown state_mode: {args.state_mode}")

    if state.shape != (STATE_DIM,):
        raise ValueError(f"state expected shape ({STATE_DIM},), got {state.shape}")
    return state


def build_observation(env: RobotEnv, args: Args, last_action: np.ndarray) -> Dict[str, Any]:
    """构造发给 openpi 策略服务端的 observation。"""
    if image_top is None or image_left is None or image_right is None:
        raise RuntimeError("Camera frames not ready yet")

    obs: Dict[str, Any] = {
        "observation/image": preprocess_image(image_top, args.image_height, args.image_width),
        "observation/left_wrist_image": preprocess_image(image_left, args.image_height, args.image_width),
        "observation/right_wrist_image": preprocess_image(image_right, args.image_height, args.image_width),
        "observation/state": get_state(env, args, last_action),
        "prompt": args.prompt,
    }
    return obs


# =========================
# 4. 安全保护（抽自 run_inference.py）
# =========================
def clip_gripper(action: np.ndarray) -> np.ndarray:
    """夹爪值限幅到 [0, 1]。"""
    action = action.copy()
    for idx in (LEFT_GRIPPER_IDX, RIGHT_GRIPPER_IDX):
        action[idx] = float(np.clip(action[idx], 0.0, 1.0))
    return action


# 关节软限位表：(action 索引, 名称, 下限 rad, 上限 rad)，None 表示该侧不限。
# 与 run_inference.py:178-179 等价：左臂 -150<J3<0 且 J4>-35°；右臂 150>J3>0 且 J4<35°。
# 注意 J1/J2/J5/J6 无软限位，只受本体控制器硬限位保护。
JOINT_LIMITS = (
    (2,  "L_J3", -2.6, 0.0),
    (3,  "L_J4", -0.6, None),
    (9,  "R_J3", 0.0,  2.6),
    (10, "R_J4", None, 0.6),
)

# 末端(夹爪尖)工作空间限位：(pos 索引, 名称, 下限 mm, 上限 mm)。z 下限在 check_safety 内按参数填。
WORKSPACE_LIMITS = (
    (0, "L_x", -410.0, 300.0),
    (1, "L_y", -700.0, -210.0),
    (2, "L_z", None, None),   # 下限 = args.left_z_min
    (6, "R_x", -250.0, 410.0),
    (7, "R_y", -700.0, -210.0),
    (8, "R_z", None, None),   # 下限 = args.right_z_min
)


def check_safety(env: RobotEnv, action: np.ndarray, args: Args) -> bool:
    """关节限位 + XYZ 工作空间限位检查。返回 True 表示触发保护（应停机）。

    仅在关节空间下发时有意义（限位阈值基于 Nova 关节/工作空间标定）。
    Z 下限从 args.left_z_min / args.right_z_min 读取，可在推理时单独放宽。

    越界时逐项打印是哪个关节/哪个轴、当前值、限位区间和超出量，便于事后定位；
    只打印越界项，不再把整个 14 维 action 糊在一行里。
    """
    violations = []

    for idx, name, lo, hi in JOINT_LIMITS:
        val = float(action[idx])
        if lo is not None and val <= lo:
            violations.append(f"{name}(action[{idx}])={val:+.4f} rad "
                              f"({np.rad2deg(val):+.2f} deg) < 下限 {lo:+.4f} rad "
                              f"({np.rad2deg(lo):+.2f} deg)，超出 {lo - val:.4f} rad")
        if hi is not None and val >= hi:
            violations.append(f"{name}(action[{idx}])={val:+.4f} rad "
                              f"({np.rad2deg(val):+.2f} deg) > 上限 {hi:+.4f} rad "
                              f"({np.rad2deg(hi):+.2f} deg)，超出 {val - hi:.4f} rad")

    pos = np.asarray(env.get_XYZrxryrz_state(), dtype=float)
    z_min = {2: args.left_z_min, 8: args.right_z_min}
    for idx, name, lo, hi in WORKSPACE_LIMITS:
        lo = z_min.get(idx, lo)
        val = float(pos[idx])
        if lo is not None and val <= lo:
            violations.append(f"{name}(pos[{idx}])={val:+.1f} mm < 下限 {lo:+.1f} mm，"
                              f"超出 {lo - val:.1f} mm")
        if hi is not None and val >= hi:
            violations.append(f"{name}(pos[{idx}])={val:+.1f} mm > 上限 {hi:+.1f} mm，"
                              f"超出 {val - hi:.1f} mm")

    if violations:
        print("[Safety] 限位触发，越界项：")
        for v in violations:
            print("  - " + v)
        with np.printoptions(precision=4, suppress=True):
            print(f"  action 关节(deg) L={np.rad2deg(action[0:6])} R={np.rad2deg(action[7:13])}")
            print(f"  action 夹爪      L={action[LEFT_GRIPPER_IDX]:.3f} R={action[RIGHT_GRIPPER_IDX]:.3f}")
            print(f"  末端位姿(mm/deg) L={pos[0:6]} R={pos[6:12]}")

    return bool(violations)


def trigger_protection_stop(env: RobotEnv):
    """亮红灯并停机。"""
    env.set_do_status([3, 0])  # 黄灯灭
    env.set_do_status([2, 0])  # 绿灯灭
    env.set_do_status([1, 1])  # 红灯亮
    time.sleep(1)


def move_slowly(env: RobotEnv, start: np.ndarray, goal: np.ndarray, step_rad: float = 0.001, max_steps: int = 150):
    """从 start 到 goal 插值慢速下发，避免大跳变。"""
    max_delta = float(np.abs(goal - start).max())
    steps = min(int(max_delta / step_rad), max_steps)
    steps = max(steps, 1)
    for jnt in np.linspace(start, goal, steps):
        env.step(jnt, np.array([1, 1]))


# =========================
# 5. 动作块执行
# =========================
def execute_action_chunk(env: RobotEnv, args: Args, action_chunk: np.ndarray,
                         last_action: np.ndarray, obs: Dict[str, Any],
                         recorder: Optional[RolloutRecorder] = None,
                         listener: Optional[CommandListener] = None,
                         ) -> Tuple[np.ndarray, Dict[str, Any], Optional[str]]:
    """逐帧执行动作块。

    action_chunk: shape=(action_horizon, 14)。只执行前 exe_chunk 帧。
    本版本仅支持关节空间 action；eef action 下发未实现。

    obs 是「施加本帧 action 之前」的机械臂观测，跨帧、跨 chunk 传递。
    返回 (last_action, obs, stop_cmd)：stop_cmd 非 None 表示需要在 chunk 中途终止
    （操作员按了 s/f/q，或 writer 线程故障）。

    录制的时序必须是「先存后 step」：存 (obs_t, action_t) 再下发 action_t，
    这样 control[t] ≈ joint_positions[t+1]，与采集侧 run_control.py:458-462 一致。
    """
    if args.state_mode == "eef":
        # TODO: 若模型 action 输出为末端位姿(eef)，需要以下二选一：
        #   (a) 在 robot_node.py 增加 command_eef_state 路由到底层 ServoP + 夹爪；
        #   (b) 客户端对 eef action 做逆解(IK)转关节角后走现有 ServoJ。
        # 在此之前，eef action 无法安全下发。
        raise NotImplementedError(
            "eef action 下发尚未实现。当前仅支持关节空间 action 下发（走 ServoJ）。"
            "请见 execute_action_chunk 中的 TODO。"
        )

    dt = 1.0 / args.control_hz
    for i, action in enumerate(action_chunk):
        if args.exe_chunk != 0 and i >= args.exe_chunk:
            break

        # 逐帧轮询：否则操作员按键后还会跑完剩余 chunk（50 帧 @30Hz ≈ 1.67s 多余运动）
        if listener is not None:
            cmd = listener.peek()
            if cmd in (rollout_control.CMD_SUCCESS, rollout_control.CMD_FAIL,
                       rollout_control.CMD_QUIT):
                return last_action, obs, cmd
        if recorder is not None and recorder.writer_failed:
            return last_action, obs, "writer_failed"

        step_t0 = time.perf_counter()

        action = clip_gripper(np.asarray(action, dtype=np.float32).reshape(-1))
        if action.shape != (STATE_DIM,):
            raise ValueError(f"action expected shape ({STATE_DIM},), got {action.shape}")

        if check_safety(env, action, args):
            trigger_protection_stop(env)
            # 先收尾 episode 再抛：否则 finally 里只能写成 aborted，
            # 事后无法从 meta.json / episode_success.csv 区分限位与 Ctrl-C
            if recorder is not None and recorder.recording:
                recorder.end_episode(success=False, reason="safety_limit")
            raise RuntimeError(f"Safety protection triggered at chunk frame {i}, stopping.")

        # 先存：obs 此刻仍是施加 action 之前的状态
        if recorder is not None and recorder.recording:
            if image_top is None or image_left is None or image_right is None:
                raise RuntimeError("Camera frames not ready yet")
            recorder.add_frame(obs, action, (image_top, image_left, image_right))

        # 后 step：env.step 内部已含 get_obs，返回值直接白拿，不额外增加 RPC
        obs = env.step(action, np.array([1, 1]))
        # 读回的夹爪恒为 1.0，用下发值覆写（与 run_control.py:461-462 一致）
        apply_gripper_from_action(obs, action)
        last_action = action

        elapsed = time.perf_counter() - step_t0
        sleep_time = dt - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    return last_action, obs, None


# =========================
# 6. 复位流程（抽自 run_inference.py）
# =========================
def reset_to_start(env: RobotEnv):
    """先到安全位，再到拍照初始位。"""
    # 安全位
    reset_left = np.deg2rad([-90, 30, -110, 20, 90, 90, 0])
    reset_right = np.deg2rad([90, -30, 110, -20, -90, -90, 0])
    reset_joints = np.concatenate([reset_left, reset_right])
    curr = env.get_obs()["joint_positions"]
    move_slowly(env, curr, reset_joints)
    time.sleep(1)

    # 拍照初始位：前 6 关节从 ini 的 start_joints 读取，夹爪张开
    _, hands_dict = load_ini_data_hands()
    gripper_open = np.deg2rad(57)
    photo_left = np.concatenate([hands_dict["HAND_LEFT"].start_joints, [gripper_open]])
    photo_right = np.concatenate([hands_dict["HAND_RIGHT"].start_joints, [gripper_open]])
    photo_joints = np.concatenate([photo_left, photo_right])
    curr = env.get_obs()["joint_positions"]
    move_slowly(env, curr, photo_joints)


# =========================
# 7. 主循环
# =========================
def fresh_obs(env: RobotEnv, last_action: np.ndarray) -> Dict[str, Any]:
    """读一次真实观测，并把最后下发的夹爪值写进 6/13 位。

    机器人读回的夹爪恒为 1.0，而复位后实际下发的是 deg2rad(57)≈0.9948，
    直接用原始 obs 会让 episode 第 0 帧的夹爪维与 control 不一致。
    """
    obs = env.get_obs()
    apply_gripper_from_action(obs, last_action)
    return obs


def main(args: Args):
    global thread_run

    start_cameras()

    # 机械臂初始化
    robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = RobotEnv(robot_client)
    env.set_do_status([1, 0])
    env.set_do_status([2, 0])
    env.set_do_status([3, 0])
    print("robot init success...")

    # 录制相关初始化（不开录时全部为 None，行为与改造前一致）
    recorder: Optional[RolloutRecorder] = None
    listener: Optional[CommandListener] = None
    if args.record:
        save_dir = os.path.join(args.save_data_path, args.project_name, "collect_data")
        recorder = RolloutRecorder(save_dir, queue_size=args.record_queue_size,
                                   writer_threads=args.writer_threads)
        listener = CommandListener()
        listener.start()
        if args.confirm_large_delta:
            # 阻塞式 input() 会和监听线程抢同一个 stdin
            print("[rollout] 录制模式：已自动关闭 confirm_large_delta（避免与命令监听抢 stdin）。"
                  f"首帧关节增量 > {args.large_delta_rad} rad 将判为失败并停机。")
            args.confirm_large_delta = False
        print(f"[rollout] 数据将写入 {save_dir}")
        print(rollout_control.HELP_TEXT)

    reset_to_start(env)
    print("reset to start pose done.")

    # 连接策略服务端（host 自动改写为 ws/wss）
    uri = to_ws(args.host)
    print(f"Connecting to policy server {uri}"
          + (f":{args.port}" if args.port is not None else "") + " ...")
    client = websocket_client_policy.WebsocketClientPolicy(
        host=uri, port=args.port, api_key=args.api_key,
    )
    print("policy server connected.")

    # 初始 last_action：拍照位关节 + 夹爪张开(1.0)
    obs0 = env.get_obs()
    last_action = np.asarray(obs0["joint_positions"], dtype=np.float32)
    last_action[LEFT_GRIPPER_IDX] = 1.0
    last_action[RIGHT_GRIPPER_IDX] = 1.0
    obs = fresh_obs(env, last_action)

    t = 0
    quit_requested = False
    if args.record:
        print("[rollout] 等待命令：按 r + 回车 开始第一条 episode。")
    else:
        print("The robot begins to perform tasks autonomously...")
    try:
        while t < args.num_steps and not quit_requested:
            # ---- 录制模式：处理操作员命令，未开录时空转等待 ----
            if recorder is not None:
                cmd = listener.take()
                if cmd == rollout_control.CMD_START:
                    if recorder.recording:
                        print("[rollout] 已在录制中，忽略 r（请先 s/f 结束当前 episode）")
                    else:
                        # 复位期间不录：move_slowly 的插值帧不属于策略轨迹，
                        # 且操作员此时正在摆放工件
                        print("[rollout] 复位到初始位姿...")
                        reset_to_start(env)
                        last_action = np.asarray(env.get_obs()["joint_positions"],
                                                 dtype=np.float32)
                        last_action[LEFT_GRIPPER_IDX] = 1.0
                        last_action[RIGHT_GRIPPER_IDX] = 1.0
                        obs = fresh_obs(env, last_action)
                        recorder.start_episode()
                elif cmd in (rollout_control.CMD_SUCCESS, rollout_control.CMD_FAIL):
                    if recorder.recording:
                        recorder.end_episode(success=(cmd == rollout_control.CMD_SUCCESS),
                                             reason="operator")
                        print("[rollout] 按 r 开始下一条，或 q 退出。")
                    else:
                        print("[rollout] 当前没有进行中的 episode，忽略")
                    continue
                elif cmd == rollout_control.CMD_QUIT:
                    if recorder.recording:
                        recorder.end_episode(success=False, reason="operator_quit")
                    quit_requested = True
                    continue

                if not recorder.recording:
                    # 未开录：不推理不下发，避免在操作员摆放工件时机械臂乱动
                    if listener.eof:
                        raise RuntimeError(
                            "录制模式需要交互式 stdin，但 stdin 已关闭。"
                            "请在终端前台运行，或不加 --record。")
                    time.sleep(0.05)
                    continue

            loop_t0 = time.perf_counter()

            # 1) 构造观测
            observation = build_observation(env, args, last_action)

            # 2) 调用策略服务端
            result = client.infer(observation)
            if "actions" not in result:
                raise KeyError(f"Server response missing 'actions': {result.keys()}")
            action_chunk = np.asarray(result["actions"])
            print(f"Step {t} | action_chunk shape: {action_chunk.shape}")

            # 3) 首帧大增量保护
            if args.state_mode == "joint":
                first = clip_gripper(action_chunk[0].astype(np.float32))
                delta = first - last_action
                too_big = (max(abs(delta[0:6])) > args.large_delta_rad
                           or max(abs(delta[7:13])) > args.large_delta_rad)
                if too_big and args.confirm_large_delta:
                    ans = input("Note! Joint increment > 10deg. "
                                "Type 'y' + Enter to slow-move & continue, else stop: ")
                    if ans.strip().lower() == 'y':
                        move_slowly(env, last_action, first, max_steps=100)
                        last_action = first
                        obs = fresh_obs(env, last_action)
                    else:
                        trigger_protection_stop(env)
                        break
                elif too_big:
                    # 录制模式下 confirm_large_delta 已关闭。关掉的只是弹窗，
                    # 而 check_safety 查不到步进增量，直接执行会让这一跳在单帧内完成。
                    print(f"[rollout][WARN] 首帧关节增量 > {args.large_delta_rad} rad，"
                          "判为失败并停机")
                    trigger_protection_stop(env)
                    if recorder is not None and recorder.recording:
                        recorder.end_episode(success=False, reason="large_delta")
                    break

            # 4) 执行动作块
            last_action, obs, stop_cmd = execute_action_chunk(
                env, args, action_chunk, last_action, obs, recorder, listener)

            if stop_cmd is not None and recorder is not None:
                if stop_cmd == "writer_failed":
                    trigger_protection_stop(env)
                    if recorder.recording:
                        recorder.end_episode(success=False, reason="writer_failed")
                    raise RuntimeError(
                        f"录制写盘故障，已停机: {recorder.writer_error!r}")
                # s/f/q 在 chunk 中途生效，交回循环顶部统一处理
                continue

            loop_ms = (time.perf_counter() - loop_t0) * 1000.0
            print(f"Step {t} finished, loop time: {loop_ms:.1f} ms")
            t += 1

    finally:
        # 顺序要紧：先收尾 episode（内部排空队列 → 截断残帧 → 原子写 meta.json），
        # 再停 writer 线程，最后才关相机与 ZMQ。否则队列里的帧会随进程退出而丢失，
        # 留下 obs 与图像数量不等的残帧 episode。
        if recorder is not None:
            try:
                if recorder.recording:
                    print("[rollout] 异常/中断退出，当前 episode 标记为 aborted(失败)")
                    recorder.end_episode(success=False, reason="aborted")
            finally:
                recorder.close()
        thread_run = False
        robot_client.close()
        print("Task finished / interfaces closed.")


if __name__ == "__main__":
    main(tyro.cli(Args))
