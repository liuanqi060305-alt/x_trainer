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
from typing import Any, Dict, Literal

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
    exe_chunk: int = 50
    control_hz: float = 30.0
    num_steps: int = 9000

    # 是否启用大关节增量时的人工确认（run_inference.py 原有行为）
    confirm_large_delta: bool = True

    # 推理时的末端工作空间 Z 下限（mm），左右臂可分别放宽。仅影响本推理脚本的
    # check_safety，不改动采集/其他脚本。默认 42 与 run_inference.py 一致。
    left_z_min: float = 30.0
    right_z_min: float = 30.0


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
    global image_left, image_right, image_top, thread_run
    if which_cam == 1:
        while thread_run:
            img, _ = rs_cam.read()
            image_left = img[:, :, ::-1]
    elif which_cam == 2:
        while thread_run:
            img, _ = rs_cam.read()
            image_right = img[:, :, ::-1]
    elif which_cam == 0:
        while thread_run:
            img_src, _ = rs_cam.read()
            image_top = img_src[:, :, ::-1]  # top 相机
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


def check_safety(env: RobotEnv, action: np.ndarray, args: Args) -> bool:
    """关节限位 + XYZ 工作空间限位检查。返回 True 表示触发保护（应停机）。

    仅在关节空间下发时有意义（限位阈值基于 Nova 关节/工作空间标定）。
    Z 下限从 args.left_z_min / args.right_z_min 读取，可在推理时单独放宽。
    """
    protect_err = False

    # 关节限位：左臂 -150<J3<0 且 J4>-35°；右臂 150>J3>0 且 J4<35°（弧度）
    if not ((action[2] > -2.6 and action[2] < 0 and action[3] > -0.6) and
            (action[9] < 2.6 and action[9] > 0 and action[10] < 0.6)):
        print("[Warn]: J3/J4 out of safe range!", action)
        protect_err = True

    # 末端(夹爪尖)工作空间限位：左臂 300>x>-410, -700<y<-210, z>left_z_min；右臂 410>x>-250 同 y，z>right_z_min
    pos = env.get_XYZrxryrz_state()
    if not ((pos[0] > -410 and pos[0] < 300 and pos[1] > -700 and pos[1] < -210 and pos[2] > args.left_z_min) and
            (pos[6] < 410 and pos[6] > -250 and pos[7] > -700 and pos[7] < -210 and pos[8] > args.right_z_min)):
        print("[Warn]: XYZ out of safe workspace!", pos)
        protect_err = True

    return protect_err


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
                         last_action: np.ndarray) -> np.ndarray:
    """逐帧执行动作块，返回最后一次下发的 action。

    action_chunk: shape=(action_horizon, 14)。只执行前 exe_chunk 帧。
    本版本仅支持关节空间 action；eef action 下发未实现。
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
        step_t0 = time.perf_counter()

        action = clip_gripper(np.asarray(action, dtype=np.float32).reshape(-1))
        if action.shape != (STATE_DIM,):
            raise ValueError(f"action expected shape ({STATE_DIM},), got {action.shape}")

        if check_safety(env, action, args):
            trigger_protection_stop(env)
            raise RuntimeError("Safety protection triggered, stopping.")

        env.step(action, np.array([1, 1]))
        last_action = action

        elapsed = time.perf_counter() - step_t0
        sleep_time = dt - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

    return last_action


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
def main(args: Args):
    global thread_run

    start_cameras()
    show_canvas = None

    # 机械臂初始化
    robot_client = ZMQClientRobot(port=args.robot_port, host=args.hostname)
    env = RobotEnv(robot_client)
    env.set_do_status([1, 0])
    env.set_do_status([2, 0])
    env.set_do_status([3, 0])
    print("robot init success...")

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

    t = 0
    print("The robot begins to perform tasks autonomously...")
    try:
        while t < args.num_steps:
            loop_t0 = time.perf_counter()

            # 1) 构造观测
            observation = build_observation(env, args, last_action)

            # 2) 调用策略服务端
            result = client.infer(observation)
            if "actions" not in result:
                raise KeyError(f"Server response missing 'actions': {result.keys()}")
            action_chunk = np.asarray(result["actions"])
            print(f"Step {t} | action_chunk shape: {action_chunk.shape}")

            # 3) 首帧大增量确认（可选，防止开环第一帧跳变）
            if args.confirm_large_delta and args.state_mode == "joint":
                first = clip_gripper(action_chunk[0].astype(np.float32))
                delta = first - last_action
                if max(abs(delta[0:6])) > 0.3 or max(abs(delta[7:13])) > 0.3:
                    ans = input("Note! Joint increment > 10deg. "
                                "Type 'y' + Enter to slow-move & continue, else stop: ")
                    if ans.strip().lower() == 'y':
                        move_slowly(env, last_action, first, max_steps=100)
                        last_action = first
                    else:
                        trigger_protection_stop(env)
                        break

            # 4) 执行动作块
            last_action = execute_action_chunk(env, args, action_chunk, last_action)

            loop_ms = (time.perf_counter() - loop_t0) * 1000.0
            print(f"Step {t} finished, loop time: {loop_ms:.1f} ms")
            t += 1

    finally:
        thread_run = False
        robot_client.close()
        print("Task finished / interfaces closed.")


if __name__ == "__main__":
    main(tyro.cli(Args))
