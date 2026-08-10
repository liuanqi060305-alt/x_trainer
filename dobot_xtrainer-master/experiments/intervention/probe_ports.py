"""串口↔左右手映射探测：对每条 ACM 端口逐个 ping Dynamixel 舵机 ID，认出左右手。

背景：ACM 号由内核按枚举顺序分配，主手重插/重上电后 ttyACM0/ttyACM1 会互换，
而 dobot_settings.ini 把 port 写死成 ACM0/ACM1，就会连错手 → 报
"Failed to set torque mode for ID 1"。本脚本纯只读 ping，不设扭矩、不动关节，
用来确定每条端口上实际挂的舵机 ID，从而把 ini 的 port 改成正确（最好用 by-id 稳定路径）。

左手舵机 ID = 1,2,3,4,5,6,7；右手 = 11,12,13,14,15,16,17（见 dobot_settings.ini）。

用法（x_trainer 环境）：
    python -m experiments.intervention.probe_ports
"""
import glob
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "third_party"))

from third_party.DynamixelSDK.python.src.dynamixel_sdk.port_handler import PortHandler
from third_party.DynamixelSDK.python.src.dynamixel_sdk.packet_handler import PacketHandler
from third_party.DynamixelSDK.python.src.dynamixel_sdk.robotis_def import COMM_SUCCESS

BAUD = 2000000
PROTOCOL = 2.0
LEFT_IDS = [1, 2, 3, 4, 5, 6, 7]
RIGHT_IDS = [11, 12, 13, 14, 15, 16, 17]
SCAN_IDS = LEFT_IDS + RIGHT_IDS


def by_id_for(acm_path: str) -> str:
    """返回 acm_path 对应的 /dev/serial/by-id 稳定软链（找不到则回原路径）。"""
    for link in glob.glob("/dev/serial/by-id/*"):
        try:
            if os.path.realpath(link) == os.path.realpath(acm_path):
                return link
        except OSError:
            continue
    return acm_path


def probe(port: str):
    ph = PortHandler(port)
    pk = PacketHandler(PROTOCOL)
    if not ph.openPort():
        print(f"  [!] 打不开端口 {port}")
        return []
    if not ph.setBaudRate(BAUD):
        print(f"  [!] 设波特率失败 {port}")
        ph.closePort()
        return []
    found = []
    for dxl_id in SCAN_IDS:
        # ping：只读，不写扭矩/目标位置
        _, comm, err = pk.ping(ph, dxl_id)
        if comm == COMM_SUCCESS and err == 0:
            found.append(dxl_id)
    ph.closePort()
    return found


def main():
    ports = sorted(glob.glob("/dev/ttyACM*"))
    if not ports:
        print("没有找到 /dev/ttyACM* 设备，确认主手已上电、USB 已连接。")
        return
    print(f"探测端口: {ports}（只读 ping，不设扭矩、不动关节）\n")
    for port in ports:
        print(f"端口 {port}  (稳定路径 {by_id_for(port)})")
        ids = probe(port)
        if not ids:
            print("  应答舵机: 无（可能未上电 / 波特率不符 / 该口非主手）")
            hand = "未知"
        else:
            left_hit = [i for i in ids if i in LEFT_IDS]
            right_hit = [i for i in ids if i in RIGHT_IDS]
            if left_hit and not right_hit:
                hand = "LEFT（左手）"
            elif right_hit and not left_hit:
                hand = "RIGHT（右手）"
            else:
                hand = "混合/异常"
            print(f"  应答舵机 ID: {ids}")
        print(f"  => 判定: {hand}\n")

    print("请把上面每个端口的 by-id 稳定路径填进 dobot_settings.ini：")
    print("  [HAND_LEFT]  port = <左手端口的 by-id 路径>")
    print("  [HAND_RIGHT] port = <右手端口的 by-id 路径>")


if __name__ == "__main__":
    main()
