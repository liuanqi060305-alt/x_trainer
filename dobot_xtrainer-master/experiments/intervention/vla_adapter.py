"""VLA 适配器：封装 openpi websocket 策略客户端 + 本地动作队列。

不改模型、不改推理逻辑，只把「连接 / 推理 / 动作队列 / 历史重置」收拢成一个
清晰接口，供状态机主循环调用：

    predict(obs)             —— 调 client.infer，返回 action_chunk (horizon,14)
    fill_queue(chunk, n)     —— 把 chunk 前 n 帧入本地队列（n=0 表示整块）
    pop_action()             —— 取队首一帧；空队列返回 None
    has_actions()            —— 队列是否还有帧
    clear_action_queue()     —— 清空本地队列（接管开始 / 交还时调）
    reset_history_if_supported() —— 本项目 VLA 无状态，no-op（见下）
    invalidate_pending()     —— 本项目推理同步阻塞、接管期暂停推理，无飞行中旧结果，no-op

关于 reset_history / invalidate_pending 为何是 no-op（探查结论，写进代码以免误解）：
    openpi 每次 infer() 只吃当前 observation，不保存历史图像/机器人状态/RNN/
    Transformer KV cache（见 rlt_policy.select_action 单帧输入）。因此文档要求的
    "reset VLA time history" 在本项目没有对应状态可清；只需清本地 action 队列。
    推理是同步阻塞调用且接管期间不推理，故也不存在后台返回的过期 chunk 需要靠
    generation_id 丢弃。保留这两个方法名是为对齐文档 §6/§10 的接口语义，便于
    日后模型换成有状态版本时在此实现，而非现在虚构 API。
"""
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _BASE_DIR not in sys.path:
    sys.path.append(_BASE_DIR)
sys.path.append(os.path.join(_BASE_DIR, "third_party"))

from openpi_client import websocket_client_policy

STATE_DIM = 14


class VLAAdapter:
    """openpi 策略客户端 + 本地动作队列封装。构造时连接策略服务端。"""

    def __init__(self, uri: str, port: Optional[int] = None, api_key: Optional[str] = None):
        self._client = websocket_client_policy.WebsocketClientPolicy(
            host=uri, port=port, api_key=api_key,
        )
        self._queue: List[np.ndarray] = []

    # ---------- 推理 ----------
    def predict(self, obs: Dict[str, Any]) -> np.ndarray:
        """调用策略服务端推理，返回 action_chunk，shape=(horizon, 14)。"""
        result = self._client.infer(obs)
        if "actions" not in result:
            raise KeyError(f"策略服务端返回缺少 'actions': {list(result.keys())}")
        chunk = np.asarray(result["actions"], dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[1] != STATE_DIM:
            raise ValueError(f"action_chunk 期望 (horizon,{STATE_DIM})，得到 {chunk.shape}")
        return chunk

    # ---------- 本地动作队列 ----------
    def fill_queue(self, chunk: np.ndarray, exe_chunk: int = 0) -> None:
        """把 chunk 前 exe_chunk 帧入队；exe_chunk=0 表示整块入队。"""
        n = len(chunk) if exe_chunk == 0 else min(exe_chunk, len(chunk))
        self._queue = [np.asarray(chunk[i], dtype=np.float32) for i in range(n)]

    def pop_action(self) -> Optional[np.ndarray]:
        """取队首一帧；空队列返回 None。"""
        if not self._queue:
            return None
        return self._queue.pop(0)

    def has_actions(self) -> bool:
        return len(self._queue) > 0

    def queue_len(self) -> int:
        return len(self._queue)

    def clear_action_queue(self) -> int:
        """清空本地动作队列，返回被丢弃的帧数。接管开始 / 交还时调用。"""
        n = len(self._queue)
        self._queue = []
        return n

    # ---------- 历史 / 过期结果（本项目均为 no-op，理由见模块 docstring）----------
    def reset_history_if_supported(self) -> bool:
        """本项目 VLA 无状态，无历史可重置。返回 False 表示未做任何重置。"""
        return False

    def invalidate_pending(self) -> None:
        """本项目推理同步阻塞、接管期暂停推理，无飞行中旧结果需丢弃。no-op。"""
        return None
