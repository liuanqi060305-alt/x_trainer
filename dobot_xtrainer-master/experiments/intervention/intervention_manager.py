"""接管命令管理：键盘命令监听 + 边沿检测/去抖 + intervention_id 分配。

触发方式为键盘按键（方案已确认）。沿用 rollout_control.CommandListener 的
行缓冲 stdin 后台线程思路（输入字母后回车），刻意不用 termios cbreak：
cbreak 必须在 finally 里恢复终端，异常退出会把操作员 shell 留在 echo off。

命令语义：
    i  request intervention  —— VLA_CONTROL 下请求接管，进入 HUMAN_ALIGN
    c  confirm align         —— HUMAN_ALIGN 下确认对齐达标，进入 HUMAN_CONTROL
    g  give back             —— HUMAN_CONTROL 下交还，进入 HANDOFF_BACK
    e  emergency stop        —— 任意态急停
    s  success               —— 标记任务成功结束
    q  quit                  —— 退出主循环

边沿/去抖：命令是离散事件（按一次触发一次），take() 取走即清空，天然只触发
一次，等价于 rising edge only。去抖用时间窗：window 内的重复同一命令被丢弃，
防止机械按键/误触在同一意图上连发。
"""
import sys
import threading
import time
from typing import Optional

# 命令常量
CMD_INTERVENE = "i"
CMD_CONFIRM_ALIGN = "c"
CMD_GIVE_BACK = "g"
CMD_EMERGENCY = "e"
CMD_SUCCESS = "s"
CMD_QUIT = "q"
_VALID = (CMD_INTERVENE, CMD_CONFIRM_ALIGN, CMD_GIVE_BACK,
          CMD_EMERGENCY, CMD_SUCCESS, CMD_QUIT)

HELP_TEXT = (
    "\n[intervention] 操作命令（输入字母后回车）：\n"
    "    i = 请求接管（VLA 控制中 -> 进入对齐）\n"
    "    c = 确认已对齐（对齐达标后 -> 进入人工控制）\n"
    "    g = 交还 VLA（人工控制中 -> 安全交还并重新推理）\n"
    "    e = 急停\n"
    "    s = 标记任务成功并结束\n"
    "    q = 退出\n"
)


class InterventionManager:
    """后台读 stdin，把最近一条有效命令暂存给主循环 take()。

    同时维护 intervention_id：每次 begin_intervention() 自增，用于日志把
    "接管前若干帧 / 接管全程 / 交还后若干帧" 归到同一次干预。
    """

    def __init__(self, debounce_ms: float = 50.0):
        self._lock = threading.Lock()
        self._pending: Optional[str] = None
        self._eof = threading.Event()
        self._debounce_s = debounce_ms / 1000.0
        self._last_cmd: Optional[str] = None
        self._last_cmd_t: float = 0.0

        # intervention_id：0 表示尚未发生过接管
        self._intervention_id = 0
        self._intervention_active = False

        self._thread = threading.Thread(
            target=self._loop, name="intervention-stdin", daemon=True)

    def start(self) -> None:
        self._thread.start()

    @property
    def eof(self) -> bool:
        """stdin 已结束（无 TTY 或被重定向）。"""
        return self._eof.is_set()

    # ---------- 命令取用 ----------

    def take(self) -> Optional[str]:
        """取走待处理命令；取走即清空，故同一命令只触发一次（rising edge）。"""
        with self._lock:
            cmd, self._pending = self._pending, None
            return cmd

    def peek(self) -> Optional[str]:
        with self._lock:
            return self._pending

    # ---------- intervention_id 生命周期 ----------

    @property
    def intervention_id(self) -> int:
        return self._intervention_id

    @property
    def intervention_active(self) -> bool:
        return self._intervention_active

    def begin_intervention(self) -> int:
        """一次新接管开始：自增 id 并置 active。返回新 id。"""
        self._intervention_id += 1
        self._intervention_active = True
        return self._intervention_id

    def end_intervention(self) -> None:
        """接管结束（交还完成）：清 active，但保留 id 供交还后若干帧继续标注。"""
        self._intervention_active = False

    # ---------- 内部 ----------

    def _accept(self, cmd: str) -> bool:
        """去抖：debounce 窗内的重复同一命令丢弃。急停(e)从不去抖。"""
        if cmd == CMD_EMERGENCY:
            return True
        now = time.time()
        if cmd == self._last_cmd and (now - self._last_cmd_t) < self._debounce_s:
            return False
        self._last_cmd = cmd
        self._last_cmd_t = now
        return True

    def _loop(self) -> None:
        while True:
            line = sys.stdin.readline()
            if line == "":
                # EOF：无 TTY 时 readline 立即返回空串，必须退出，否则 100% CPU 忙转
                self._eof.set()
                print("[intervention] stdin 已关闭，命令监听退出（可用 Ctrl+C 停止）")
                return
            cmd = line.strip().lower()
            if not cmd:
                continue
            if cmd not in _VALID:
                print(f"[intervention] 未知命令 {cmd!r}；有效: {' '.join(_VALID)}")
                continue
            if not self._accept(cmd):
                continue
            with self._lock:
                if self._pending is not None and self._pending != CMD_EMERGENCY:
                    # 急停不可被覆盖；其余覆盖旧的未处理命令
                    print(f"[intervention] 覆盖未处理命令 {self._pending!r} -> {cmd!r}")
                if self._pending != CMD_EMERGENCY:
                    self._pending = cmd
