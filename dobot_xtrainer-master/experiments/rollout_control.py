"""录制期间的操作员命令监听（stdin 后台线程）。

推理是自主循环，没有主手按键（run_control.py 的 ButtonB 机制在推理链路不存在），
也没有天然的 episode 终点，所以由操作员在终端下命令划定 episode 边界并打成功标签。

命令（行缓冲，输入字母后回车）：
    r  复位到初始位姿，然后开始录制新 episode
    s  结束当前 episode，标 success=True
    f  结束当前 episode，标 success=False
    q  结束当前 episode 并退出主循环

刻意不用 termios cbreak 做「单键免回车」：那必须在 finally 里恢复终端状态，
否则异常退出会把操作员的 shell 留在 echo off。行缓冲多一次回车，换掉一整类风险。
"""
import sys
import threading
from typing import Optional

# 命令语义
CMD_START = "r"
CMD_SUCCESS = "s"
CMD_FAIL = "f"
CMD_QUIT = "q"
_VALID = (CMD_START, CMD_SUCCESS, CMD_FAIL, CMD_QUIT)

HELP_TEXT = (
    "\n[rollout] 操作命令（输入字母后回车）：\n"
    "    r  = 复位并开始录制新 episode\n"
    "    s  = 结束 episode 并标记成功\n"
    "    f  = 结束 episode 并标记失败\n"
    "    q  = 结束 episode 并退出\n"
)


class CommandListener:
    """后台读 stdin，把最近一条命令暂存给主循环取用。

    主循环用 take() 取命令（取走即清空），所以不会重复触发同一条命令。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._pending: Optional[str] = None
        self._eof = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="rollout-stdin", daemon=True)

    def start(self) -> None:
        self._thread.start()

    @property
    def eof(self) -> bool:
        """stdin 已结束（无 TTY 或被重定向到 /dev/null）。"""
        return self._eof.is_set()

    def take(self) -> Optional[str]:
        """取走待处理命令；无命令时返回 None。"""
        with self._lock:
            cmd, self._pending = self._pending, None
            return cmd

    def peek(self) -> Optional[str]:
        with self._lock:
            return self._pending

    def _loop(self) -> None:
        while True:
            line = sys.stdin.readline()
            if line == "":
                # EOF：无 TTY 环境下 readline 会立刻返回空串，必须退出，
                # 否则这里变成 100% CPU 忙转，和控制环抢 GIL。
                self._eof.set()
                print("[rollout] stdin 已关闭，命令监听退出（可用 Ctrl+C 停止）")
                return
            cmd = line.strip().lower()
            if not cmd:
                continue
            if cmd not in _VALID:
                print(f"[rollout] 未知命令 {cmd!r}；有效命令: {' '.join(_VALID)}")
                continue
            with self._lock:
                if self._pending is not None:
                    print(f"[rollout] 覆盖未处理的命令 {self._pending!r} -> {cmd!r}")
                self._pending = cmd
