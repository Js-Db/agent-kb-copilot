"""会话记忆：进程内滑动窗口。

为什么先不做 Redis：应届项目要控制复杂度。但接口设计成可替换的（get/append/clear），
面试时能顺势讲"多实例部署时换成 Redis + session_id 做 key"。
"""

from __future__ import annotations

import threading


class SessionMemory:
    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max(1, max_turns)
        self._data: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    def history(self, session_id: str) -> list[dict]:
        with self._lock:
            return list(self._data.get(session_id, []))

    def append(self, session_id: str, role: str, content: str) -> None:
        if not content:
            return
        with self._lock:
            msgs = self._data.setdefault(session_id, [])
            msgs.append({"role": role, "content": content})
            # 只保留最近 max_turns 轮（一问一答算一轮）
            limit = self.max_turns * 2
            if len(msgs) > limit:
                del msgs[: len(msgs) - limit]

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._data.pop(session_id, None)

    def sessions(self) -> int:
        with self._lock:
            return len(self._data)
