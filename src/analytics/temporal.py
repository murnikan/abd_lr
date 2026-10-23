from __future__ import annotations

from collections import deque


class TemporalConfirm:
    """Подтверждение N из M (п. 12.3): условие должно выполняться
    минимум в N из последних M кадров."""

    def __init__(self, n: int = 3, m: int = 5):
        if not 1 <= n <= m:
            raise ValueError("Должно быть 1 <= N <= M")
        self.n = n
        self.window: deque[bool] = deque(maxlen=m)

    def update(self, detected: bool) -> bool:
        self.window.append(bool(detected))
        return len(self.window) == self.window.maxlen and sum(self.window) >= self.n
