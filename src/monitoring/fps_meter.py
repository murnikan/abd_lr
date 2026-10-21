from __future__ import annotations

import time
from collections import deque


class FPSMeter:
    """Считает FPS по скользящему окну из последних N кадров."""

    def __init__(self, window: int = 30):
        self.times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        """Вызывается один раз на кадр, возвращает текущий FPS."""
        now = time.perf_counter()
        self.times.append(now)
        if len(self.times) < 2:
            return 0.0
        dt = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / dt if dt > 0 else 0.0
