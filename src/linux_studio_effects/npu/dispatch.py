"""Shared AMD NPU dispatch lock and render-priority scheduling helpers."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Iterator

# Global re-entrant lock serializing NPU load/dispatch across threads.
NPU_DISPATCH_LOCK = threading.RLock()

_WORKER_LOCAL = threading.local()
_RENDER_COND = threading.Condition()
_RENDER_WAITERS = 0


def set_npu_worker_thread(is_worker: bool = True) -> None:
    """Mark/unmark the calling thread as a low-priority background NPU worker."""
    _WORKER_LOCAL.is_worker = bool(is_worker)


@contextmanager
def render_priority() -> Iterator[None]:
    """Signal background NPU workers to yield NPU access during a live render burst."""
    global _RENDER_WAITERS
    with _RENDER_COND:
        _RENDER_WAITERS += 1
    try:
        yield
    finally:
        with _RENDER_COND:
            _RENDER_WAITERS = max(0, _RENDER_WAITERS - 1)
            if _RENDER_WAITERS == 0:
                _RENDER_COND.notify_all()


def wait_for_npu_render_priority() -> None:
    """Called by background NPU workers before locking so live 30 FPS rendering never stalls."""
    if not getattr(_WORKER_LOCAL, "is_worker", False):
        return
    if _RENDER_WAITERS <= 0:
        return
    with _RENDER_COND:
        while _RENDER_WAITERS > 0:
            _RENDER_COND.wait(timeout=0.02)
