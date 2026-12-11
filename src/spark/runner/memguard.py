"""Memory guard: SIGKILL a child before macOS runs out of memory it can page.

Why this exists: GPU (Metal) buffers are *wired* — the kernel cannot page them
out. On a 16 GB unified-memory Mac a model that wires ~10 GiB, plus everything
else running, starves the system until ``watchdogd`` stops checking in and the
kernel panics (2026-12-11, Qwen4-35B-A3B in llama.cpp). That is a whole-machine
reboot, not a crashed server, so the launch-time memory gate is not enough: the
footprint has to be watched while it grows, including during model load.

The guard is a daemon thread polling two kernel counters through
``sysctlbyname`` (no fork per sample): wired bytes and the free percentage
that ``memory_pressure`` prints. Crossing either threshold kills the child
immediately; the supervisor treats that as terminal (no restart into the
same wall).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass

GIB = 1024**3

_libc = None


def _sysctl_int(name: str) -> int | None:
    """Read an integer sysctl; None when unavailable (non-Darwin, unknown name)."""
    global _libc
    if sys.platform != "darwin":
        return None
    if _libc is None:
        _libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    buf = ctypes.c_uint64(0)  # widest int sysctl; kernel writes size bytes (LE)
    size = ctypes.c_size_t(ctypes.sizeof(buf))
    rc = _libc.sysctlbyname(name.encode(), ctypes.byref(buf), ctypes.byref(size), None, 0)
    if rc != 0 or size.value not in (4, 8):
        return None
    return buf.value & (0xFFFFFFFF if size.value == 4 else 0xFFFFFFFFFFFFFFFF)


@dataclass(frozen=True)
class MemorySample:
    wired_bytes: int
    free_pct: int


def read_memory() -> MemorySample | None:
    pages = _sysctl_int("vm.page_wired_count")
    page_size = _sysctl_int("vm.pagesize")
    free_pct = _sysctl_int("kern.memorystatus_level")
    if pages is None or page_size is None or free_pct is None:
        return None
    return MemorySample(pages * page_size, free_pct)


@dataclass(frozen=True)
class GuardTrip:
    wired_bytes: int
    free_pct: int
    reason: str  # "wired" | "free"


class MemoryGuard:
    """Watch one child; kill it on a breach. ``tripped`` holds the breach, if any."""

    def __init__(
        self,
        proc: subprocess.Popen,
        *,
        max_wired_bytes: int,
        min_free_pct: int,
        poll_s: float,
        log,
        reader: Callable[[], MemorySample | None] = read_memory,
    ) -> None:
        self._proc = proc
        self._max_wired = max_wired_bytes
        self._min_free = min_free_pct
        self._poll_s = poll_s
        self._log = log
        self._read = reader
        self._stop = threading.Event()
        self.tripped: GuardTrip | None = None
        self.peak_wired_bytes = 0
        self._thread = threading.Thread(target=self._loop, name="spark-memguard", daemon=True)

    def start(self) -> MemoryGuard:
        if self._read() is None:
            self._log.warn("memguard", "memory_guard_unavailable", reason="no sysctl counters")
            return self
        self._log.info(
            "memguard",
            "memory_guard_started",
            child_pid=self._proc.pid,
            max_wired_gib=round(self._max_wired / GIB, 2),
            min_free_pct=self._min_free,
            poll_s=self._poll_s,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        while not self._stop.is_set() and self._proc.poll() is None:
            s = self._read()
            if s is not None:
                self.peak_wired_bytes = max(self.peak_wired_bytes, s.wired_bytes)
                reason = (
                    "wired"
                    if s.wired_bytes > self._max_wired
                    else "free"
                    if s.free_pct < self._min_free
                    else ""
                )
                if reason:
                    self._trip(GuardTrip(s.wired_bytes, s.free_pct, reason))
                    return
            self._stop.wait(self._poll_s)

    def _trip(self, trip: GuardTrip) -> None:
        self.tripped = trip  # set before the kill: the supervisor sees the exit next
        try:
            self._proc.kill()
        except OSError:
            pass
        self._log.critical(
            "memguard",
            "memory_guard_kill",
            child_pid=self._proc.pid,
            reason=trip.reason,
            wired_gib=round(trip.wired_bytes / GIB, 2),
            free_pct=trip.free_pct,
            max_wired_gib=round(self._max_wired / GIB, 2),
            min_free_pct=self._min_free,
        )
