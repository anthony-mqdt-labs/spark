"""Memory guard: kill on wired/free breach, terminal in the supervisor, and the
measured-footprint override on the launch gate."""

from __future__ import annotations

import functools
import shutil
import subprocess
import sys
import time

import pytest

from spark.budget import GIB, check_memory
from spark.config.loader import load_config
from spark.config.schema import DetectSpec, MemoryPolicy, ModelEntry, RuntimeDef, ServerSpec
from spark.errors import MemoryGuardError
from spark.probe.host import HostProfile
from spark.runner import Supervisor, memguard
from spark.runner.memguard import MemoryGuard, MemorySample
from spark.runtimes.base import Backend
from spark.telemetry import get_telemetry
from helpers import FakeStore

pytestmark = pytest.mark.real_memory_guard


def _profile():
    return HostProfile(
        os="Darwin",
        arch="arm64",
        chip="Apple M2",
        total_memory_bytes=16 * GIB,
        cpu_count=8,
        probed_at=0.0,
    )


def _sleeper():
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])


def _guard(proc, sample, **kw):
    return MemoryGuard(
        proc,
        max_wired_bytes=10 * GIB,
        min_free_pct=15,
        poll_s=0.01,
        log=get_telemetry(),
        reader=lambda: sample,
        **kw,
    )


def _wait_dead(proc, timeout=5.0):
    t0 = time.monotonic()
    while proc.poll() is None and time.monotonic() - t0 < timeout:
        time.sleep(0.02)
    return proc.poll() is not None


@pytest.mark.parametrize(
    "sample, reason",
    [(MemorySample(11 * GIB, 50), "wired"), (MemorySample(2 * GIB, 10), "free")],
)
def test_guard_kills_child_on_breach(sample, reason):
    proc = _sleeper()
    try:
        g = _guard(proc, sample).start()
        assert _wait_dead(proc)
        g.stop()
        assert g.tripped is not None and g.tripped.reason == reason
    finally:
        proc.kill()
        proc.wait()


def test_guard_leaves_healthy_child_alone_and_tracks_peak():
    proc = _sleeper()
    try:
        g = _guard(proc, MemorySample(6 * GIB, 60)).start()
        time.sleep(0.2)
        g.stop()
        assert proc.poll() is None
        assert g.tripped is None
        assert g.peak_wired_bytes == 6 * GIB
    finally:
        proc.kill()
        proc.wait()


def test_guard_without_counters_does_not_start():
    proc = _sleeper()
    try:
        g = _guard(proc, None).start()
        assert not g._thread.is_alive()  # noqa: SLF001
        g.stop()
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.skipif(sys.platform != "darwin", reason="sysctl counters are Darwin-only")
def test_read_memory_reports_plausible_values():
    s = memguard.read_memory()
    assert s is not None
    assert 0 < s.wired_bytes < 64 * GIB
    assert 0 <= s.free_pct <= 100


def test_supervisor_guard_kill_is_terminal_not_restarted(paths, monkeypatch):
    """A guard kill during load must raise MemoryGuardError after ONE spawn."""
    sleep_bin = shutil.which("sleep") or "/bin/sleep"
    cfg = load_config()
    cfg.runtimes["hog"] = RuntimeDef(
        name="hog",
        detect=DetectSpec(binary=sleep_bin),
        server=ServerSpec(
            binary=sleep_bin,
            args_template=["30"],
            health_path="/nope",
            default_port=8138,
            ready_timeout_s=10.0,
        ),
    )
    cfg.supervisor.max_restarts = 3
    cfg.supervisor.backoff_base_s = 0.01
    cfg.supervisor.memory_guard_poll_s = 0.01
    spawns = []
    breach = functools.partial(MemoryGuard, reader=lambda: MemorySample(12 * GIB, 40))

    def counting_guard(proc, **kw):
        spawns.append(proc.pid)
        return breach(proc, **kw)

    monkeypatch.setattr("spark.runner.supervisor.MemoryGuard", counting_guard)
    sup = Supervisor(
        Backend(cfg.runtimes["hog"], cfg),
        ModelEntry(id="hog-model"),
        cfg,
        _profile(),
        paths,
        FakeStore(),
    )
    with pytest.raises(MemoryGuardError) as exc:
        sup.run()
    assert len(spawns) == 1
    assert exc.value.context["reason"] == "wired"


def test_resident_bytes_overrides_weights_estimate():
    pol = MemoryPolicy()
    # 35B at q2 estimates 12.6 GB > 10.4 GiB budget...
    big = ModelEntry(id="m", params_billions=35, quant="q2")
    assert not check_memory(big, _profile(), pol).ok
    # ...but a measured 8.7 GiB footprint fits.
    measured = big.model_copy(update={"resident_bytes": int(8.7 * GIB)})
    chk = check_memory(measured, _profile(), pol)
    assert chk.ok and chk.estimate_bytes == int(8.7 * GIB)
