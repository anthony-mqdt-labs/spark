"""`spark stop [LABEL]`: SIGTERM the supervisor(s) behind live instance manifests."""

from __future__ import annotations

import subprocess
import sys

import pytest
from click.testing import CliRunner

from spark.cli import stop as stop_mod
from spark.cli.stop import match_instances, stop_command
from spark.errors import SparkError


def _rec(alias: str, port: int, pid: int, proc=None) -> dict:
    return {"model_alias": alias, "port": port, "pid": pid, "proc": proc}


def test_match_by_alias_any_case_or_port():
    running = [_rec("qwen4", 8096, 11), _rec("openai", 8102, 12)]
    assert match_instances(running, None) == running
    assert match_instances(running, "QWEN4") == [running[0]]
    assert match_instances(running, "8102") == [running[1]]
    assert match_instances(running, "qwen") == []  # no prefix guessing for a kill


@pytest.fixture
def sleepers():
    procs = [
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) for _ in range(2)
    ]
    yield procs
    for p in procs:
        p.kill()
        p.wait()


def _invoke(monkeypatch, running, args):
    # Like the real manifests: a record is live while its process runs. A
    # record without a Popen behind it stays live.
    def live(paths):
        return [r for r in running if r.get("proc") is None or r["proc"].poll() is None]

    monkeypatch.setattr(stop_mod, "read_instances", live)
    return CliRunner().invoke(stop_command, args, standalone_mode=False)


def test_stop_one_by_label_leaves_the_rest(monkeypatch, sleepers):
    a, b = sleepers
    running = [_rec("qwen4", 8096, a.pid, a), _rec("openai", 8102, b.pid, b)]
    result = _invoke(monkeypatch, running, ["qwen4"])
    assert result.exception is None, result.output
    assert "stopped qwen4 (:8096)" in result.output
    assert a.wait(timeout=5) is not None and b.poll() is None


def test_stop_all(monkeypatch, sleepers):
    a, b = sleepers
    result = _invoke(
        monkeypatch, [_rec("qwen4", 8096, a.pid, a), _rec("openai", 8102, b.pid, b)], []
    )
    assert result.exception is None, result.output
    assert result.output.count("stopped") == 2
    assert a.wait(timeout=5) is not None and b.wait(timeout=5) is not None


def test_unknown_label_names_what_is_running(monkeypatch):
    result = _invoke(monkeypatch, [_rec("qwen4", 8096, 999_999)], ["nope"])
    assert isinstance(result.exception, SparkError)
    assert result.exception.code == "STOP_NOT_FOUND"
    assert "qwen4 (:8096)" in result.exception.remediation[0]


def test_nothing_running(monkeypatch):
    result = _invoke(monkeypatch, [], [])
    assert result.exception is None and "no spark servers running" in result.output


def test_never_signals_itself_or_init(monkeypatch):
    import os

    result = _invoke(monkeypatch, [_rec("x", 1, 1), _rec("y", 2, os.getpid())], [])
    assert result.exception is None and "no spark servers running" in result.output
