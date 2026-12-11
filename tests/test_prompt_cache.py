"""Saved prompt caches, one per large prompt prefix (runner/prompt_cache.py)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from spark.runner import prompt_cache as pc
from spark.runner.prompt_cache import PromptCacheStore, fingerprint, shared

SYSTEM = "You are Penny. " + "Rules and tool guidance. " * 900  # ~22K chars, like Hermes
TOOLS = [
    {"type": "function", "function": {"name": f"tool_{i}", "parameters": {}}} for i in range(5)
]


def _doc(system=SYSTEM, tools=TOOLS, user="hi"):
    return {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "tools": tools,
    }


class FakeSlot:
    """llama.cpp's /slots save/restore, writing real files into the cache dir."""

    def __init__(self, directory):
        self.dir = directory
        self.tokens = 0  # what the slot holds right now
        self.calls: list[tuple[str, str]] = []
        self.restore_status = 200

    def __call__(self, action, name):
        self.calls.append((action, name))
        if action == "save":
            (self.dir / name).write_bytes(b"slot")
            return 200, {"n_saved": self.tokens, "n_written": 4}
        if not (self.dir / name).is_file() or self.restore_status != 200:
            return self.restore_status if self.restore_status != 200 else 400, {}
        return 200, {"n_restored": 5000, "timings": {"restore_ms": 1}}


@pytest.fixture
def env(tmp_path):
    slot = FakeSlot(tmp_path)
    log = SimpleNamespace(lines=[])
    log.info = lambda c, e, **kw: log.lines.append(e)
    log.warn = log.info
    state = {"inflight": 0}

    def store():
        return PromptCacheStore(tmp_path, "qwen4", slot, log, lambda: state["inflight"])

    return SimpleNamespace(dir=tmp_path, slot=slot, log=log, state=state, store=store)


def _serve(store, env, doc, tokens=5000):
    """One request through the relay hooks: begin, slot fills, end."""
    env.state["inflight"] = 1
    fp = store.on_request(doc)
    env.slot.tokens = tokens
    env.state["inflight"] = 0
    store.on_complete(fp, True)
    return fp


def _bins(env):
    return sorted(p.name for p in env.dir.glob("*.bin"))


def test_fingerprint_measures_shared_prefix_without_text():
    assert fingerprint(_doc(system="short")) is None  # title generation etc.
    a = fingerprint(_doc())
    tomorrow = fingerprint(_doc(system=SYSTEM[:-300] + "Conversation started: Saturday"))
    assert shared(a, a) == len(a)
    assert len(a) - 2 <= shared(a, tomorrow) < len(a)  # same up to the date line
    assert shared(a, fingerprint(_doc(system="X" + SYSTEM))) == 0
    index_text = json.dumps(a)
    assert "Penny" not in index_text and len(a[0]) == 16


def test_new_prefix_saved_once(env):
    s = env.store()
    _serve(s, env, _doc())
    _serve(s, env, _doc(user="another conversation"))
    assert [c for c in env.slot.calls if c[0] == "save"] == [("save", "qwen4.saving.bin")]
    assert len(_bins(env)) == 1 and (env.dir / "qwen4.index.json").is_file()


def test_next_session_restores_best_match_once(env):
    _serve(env.store(), env, _doc())
    env.slot.calls.clear()
    s = env.store()  # a restart
    env.state["inflight"] = 1
    s.on_request(_doc(system=SYSTEM[:-300] + "tomorrow's date line"))
    assert [a for a, _ in env.slot.calls] == ["restore"]
    s.on_request(_doc(user="second chat"))  # this session already has it
    assert [a for a, _ in env.slot.calls] == ["restore"]


def test_no_restore_while_another_request_runs(env):
    _serve(env.store(), env, _doc())
    env.slot.calls.clear()
    s = env.store()
    env.state["inflight"] = 2
    s.on_request(_doc())
    assert env.slot.calls == []


def test_chat_and_cron_keep_separate_files_with_lru_cap(env, monkeypatch):
    monkeypatch.setattr(pc, "MAX_FILES", 2)
    s = env.store()
    _serve(s, env, _doc())  # chat
    _serve(s, env, _doc(system="Cron job. " + SYSTEM))  # cron: differs from char 0
    assert len(_bins(env)) == 2
    _serve(s, env, _doc(system="Third agent. " + SYSTEM))
    assert len(_bins(env)) == 2  # least recently used evicted
    files = {e["file"] for e in json.loads((env.dir / "qwen4.index.json").read_text())}
    assert files == set(_bins(env))


def test_stop_after_small_prompt_keeps_the_large_prefix(env):
    s = env.store()
    _serve(s, env, _doc())
    before = _bins(env)
    _serve(s, env, _doc(system="Generate a title."), tokens=272)  # ignored: small
    s.on_stop()  # the slot holds the 272-token title prompt now
    assert _bins(env) == before
    assert [a for a, _ in env.slot.calls] == ["save"]  # only the first prefix


def test_small_prompt_evicts_prefix_so_next_chat_restores(env):
    # Hermes: first turn (20K) -> title generation (265) -> new chat (20K).
    s = env.store()
    _serve(s, env, _doc())
    _serve(s, env, _doc(system="Generate a title."), tokens=272)
    env.slot.calls.clear()
    _serve(s, env, _doc(user="new chat"))
    assert [a for a, _ in env.slot.calls] == ["restore"]
    env.slot.calls.clear()
    _serve(s, env, _doc(user="next turn"))  # slot still holds it: no restore
    assert env.slot.calls == []


def test_start_restores_most_recent_and_bad_file_is_discarded(env):
    s = env.store()
    _serve(s, env, _doc())
    env.slot.calls.clear()
    env.store().on_start()
    assert [a for a, _ in env.slot.calls] == ["restore"]
    env.slot.restore_status = 500  # built for other flags
    env.store().on_start()
    assert _bins(env) == [] and "prompt_cache_discarded" in env.log.lines


def test_index_cannot_point_outside_the_dir(env):
    (env.dir / "qwen4.index.json").write_text(json.dumps([{"file": "../evil.bin", "chunks": []}]))
    env.store().on_start()
    assert env.slot.calls == []


def test_llama_backend_primitives(tmp_path):
    from spark.config.schema import ModelEntry
    from spark.runner.ports import free_loopback_port
    from spark.runtimes.llama_cpp import LlamaCppBackend

    b = LlamaCppBackend(SimpleNamespace(), SimpleNamespace())
    on = ModelEntry(
        id="q", backend="llama_cpp", launch_overrides={"--slot-save-path": str(tmp_path)}
    )
    assert b.prompt_cache_dir(on) == tmp_path
    assert b.prompt_cache_dir(ModelEntry(id="q", backend="llama_cpp")) is None
    status, _ = b.slot_io("127.0.0.1", free_loopback_port(), "save", "x.bin")
    assert status == 0  # unreachable: reported, never raised
