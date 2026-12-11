"""Token/cache/context accounting: shims/usage.py, the supervisor's usage tap,
and the `spark run` lines that render it."""

from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from spark.runner.ports import free_loopback_port
from spark.shims import usage

# --- extract / Scanner ---------------------------------------------------------------


def test_extract_reads_every_usage_dialect():
    openai = {
        "usage": {
            "prompt_tokens": 42,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 38},
        }
    }
    assert usage.extract(openai) == {"input": 42, "output": 3, "cached": 38}
    responses = {
        "type": "response.completed",
        "response": {"usage": {"input_tokens": 9, "output_tokens": 2}},
    }
    assert usage.extract(responses) == {"input": 9, "output": 2, "cached": None}
    # llama.cpp streams carry timings (not usage) unless include_usage is set.
    assert usage.extract({"timings": {"cache_n": 38, "prompt_n": 4, "predicted_n": 3}}) == {
        "input": 42,
        "output": 3,
        "cached": 38,
    }
    assert usage.extract({"prompt_eval_count": 7, "eval_count": 5}) == {
        "input": 7,
        "output": 5,
        "cached": None,
    }
    for junk in (
        None,
        [],
        {"usage": "x"},
        {"usage": {"prompt_tokens": -1}},
        {"usage": {"prompt_tokens": True}},
    ):
        assert usage.extract(junk) is None


def _sse(*objs) -> bytes:
    return b"".join(f"data: {json.dumps(o)}\n\n".encode() for o in objs) + b"data: [DONE]\n\n"


def test_scanner_finds_final_chunk_across_split_reads():
    body = _sse(
        {"choices": [{"delta": {"content": "hi"}}]},
        {"choices": [], "timings": {"cache_n": 10, "prompt_n": 5, "predicted_n": 2}},
    )
    s = usage.Scanner("text/event-stream")
    for i in range(0, len(body), 7):  # chunk boundaries land mid-line
        s.feed(body[i : i + 7])
    assert s.finish() == {"input": 15, "output": 2, "cached": 10}


def test_scanner_body_mode_caps_and_unknown_types():
    s = usage.Scanner("application/json; charset=utf-8")
    s.feed(json.dumps({"usage": {"prompt_tokens": 4, "completion_tokens": 1}}).encode())
    assert s.finish() == {"input": 4, "output": 1, "cached": None}

    big = usage.Scanner("application/json")
    big.feed(b"x" * (usage.MAX_JSON_BYTES + 1))
    assert big.finish() is None and not big._buf  # dropped, not held

    long_line = usage.Scanner("text/event-stream")
    long_line.feed(b'data: {"usage": ' + b" " * usage.MAX_LINE_BYTES)
    long_line.feed(
        b'{"prompt_tokens": 1}}\n' + _sse({"usage": {"prompt_tokens": 2, "completion_tokens": 1}})
    )
    assert long_line.finish() == {
        "input": 2,
        "output": 1,
        "cached": None,
    }  # the oversized line is skipped

    assert usage.Scanner("text/html").finish() is None


# --- Book ----------------------------------------------------------------------------


def test_book_totals_rows_and_cache_basis():
    seen = []
    b = usage.Book("local")
    b.listener = lambda *a: seen.append(a)
    b.record("hermes", "/v1/chat/completions", 200, {"input": 100, "output": 10, "cached": 80})
    b.record("hermes", "/v1/chat/completions", 200, {"input": 50, "output": 5, "cached": None})
    b.record("pi", "/v1/completions", 200, None)
    b.record("pi", "/v1/completions", 500, None)
    snap = b.snapshot()
    assert (snap["requests"], snap["errors"], snap["uncounted"]) == (4, 1, 1)
    assert (snap["input_tokens"], snap["output_tokens"]) == (150, 15)
    # Only replies that reported a cache figure count toward the reuse ratio.
    assert (snap["cached_tokens"], snap["cache_basis_tokens"]) == (80, 100)
    assert snap["last"]["input"] == 50
    rows = {(r["client"], r["path"]): r for r in snap["by"]}
    assert rows[("hermes", "/v1/chat/completions")]["requests"] == 2
    assert rows[("pi", "/v1/completions")]["errors"] == 1
    assert len(seen) == 4


def test_book_row_cap_and_labels():
    b = usage.Book()
    for i in range(usage.MAX_ROWS + 5):
        b.record(f"c{i}", "/v1/x", 200, None)
    snap = b.snapshot()
    assert len(snap["by"]) == usage.MAX_ROWS + 1  # the overflow folds into one row
    assert snap["requests"] == usage.MAX_ROWS + 5
    assert usage.client_label("OpenAI/Python 1.40.0") == "openai"
    assert usage.client_label("  \x00evil") == "unknown"
    assert usage.client_label(None) == "unknown"
    assert usage.path_label("/v1/chat/completions?x=1") == "/v1/chat/completions"
    assert usage.path_label("/v1/<script>") == "other"


# --- the tap, end to end ---------------------------------------------------------------


class _FakeLlama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "qwen4"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    efforts: list = []

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req.get("prefill_s"):  # silent "prompt processing", like llama.cpp
            import select

            t0 = time.monotonic()
            while time.monotonic() - t0 < req["prefill_s"]:
                readable, _, _ = select.select([self.connection], [], [], 0.05)
                if readable and self.connection.recv(1, socket.MSG_PEEK) == b"":
                    _FakeLlama.cancelled_after = time.monotonic() - t0  # llama: "cancel task"
                    return
            _FakeLlama.cancelled_after = None
        if "reasoning_effort" in req:
            _FakeLlama.efforts.append(req["reasoning_effort"])
            if req["reasoning_effort"] not in ("low", "high", "xhigh"):
                body = json.dumps(
                    {"error": {"code": 400, "message": REFUSAL, "type": "invalid_request_error"}}
                ).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        self.send_response(200)
        if req.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                _sse(
                    {"choices": [{"delta": {"content": "hi"}}]},
                    {"choices": [], "timings": {"cache_n": 30, "prompt_n": 12, "predicted_n": 4}},
                )
            )
        else:
            body = json.dumps(
                {
                    "usage": {
                        "prompt_tokens": 42,
                        "completion_tokens": 3,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    }
                }
            ).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


#: llama.cpp's refusal, verbatim from the qwen4 server log (2026-12-11).
REFUSAL = 'reasoning_effort "medium" is not supported by the chat template, supported levels: low, high, xhigh'


@pytest.fixture
def tap(monkeypatch):
    from spark.runner.usage_tap import UsageTap
    from spark.shims import openai_filter_proxy as fp

    monkeypatch.setattr(usage, "BOOK", usage.Book())
    monkeypatch.setattr(fp, "_STATE", {})
    monkeypatch.setattr(_FakeLlama, "efforts", [])
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlama)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    log = SimpleNamespace(lines=[])
    log.info = lambda component, event, **kw: log.lines.append((event, kw))
    port = free_loopback_port()
    t = UsageTap("127.0.0.1", port, upstream.server_port, context_tokens=131072, log=log)
    t.ready()
    yield port, log, t
    t.stop()
    upstream.shutdown()
    upstream.server_close()


def _call(port, method, path, body=None, ua="Hermes/0.4"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if body is not None else None
    c.request(
        method, path, body=data, headers={"Content-Type": "application/json", "User-Agent": ua}
    )
    r = c.getresponse()
    out = r.read()
    c.close()
    return r.status, out


def _snap(port, want_requests):
    for _ in range(50):  # a reply is booked just after its last byte goes out
        snap = json.loads(_call(port, "GET", "/spark/usage")[1])
        if snap["requests"] >= want_requests:
            return snap
        time.sleep(0.02)
    return snap


def test_tap_relays_and_counts_cache_and_context(tap):
    port, log, _ = tap
    status, out = _call(port, "GET", "/v1/models")
    assert status == 200 and json.loads(out)["data"][0]["id"] == "qwen4"  # the runtime's own list
    assert _call(port, "POST", "/v1/chat/completions", {"messages": []})[0] == 200
    status, out = _call(port, "POST", "/v1/chat/completions", {"messages": [], "stream": True})
    assert status == 200 and out.endswith(b"data: [DONE]\n\n")  # relayed byte for byte
    snap = _snap(port, 2)
    assert (snap["kind"], snap["requests"], snap["uncounted"]) == (
        "local",
        2,
        0,
    )  # GETs not counted
    assert (snap["input_tokens"], snap["output_tokens"]) == (84, 7)
    assert (snap["cached_tokens"], snap["cache_basis_tokens"]) == (30, 84)
    assert snap["context_tokens"] == 131072 and snap["last"]["input"] == 42
    assert snap["by"][0]["client"] == "hermes"
    assert [e for e, _ in log.lines] == ["request_completed"] * 2
    assert log.lines[-1][1]["cached_tokens"] == 30


def test_usage_lines_local_show_cache_and_context():
    from spark.cli.run import UsageTicker, usage_lines

    snap = {
        "kind": "local",
        "started": 1,
        "requests": 3,
        "errors": 0,
        "uncounted": 1,
        "input_tokens": 1000,
        "output_tokens": 50,
        "cached_tokens": 900,
        "cache_basis_tokens": 1000,
        "context_tokens": 131072,
        "last": {"input": 120000, "output": 500},
    }
    text = usage_lines(UsageTicker().fold(snap), snap, time.time())
    assert "90%[/bold] of prompt tokens reused" in text
    assert "[red]120,500 / 131,072 (92%)[/red]" in text  # near the window: red
    assert "1 without usage" in text and "Limit" not in text
    hosted = usage_lines(
        UsageTicker().fold({**snap, "kind": "provider"}), {"kind": "provider"}, time.time()
    )
    assert "Limit" in hosted and "Cache" not in hosted


# --- which runtimes get a tap -----------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, True),
        ({"usage_tap": False}, False),
        ({"openai_compatible": False}, False),
        ({"attach_if_running": True}, False),
        ({"accepts_reserved_fd": True}, False),
        ({"provider_base_url": "https://api.example"}, False),
        ({"relay_base_url": "http://127.0.0.1:9"}, False),
    ],
)
def test_wants_tap(overrides, expected):
    from spark.runner.supervisor import Supervisor

    server = SimpleNamespace(
        provider_base_url=overrides.get("provider_base_url", ""),
        relay_base_url=overrides.get("relay_base_url", ""),
    )
    fake = SimpleNamespace(
        config=SimpleNamespace(
            supervisor=SimpleNamespace(usage_tap=overrides.get("usage_tap", True))
        ),
        backend=SimpleNamespace(
            rt=SimpleNamespace(server=server),
            openai_compatible=overrides.get("openai_compatible", True),
            attach_if_running=overrides.get("attach_if_running", False),
            accepts_reserved_fd=overrides.get("accepts_reserved_fd", False),
        ),
    )
    assert Supervisor._wants_tap(fake) is expected


# --- reasoning_effort step-down -------------------------------------------------------


def test_step_down_picks_next_level_beneath():
    from spark.shims.effort import from_refusal, step_down

    assert step_down("medium", ["low", "high", "xhigh"]) == "low"
    assert step_down("max", ["low", "high"]) == "high"
    assert step_down("minimal", ["low", "high"]) == "low"  # nothing beneath: lowest supported
    assert step_down("bogus", ["low"]) is None
    body = json.dumps({"error": {"message": REFUSAL}}).encode()  # quotes arrive JSON-escaped
    assert from_refusal(body) == ("medium", "low")
    assert from_refusal(b'{"error":{"message":"context length exceeded"}}') is None


def test_tap_retries_refused_effort_once_then_rewrites_up_front(tap):
    port, log, _ = tap
    req = {"model": "qwen4", "reasoning_effort": "medium", "messages": []}
    assert _call(port, "POST", "/v1/chat/completions", req)[0] == 200
    assert _FakeLlama.efforts == ["medium", "low"]  # refused, then stepped down
    assert _call(port, "POST", "/v1/chat/completions", req)[0] == 200
    assert _FakeLlama.efforts == ["medium", "low", "low"]  # learned: no second refusal
    assert ("reasoning_effort_stepped_down", {"requested": "medium", "sent": "low"}) in log.lines
    snap = _snap(port, 2)
    assert (snap["requests"], snap["errors"]) == (2, 0)


def test_tap_passes_unrelated_400_through_unchanged(tap, monkeypatch):
    port, _, _ = tap
    monkeypatch.setattr(sys.modules[__name__], "REFUSAL", "something else went wrong")
    status, out = _call(port, "POST", "/v1/chat/completions", {"reasoning_effort": "medium"})
    assert status == 400 and b"something else went wrong" in out
    assert _FakeLlama.efforts == ["medium"]  # no retry
    assert _snap(port, 1)["errors"] == 1


# --- requests during load wait for the runtime -------------------------------------------


def test_tap_holds_requests_until_ready_then_forwards(tap):
    port, _, t = tap
    t.loading()  # as during a (re)spawn
    out = {}
    th = threading.Thread(
        target=lambda: out.update(r=_call(port, "POST", "/v1/chat/completions", {"messages": []}))
    )
    th.start()
    time.sleep(0.3)
    assert th.is_alive()  # held, not failed
    t.ready()
    th.join(timeout=5)
    assert out["r"][0] == 200
    assert _snap(port, 1)["errors"] == 0


def test_tap_gives_up_after_ready_wait(tap):
    from spark.shims import openai_filter_proxy as fp

    port, _, t = tap
    t.loading()
    fp._STATE["ready_wait_s"] = 0.2
    status, out = _call(port, "POST", "/v1/chat/completions", {"messages": []})
    assert status == 503 and b"still loading" in out


def test_non_v1_probes_are_not_counted(tap):
    port, _, _ = tap
    _call(port, "POST", "/api/show", {"name": "qwen4"})  # Hermes probing for ollama
    assert _call(port, "POST", "/v1/chat/completions", {"messages": []})[0] == 200
    snap = _snap(port, 1)
    assert (snap["requests"], snap["errors"]) == (1, 0)


def test_client_hang_up_cancels_upstream_during_prefill(tap):
    port, _, _ = tap
    _FakeLlama.cancelled_after = "unset"
    c = socket.create_connection(("127.0.0.1", port))
    body = json.dumps({"messages": [], "prefill_s": 10}).encode()
    c.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode()
        + body
    )
    time.sleep(0.3)
    c.close()  # Hermes's "explicit stop"
    for _ in range(100):
        if _FakeLlama.cancelled_after != "unset":
            break
        time.sleep(0.05)
    assert isinstance(_FakeLlama.cancelled_after, float) and _FakeLlama.cancelled_after < 2
    snap = _snap(port, 1)
    assert (snap["cancelled"], snap["errors"], snap["uncounted"]) == (1, 0, 0)


# --- in-flight line ------------------------------------------------------------------------


def test_llama_progress_line_parses_done_total_rate():
    from spark.runtimes.base import Backend
    from spark.runtimes.llama_cpp import LlamaCppBackend

    b = LlamaCppBackend(SimpleNamespace(), SimpleNamespace())
    line = (
        "1.10.783.404 I slot print_timing: id  0 | task 1 | prompt processing, n_tokens =   8192, "
        "progress = 0.41, t = 215.78 s / 37.96 tokens per second"
    )
    assert b.parse_progress(line) == (8192, 19980, 37.96)
    assert b.parse_progress("slot release: id 0 | task 1 | stop processing") is None
    assert Backend.parse_progress(b, line) is None  # other runtimes report nothing


def test_book_inflight_and_progress_lifecycle():
    b = usage.Book()
    b.set_progress(10, 100, 5.0)
    assert b.snapshot()["progress"] is None  # nothing in flight: ignored
    rid = b.begin("hermes", "/v1/chat/completions")
    b.set_progress(2048, 20480, 40.0)
    snap = b.snapshot()
    assert [r["client"] for r in snap["inflight"]] == ["hermes"]
    assert snap["progress"]["done"] == 2048
    b.end(rid)
    snap = b.snapshot()
    assert snap["inflight"] == [] and snap["progress"] is None


def test_tap_reports_request_in_flight(tap):
    port, _, _ = tap
    th = threading.Thread(
        target=_call,
        args=(port, "POST", "/v1/chat/completions", {"messages": [], "prefill_s": 1.0}),
    )
    th.start()
    time.sleep(0.4)
    live = json.loads(_call(port, "GET", "/spark/usage")[1])["inflight"]
    assert len(live) == 1 and live[0]["client"] == "hermes"
    th.join(timeout=5)
    for _ in range(50):
        if not json.loads(_call(port, "GET", "/spark/usage")[1])["inflight"]:
            break
        time.sleep(0.02)
    assert json.loads(_call(port, "GET", "/spark/usage")[1])["inflight"] == []


def test_now_text_states():
    from spark.cli.run import now_text

    assert "idle" in now_text({"inflight": []})
    live = {"inflight": [{"age_s": 75}]}
    assert now_text(live).endswith("working")
    reading = {**live, "progress": {"done": 8192, "total": 20480, "rate": 40.0}}
    assert "1 in flight[/bold] · 1m15s" in now_text(reading)
    assert "reading prompt 8,192 / 20,480 (40%) · ~5m07s left" in now_text(reading)
    assert now_text({**live, "progress": {"done": 20480, "total": 20480, "rate": 40}}).endswith(
        "generating"
    )
