"""Token accounting shared by every spark proxy, served at ``GET /spark/usage``.

A proxy feeds the response bytes it relays into a :class:`Scanner` and records
the result in the process-wide :data:`BOOK`. The scanner never delays or alters
what is relayed and keeps no message content: only the last usage-bearing object
it saw (OpenAI ``usage``, Responses ``usage``, llama.cpp ``timings``, ollama
``*_eval_count``). Totals are kept overall and per (client, path), where the
client is the first product token of the User-Agent: all callers are loopback,
so that header is the only signal for which app sent a request.

Stdlib only: imported by the shims, which run as separate scripts.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Callable

#: A non-streamed body larger than this is relayed but not parsed.
MAX_JSON_BYTES = 8 * 2**20
#: A stream line longer than this is dropped from parsing (never from the relay).
MAX_LINE_BYTES = 2**20
#: Distinct (client, path) rows kept; further keys fold into ("other", "other").
MAX_ROWS = 64

#: Status booked for a request whose client hung up before any usage arrived
#: (nginx's "client closed request").
CANCELLED = 499

COUNTERS = (
    "requests",  # POSTs relayed
    "errors",  # non-2xx replies
    "cancelled",  # the client hung up before the reply finished
    "uncounted",  # 2xx replies that reported no usage (e.g. a stream without include_usage)
    "input_tokens",
    "output_tokens",
    "cached_tokens",  # prompt tokens served from the runtime's prompt cache
    "cache_basis_tokens",  # input tokens of the replies that reported a cache figure
)

_USAGE_MARKERS = (b'"usage"', b'"timings"', b'"prompt_eval_count"')


def _n(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def extract(doc: object) -> dict | None:
    """``{"input", "output", "cached"}`` from one response object, else None.

    ``cached`` is None when the runtime does not report prompt-cache hits."""
    if not isinstance(doc, dict):
        return None
    u = doc.get("usage")
    if isinstance(u, dict):
        inp, out, det = (
            u.get("prompt_tokens"),
            u.get("completion_tokens"),
            u.get("prompt_tokens_details"),
        )
        if _n(inp) is None and _n(out) is None:  # Responses API names
            inp, out, det = (
                u.get("input_tokens"),
                u.get("output_tokens"),
                u.get("input_tokens_details"),
            )
        if _n(inp) is not None or _n(out) is not None:
            cached = _n(det.get("cached_tokens")) if isinstance(det, dict) else None
            return {"input": _n(inp) or 0, "output": _n(out) or 0, "cached": cached}
    t = doc.get("timings")  # llama.cpp: present on the last chunk even without include_usage
    if isinstance(t, dict) and _n(t.get("prompt_n")) is not None:
        cache = _n(t.get("cache_n")) or 0
        return {
            "input": t["prompt_n"] + cache,
            "output": _n(t.get("predicted_n")) or 0,
            "cached": cache,
        }
    if _n(doc.get("prompt_eval_count")) is not None:  # ollama native /api/*
        return {
            "input": doc["prompt_eval_count"],
            "output": _n(doc.get("eval_count")) or 0,
            "cached": None,
        }
    return extract(doc.get("response")) if isinstance(doc.get("response"), dict) else None


class Scanner:
    """Incremental usage reader over a relayed response body."""

    def __init__(self, content_type: str | None) -> None:
        ct = (content_type or "").lower()
        if "event-stream" in ct or "ndjson" in ct:
            self.mode: str | None = "lines"
        elif "json" in ct:
            self.mode = "body"
        else:
            self.mode = None
        self.usage: dict | None = None
        self._buf = bytearray()
        self._skip = False  # body over the cap, or a line over the cap until its newline

    def feed(self, chunk: bytes) -> None:
        if self.mode == "body":
            if not self._skip:
                self._buf += chunk
                if len(self._buf) > MAX_JSON_BYTES:
                    self._skip, self._buf = True, bytearray()
            return
        if self.mode != "lines":
            return
        self._buf += chunk
        *lines, rest = self._buf.split(b"\n")
        for ln in lines:
            if not self._skip:
                self._line(ln)
            self._skip = False
        self._buf = bytearray(rest)
        if len(self._buf) > MAX_LINE_BYTES:
            self._skip, self._buf = True, bytearray()

    def _line(self, ln: bytes) -> None:
        ln = ln.strip()
        if ln.startswith(b"data:"):
            ln = ln[5:].strip()
        if not ln.startswith(b"{") or not any(m in ln for m in _USAGE_MARKERS):
            return  # cheap reject: most chunks are token deltas
        try:
            found = extract(json.loads(ln))
        except ValueError:
            return
        if found:
            self.usage = found

    def finish(self) -> dict | None:
        if self._buf and not self._skip:
            if self.mode == "body":
                try:
                    self.usage = extract(json.loads(self._buf))
                except ValueError:
                    pass
            elif self.mode == "lines":
                self._line(bytes(self._buf))
        self._buf = bytearray()
        return self.usage


def client_label(user_agent: str | None) -> str:
    """``"OpenAI/Python 1.40"`` -> ``"openai"``; no usable product token -> ``"unknown"``."""
    m = re.match(r"\s*([A-Za-z][A-Za-z0-9._-]{0,31})", user_agent or "")
    return m.group(1).lower() if m else "unknown"


def path_label(path: str) -> str:
    path = path.split("?", 1)[0]
    return path[:64] if re.fullmatch(r"[A-Za-z0-9/._-]*", path) else "other"


class Book:
    """Running totals since this process started. Thread-safe."""

    def __init__(self, kind: str = "local") -> None:
        self.kind = kind  # "local" (cache + context line) or "provider" (limits line)
        self.context_tokens: int | None = None  # the server's context window, when known
        self.listener: Callable[[str, str, int, dict | None], None] | None = None
        self._lock = threading.Lock()
        self._started = time.time()
        self._total = dict.fromkeys(COUNTERS, 0)
        self._rows: dict[tuple[str, str], dict[str, int]] = {}
        self._last: dict | None = None
        self._inflight: dict[int, dict] = {}
        self._next_id = 0
        self._progress: dict | None = None

    def begin(self, client: str, path: str) -> int:
        """A request entered the relay; returns the id :meth:`end` takes."""
        with self._lock:
            self._next_id += 1
            self._inflight[self._next_id] = {"client": client, "path": path, "since": time.time()}
            return self._next_id

    def end(self, rid: int) -> None:
        with self._lock:
            self._inflight.pop(rid, None)
            if not self._inflight:
                self._progress = None  # belongs to the request that just left

    def set_progress(self, done: int, total: int, rate: float) -> None:
        """Prompt-processing progress the runtime reports (llama.cpp's log line)."""
        with self._lock:
            if self._inflight:  # a stray line after the request left is not news
                self._progress = {"done": done, "total": total, "rate": rate, "at": time.time()}

    def record(self, client: str, path: str, status: int, usage: dict | None) -> None:
        key = (client, path)
        with self._lock:
            if key not in self._rows and len(self._rows) >= MAX_ROWS:
                key = ("other", "other")
            row = self._rows.setdefault(key, dict.fromkeys(COUNTERS, 0))
            for r in (self._total, row):
                r["requests"] += 1
                if status == CANCELLED:
                    r["cancelled"] += 1
                elif not 200 <= status < 300:
                    r["errors"] += 1
                elif usage is None:
                    r["uncounted"] += 1
                if usage is not None:
                    r["input_tokens"] += usage["input"]
                    r["output_tokens"] += usage["output"]
                    if usage.get("cached") is not None:
                        r["cached_tokens"] += usage["cached"]
                        r["cache_basis_tokens"] += usage["input"]
            if usage is not None:
                self._last = {**usage, "at": time.time()}
        if self.listener is not None:
            self.listener(client, path, status, usage)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "kind": self.kind,
                "started": self._started,
                **self._total,
                "context_tokens": self.context_tokens,
                "last": self._last,
                "inflight": [
                    {**r, "age_s": round(time.time() - r["since"], 1)}
                    for r in self._inflight.values()
                ],
                "progress": self._progress,
                "by": [{"client": c, "path": p, **row} for (c, p), row in self._rows.items()],
            }


#: The one book of this process. Each proxy sets ``kind`` at startup.
BOOK = Book()


def begin(headers, path: str) -> int | None:
    """Mark a relayed generation as in flight (same ``/v1/`` rule as :func:`record_reply`)."""
    if not path.startswith("/v1/"):
        return None
    return BOOK.begin(client_label(headers.get("User-Agent")), path_label(path))


def end(rid: int | None) -> None:
    if rid is not None:
        BOOK.end(rid)


def record_reply(headers, path: str, status: int, usage: dict | None) -> None:
    """Record one relayed POST against :data:`BOOK`. Only OpenAI-style ``/v1/``
    calls are generations; a client probing other APIs (Hermes asks for ollama's
    ``/api/show``) would otherwise show up as failed requests."""
    if not path.startswith("/v1/"):
        return
    BOOK.record(client_label(headers.get("User-Agent")), path_label(path), status, usage)
