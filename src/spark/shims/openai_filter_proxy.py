"""Filtering OpenAI-compatible proxy: one port, spark's view of the models.

Some runtimes answer ``GET /v1/models`` from their own scan of the hub cache
(``mlx_lm.server`` lists every MLX-shaped repo: embedders, TTS, STT, partials).
Harness pickers read that endpoint and offer models that cannot serve chat.
This proxy binds the published port, spawns the real server on an ephemeral
loopback port as its child, and passes everything through untouched — except
``GET /v1/models``, which it answers locally from disk truth:

* first: the served model's *public* id (``--public-id``, default ``--served-id``),
* then: every other model this server could serve, i.e. registered entries
  with weights on disk whose format is mlx-compatible.

Store-backed models are published under their short registry alias: an absolute
path is not a usable id for CLIs that validate model names (pi, omp). Request
bodies carrying a published alias are rewritten to the backend's real id before
forwarding, so the alias is a genuine API id, not just a label. Hub-backed
models keep their repo id. Generation is never blocked: a direct request for an
unlisted id still proxies through (the backend lazy-loads it or fails on its
own terms).

Anything else cached (embeddings, speech, partials, unregistered weights,
foreign formats) is dropped from the listing.

Lifecycle (single child from the supervisor's view):
* the proxy waits for the backend's health gate before reporting ready itself
  (until then its ``/v1/models`` is 503, so the supervisor keeps waiting);
* a monitor thread exits the proxy if the backend dies or stays unhealthy, so
  the supervisor's restart path fires for the unit as a whole;
* SIGTERM/SIGINT terminates the backend child first, then exits.

Runs under spark's own interpreter (needs ``spark.inventory``; imports no ML
libraries). Stdlib only.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from spark.shims import effort, usage

# Formats mlx_lm.server can plausibly serve (mirrors backend selection).
SERVABLE_FORMATS = ("mlx", "any", "")

#: Request bodies are chat payloads; anything near this is a misbehaving client.
MAX_BODY_BYTES = 64 * 2**20

#: A model roster changes only when the registry or disk changes. Harness pickers
#: poll ``/v1/models`` far more often than that, so a computed roster stays valid
#: for this long before the disk is scanned again.
ALLOWED_IDS_TTL_S = 30.0

_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Filter /v1/models to spark's roster.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True, help="Published port.")
    p.add_argument(
        "--upstream", required=True, help="Backend base URL, e.g. http://127.0.0.1:8099."
    )
    p.add_argument("--served-id", default="", help="Backend id of the launched model.")
    p.add_argument(
        "--public-id",
        default="",
        help="Public API id for the launched model (defaults to --served-id).",
    )
    p.add_argument("--health-path", default="/v1/models")
    p.add_argument("--ready-timeout-s", type=float, default=240.0)
    p.add_argument(
        "--unhealthy-exit-after",
        type=int,
        default=3,
        help="Monitor exits after this many consecutive failed checks.",
    )
    p.add_argument(
        "--monitor-interval-s",
        type=float,
        default=5.0,
        help="Seconds between backend health checks.",
    )
    p.add_argument("backend", nargs=argparse.REMAINDER, help="Backend argv after `--`.")
    args = p.parse_args(argv)
    if args.backend and args.backend[0] == "--":
        args.backend = args.backend[1:]
    if not args.backend:
        p.error("backend argv is required after `--`")
    return args


def _served_public_id(served_id: str, public_id: str = "") -> str:
    return public_id or served_id


def _registry_ids() -> dict[str, str]:
    """public API id → backend id for every registered+present servable model.

    Store-backed models get their registry alias as the public id (an absolute
    path is not a valid id for consumers that validate model names); hub-backed
    models keep the repo id the backend already understands.
    """
    try:
        from spark.config.paths import resolve_paths
        from spark.inventory import build_inventory
    except ImportError:
        return {}
    try:
        paths = resolve_paths()
        inv = build_inventory(paths, config=None, with_bytes=False)
    except Exception:  # noqa: BLE001 — listing must degrade to served-only, never 500
        return {}
    out: dict[str, str] = {}
    for entry, _avail in inv.runnable_registered:
        if entry.model_format not in SERVABLE_FORMATS:
            continue
        actual = entry.path or entry.hf_repo or entry.id
        public = entry.id if entry.path else actual
        if actual and public:
            out[public] = actual
    return out


def api_id_map(served_id: str, public_id: str = "", registry: dict | None = None) -> dict[str, str]:
    """Every published id that differs from what the backend must receive."""
    out = _registry_ids() if registry is None else registry
    public = _served_public_id(served_id, public_id)
    if public and public != served_id:
        out[public] = served_id
    return {pub: actual for pub, actual in out.items() if pub != actual}


def allowed_ids(served_id: str, public_id: str = "", registry: dict | None = None) -> list[str]:
    """Served public id first, then every other registered+present servable id."""
    served_public = _served_public_id(served_id, public_id)
    ids = [served_public] if served_public else []
    for public in _registry_ids() if registry is None else registry:
        if public and public not in ids:
            ids.append(public)
    return ids


#: One cached roster per process, primed when the backend reports ready and
#: rebuilt only on TTL expiry. ``ids=None`` means "never computed".
_MODELS_CACHE: dict = {"ids": None, "built_at": 0.0}
_MODELS_LOCK = threading.RLock()


def _refresh_allowed_ids(served_id: str | None = None, public_id: str | None = None) -> list[str]:
    """Recompute roster and alias map — the single disk-scanning seam.

    Called once at startup (see :func:`main`) and again after the TTL expires.
    A lock makes concurrent handler threads share one rebuild rather than each
    independently walking the registry/weights on the same poll.
    """
    with _MODELS_LOCK:
        sid = _STATE.get("served_id", "") if served_id is None else served_id
        pid = _STATE.get("public_id", "") if public_id is None else public_id
        registry = _registry_ids()  # one disk scan per TTL window
        _STATE["id_map"] = api_id_map(sid, pid, registry)
        ids = allowed_ids(sid, pid, registry)
        _MODELS_CACHE["ids"] = ids
        _MODELS_CACHE["built_at"] = time.monotonic()
        return ids


def _cached_ids() -> list[str]:
    """The cached roster, refreshing it at most once per TTL window."""
    ids = _MODELS_CACHE["ids"]
    if ids is None or time.monotonic() - _MODELS_CACHE["built_at"] >= ALLOWED_IDS_TTL_S:
        with _MODELS_LOCK:
            ids = _MODELS_CACHE["ids"]
            if ids is None or time.monotonic() - _MODELS_CACHE["built_at"] >= ALLOWED_IDS_TTL_S:
                ids = _refresh_allowed_ids()
    return ids


def models_payload() -> dict:
    return {
        "object": "list",
        "data": [{"id": i, "object": "model"} for i in _cached_ids()],
    }


_STATE: dict = {}


def _upstream_host(parts: urllib.parse.ParseResult) -> str:
    """The upstream hostname, or a loud, actionable error if the URL has none."""
    host = parts.hostname
    if not host:
        raise ValueError(
            f"upstream URL {parts.geturl()!r} has no host; "
            "pass --upstream http://127.0.0.1:<port> (the backend's bind address)."
        )
    return host


def _upstream(parts: urllib.parse.ParseResult):
    if parts.scheme != "http":
        raise ValueError(f"only http upstreams supported: {parts.geturl()}")
    host = _upstream_host(parts)
    return http.client.HTTPConnection(host, parts.port or 80, timeout=None)


def _is_models_request(handler: BaseHTTPRequestHandler) -> bool:
    path = urllib.parse.urlsplit(handler.path).path.rstrip("/") or "/"
    return handler.command == "GET" and path == "/v1/models"


class _Handler(BaseHTTPRequestHandler):
    server_version = "spark-filter-proxy/1"

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        sys.stderr.write(f"[proxy] {self.address_string()} {format % args}\n")

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _with_effort(doc: dict, level: str, fwd: dict) -> bytes:
        doc["reasoning_effort"] = level
        body = json.dumps(doc).encode()
        fwd["Content-Length"] = str(len(body))
        return body

    def _relay_buffered(self, resp, raw: bytes) -> None:
        """Send a reply whose body was already read (to inspect it) unchanged."""
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in _HOP_HEADERS and k.lower() != "content-length":
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _handle(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/spark/usage" and self.command == "GET":
            self._send_json(200, usage.BOOK.snapshot())
            return
        # The supervisor's in-process usage tap reuses this handler with the
        # roster filter off: there, /v1/models is the runtime's own answer.
        is_models = _is_models_request(self) and _STATE.get("filter_models", True)
        if is_models and _STATE.get("upstream_ready"):
            self._send_json(200, models_payload())
            return
        if is_models:
            self._send_json(503, {"error": "backend not ready"})
            return
        # The usage tap binds the published port before the model is loaded.
        # Hold requests until the supervisor says the runtime is ready instead
        # of relaying the runtime's "loading" 503 (clients count that as failed).
        gate = _STATE.get("ready_gate")
        if gate is not None and not gate.wait(_STATE.get("ready_wait_s", 300.0)):
            self._send_json(
                503, {"error": {"message": "model is still loading", "type": "unavailable"}}
            )
            return
        # Passthrough: same method/path/body, hop headers stripped.
        raw_len = self.headers.get("Content-Length") or "0"
        if not raw_len.isdigit() or int(raw_len) > MAX_BODY_BYTES:
            self._send_json(400, {"error": "missing, invalid, or oversized Content-Length"})
            return
        length = int(raw_len)
        if not length and "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            # Forwarding would silently drop the body; refuse loudly instead.
            self._send_json(411, {"error": "chunked request bodies are not supported"})
            return
        body = self.rfile.read(length) if length else None
        fwd = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS}
        # A published alias is a real API id for clients, but the backend needs
        # the path/repo it resolved at launch. Rewrite only the `model` field of
        # JSON bodies; every other byte of the request passes through untouched.
        doc = None
        if body and self.command == "POST" and path.startswith("/v1/"):
            id_map = _STATE.get("id_map") or {}
            try:
                doc = json.loads(body)
            except ValueError:
                doc = None
            if isinstance(doc, dict) and isinstance(doc.get("model"), str):
                actual = id_map.get(doc["model"])
                if actual and actual != doc["model"]:
                    doc["model"] = actual
                    body = json.dumps(doc).encode()
                    fwd["Content-Length"] = str(len(body))
        # reasoning_effort: a level this model refused before is stepped down
        # up front (see shims/effort.py); a first refusal is retried once below.
        efforts = _STATE.setdefault("effort_map", {})
        asked = doc.get("reasoning_effort") if isinstance(doc, dict) else None
        ekey = (doc.get("model"), asked) if isinstance(asked, str) else None
        if ekey in efforts:
            body = self._with_effort(doc, efforts[ekey], fwd)
        # A client that hangs up must cancel the generation: llama.cpp aborts a
        # task when its socket closes, but this relay's upstream socket stays
        # open, and during a long prefill there is nothing to write that would
        # reveal the hang-up. A watcher closes the upstream side instead.
        hung_up, done = threading.Event(), threading.Event()
        self._live_conn = None
        threading.Thread(target=self._watch_client, args=(done, hung_up), daemon=True).start()
        rid = usage.begin(self.headers, path) if self.command == "POST" else None
        # Saved prompt caches (runner/prompt_cache.py), when the supervisor set one up.
        cache = _STATE.get("prompt_cache")
        prefix = cache.on_request(doc) if cache is not None and doc is not None else None
        self._ok = False
        try:
            self._relay(path, body, fwd, doc, asked, ekey, efforts, hung_up)
        finally:
            done.set()
            usage.end(rid)
            if cache is not None and doc is not None:  # GETs never touch the slot
                cache.on_complete(prefix, self._ok)

    def _client_gone(self) -> bool:
        """The client closed its end (readable with no bytes), or the socket is dead."""
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _watch_client(self, done: threading.Event, hung_up: threading.Event) -> None:
        while not done.wait(0.25):
            if self._client_gone():
                hung_up.set()
                live = self._live_conn
                if live is not None and live.sock is not None:
                    with contextlib.suppress(OSError):
                        live.sock.shutdown(socket.SHUT_RDWR)  # upstream sees the hang-up
                return

    def _open(self, body: bytes | None, fwd: dict):
        conn = _upstream(_STATE["upstream"])
        self._live_conn = conn
        conn.request(self.command, self.path, body=body, headers=fwd)
        return conn, conn.getresponse()

    def _record(self, path: str, status: int, found: dict | None, hung_up) -> None:
        # Usage means the generation finished, even if the client left after it.
        if found is None and hung_up.is_set():
            status = usage.CANCELLED
        self._ok = 200 <= status < 300 and found is not None
        usage.record_reply(self.headers, path, status, found)

    def _relay(self, path, body, fwd, doc, asked, ekey, efforts, hung_up) -> None:
        conn = None
        try:
            conn, resp = self._open(body, fwd)
            if resp.status == 400 and ekey is not None and ekey not in efforts:
                raw = resp.read(64 * 1024)
                step = effort.from_refusal(raw)
                if step is None or step[0] != asked:
                    self._relay_buffered(resp, raw)
                    conn.close()
                    self._record(path, resp.status, None, hung_up)
                    return
                efforts[ekey] = step[1]
                notify = _STATE.get("on_event")
                if notify is not None:
                    notify("reasoning_effort_stepped_down", requested=asked, sent=step[1])
                conn.close()
                conn, resp = self._open(self._with_effort(doc, step[1], fwd), fwd)
        except (OSError, http.client.HTTPException) as exc:
            if conn is not None:
                conn.close()
            if hung_up.is_set():  # our own shutdown after the client left
                if self.command == "POST":
                    self._record(path, usage.CANCELLED, None, hung_up)
                return
            self._send_json(502, {"error": f"backend unreachable: {exc}"})
            return
        # Only POSTs are generations; GET polls (models, health) are not counted.
        scan = usage.Scanner(resp.getheader("Content-Type")) if self.command == "POST" else None
        try:
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in _HOP_HEADERS:
                    self.send_header(k, v)
            self.end_headers()
            # Stream, never buffer: `stream: true` completions are SSE, and a
            # buffered proxy turns time-to-first-token into total time. The
            # response is close-delimited (HTTP/1.0 handler) unless upstream
            # sent a Content-Length, which is forwarded as-is. The scanner reads
            # each chunk only after it has been written to the client.
            while chunk := resp.read1(64 * 1024):
                self.wfile.write(chunk)
                self.wfile.flush()
                if scan is not None:
                    scan.feed(chunk)
        except (OSError, http.client.HTTPException):
            if self._client_gone():
                hung_up.set()  # client went away (else upstream died mid-body)
        finally:
            conn.close()
            if scan is not None:
                self._record(path, resp.status, scan.finish(), hung_up)

    do_GET = _handle
    do_POST = _handle
    do_PUT = _handle
    do_DELETE = _handle
    do_PATCH = _handle
    do_OPTIONS = _handle
    do_HEAD = _handle


def _spawn_backend(argv: list[str]) -> "subprocess.Popen[bytes]":
    # Backend output inherits ours: it lands in spark's server log unmodified.
    return subprocess.Popen(argv)


def _adopted_server(fd: int, host: str, port: int, handler=None) -> ThreadingHTTPServer:
    """Serve on spark's pre-bound listening socket instead of binding our own.

    ``SPARK_LISTEN_FD`` arrives via ``pass_fds`` from the supervisor, which held
    the port from preflight to exec. Adopting that fd means no second bind: a
    same-user process cannot take the port in the gap. Without the env var the
    ordinary bind path below stays unchanged (back-compat).
    """

    class _AdoptedServer(ThreadingHTTPServer):
        def server_bind(self) -> None:
            self.socket = socket.socket(fileno=fd)  # takes over the inherited fd
            self.server_address = (host, port)
            self.server_name = host
            self.server_port = port

    return _AdoptedServer((host, port), handler or _Handler)


def _probe_health(parts: urllib.parse.ParseResult, health_path: str) -> bool:
    """One health poll: drain the body and close both response and connection.

    A long-lived server is polled every few seconds for its whole life; leaking
    one ``HTTPConnection`` per poll accumulates sockets/fds until the process
    runs out. Reading the body also lets the socket close cleanly instead of
    stranding unread bytes on a half-open connection.
    """
    host = _upstream_host(parts)
    with contextlib.closing(http.client.HTTPConnection(host, parts.port or 80, timeout=5)) as conn:
        conn.request("GET", health_path)
        with contextlib.closing(conn.getresponse()) as resp:
            resp.read()
            return 200 <= resp.status < 300


def _wait_ready(upstream: str, health_path: str, timeout_s: float) -> bool:
    parts = urllib.parse.urlparse(upstream)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if _probe_health(parts, health_path):
                return True
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(1.0)
    return False


def _terminate_child(child: "subprocess.Popen[bytes]") -> None:
    """Stop the backend, escalating to kill. The proxy must never exit while
    its child still runs: an orphaned server would hold VRAM/RAM and serve
    stale weights invisibly beside the restarted unit."""
    try:
        child.terminate()
        child.wait(timeout=10)
    except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
        try:
            child.kill()
        except (OSError, subprocess.SubprocessError):
            pass


def _monitor(
    child: "subprocess.Popen[bytes]",
    upstream: str,
    health_path: str,
    max_failures: int,
    stop: threading.Event,
    interval_s: float = 5.0,
) -> None:
    """Exit the proxy when the backend is gone: supervisor restarts the unit."""
    failures = 0
    parts = urllib.parse.urlparse(upstream)
    while not stop.wait(interval_s):
        if child.poll() is not None:
            print(
                f"[proxy] backend exited (code {child.returncode}); exiting",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
        try:
            ok = _probe_health(parts, health_path)
        except (OSError, http.client.HTTPException):
            ok = False
        failures = 0 if ok else failures + 1
        if failures >= max_failures:
            print("[proxy] backend unhealthy; exiting", file=sys.stderr, flush=True)
            _terminate_child(child)
            os._exit(1)


def main(argv=None) -> int:
    args = _parse_args(argv)
    _STATE.update(
        upstream=urllib.parse.urlparse(args.upstream),
        served_id=args.served_id,
        public_id=args.public_id,
        upstream_ready=False,
    )
    # Consume the handoff: the fd belongs to this proxy, not to the backend we
    # spawn below (which would otherwise inherit a stale env value).
    listen_fd = os.environ.pop("SPARK_LISTEN_FD", None)
    child = _spawn_backend(args.backend)
    stop = threading.Event()

    def _shutdown(signum, _frame):
        print(f"[proxy] signal {signum}; terminating backend", file=sys.stderr, flush=True)
        stop.set()
        _terminate_child(child)
        raise SystemExit(0)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _shutdown)
        except (ValueError, OSError):
            pass

    # Bind the published port *now*, not after the model loads: the supervisor
    # picked it as free seconds ago, and a load can take minutes. When spark
    # reserved the port it also passed the listening fd; adopt it rather than
    # binding again. Until the backend is healthy, /v1/models answers 503 so the
    # supervisor keeps waiting.
    try:
        if listen_fd is None:
            server = ThreadingHTTPServer((args.host, args.port), _Handler)
        else:
            server = _adopted_server(int(listen_fd), args.host, args.port)
    except (OSError, ValueError) as exc:
        print(
            f"[proxy] FATAL: cannot listen on {args.host}:{args.port}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        _terminate_child(child)
        return 1
    server.daemon_threads = True
    serve_thread = threading.Thread(target=server.serve_forever, daemon=True)
    serve_thread.start()
    print(
        f"[proxy] listening on http://{args.host}:{args.port} "
        f"(upstream {args.upstream}); waiting for backend{args.health_path} …",
        flush=True,
    )
    try:
        if not _wait_ready(args.upstream, args.health_path, args.ready_timeout_s):
            print("[proxy] FATAL: backend never became ready", file=sys.stderr)
            _terminate_child(child)
            return 1
        # Prime the roster while still single-threaded, before the ready flag
        # lets handler threads answer /v1/models.
        # public_id is read from _STATE, so a one-arg seam stays testable.
        _refresh_allowed_ids(args.served_id)
        _STATE["upstream_ready"] = True
        threading.Thread(
            target=_monitor,
            args=(
                child,
                args.upstream,
                args.health_path,
                args.unhealthy_exit_after,
                stop,
                args.monitor_interval_s,
            ),
            daemon=True,
        ).start()
        while not stop.wait(1.0):  # timed: the signal handler stays responsive
            if child.poll() is not None:
                return 1  # monitor normally catches this first
    except KeyboardInterrupt:
        _terminate_child(child)
    finally:
        # Close the adopted fd (or a normal listener) on every exit path: a
        # supervisor restart must be able to take the same port again.
        if serve_thread.is_alive():
            server.shutdown()
        serve_thread.join(timeout=1.0)
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
