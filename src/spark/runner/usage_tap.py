"""In-process usage tap: how local runtimes get token, cache and context totals.

The supervisor binds the published port itself and launches the runtime on a
private loopback port. Requests are relayed by the filter proxy's handler (roster
filter off, so ``/v1/models`` is the runtime's own answer), which streams every
byte through unbuffered and books each POST reply in
:data:`spark.shims.usage.BOOK`, served at ``GET /spark/usage``.

Why in-process and not a proxy child: the memory guard and RSS sampling act on
the supervisor's direct child. A proxy child would make the guard kill the proxy
and leave the runtime holding its wired memory.
"""

from __future__ import annotations

import threading
import urllib.parse
from http.server import ThreadingHTTPServer

from ..shims import openai_filter_proxy as _fp
from ..shims import usage


class _TapHandler(_fp._Handler):
    server_version = "spark-usage-tap/1"

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass  # the book's listener writes one JSONL line per generation instead


class UsageTap:
    def __init__(
        self, host: str, port: int, upstream_port: int, *, context_tokens, log, ready_wait_s=300.0
    ) -> None:
        # Closed while the runtime loads or restarts: requests wait, not 503.
        self._gate = threading.Event()
        _fp._STATE.update(
            upstream=urllib.parse.urlparse(f"http://127.0.0.1:{upstream_port}"),
            filter_models=False,
            upstream_ready=True,
            ready_gate=self._gate,
            ready_wait_s=ready_wait_s,
        )
        usage.BOOK.kind = "local"
        usage.BOOK.context_tokens = context_tokens

        def _logged(client: str, path: str, status: int, found: dict | None) -> None:
            log.info(
                "usage_tap",
                "request_completed",
                client=client,
                path=path,
                status=status,
                input_tokens=found and found["input"],
                output_tokens=found and found["output"],
                cached_tokens=found and found["cached"],
            )

        usage.BOOK.listener = _logged
        _fp._STATE["on_event"] = lambda event, **kw: log.info("usage_tap", event, **kw)
        self._srv = ThreadingHTTPServer((host, port), _TapHandler)  # raises OSError if taken
        self._srv.daemon_threads = True
        self._thread = threading.Thread(
            target=self._srv.serve_forever, name="usage-tap", daemon=True
        )
        self._thread.start()

    def ready(self) -> None:
        self._gate.set()

    def loading(self) -> None:
        self._gate.clear()

    def stop(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2)
        usage.BOOK.listener = None
