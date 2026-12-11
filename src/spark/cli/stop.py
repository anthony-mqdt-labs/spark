"""``spark stop [LABEL]``: shut down spark-launched servers.

Targets come from the live-instance manifests (``run/instances/*.json``).
:func:`read_instances` only returns records whose publisher still holds its
flock, so a recorded pid is a running ``spark run`` supervisor, not a recycled
pid. SIGTERM goes to that supervisor: it stops its runtime child (SIGKILL after
``shutdown_grace_s``), releases the port and retracts the manifest; that
retraction (or the flock's release, if it dies) is what "stopped" means here, so
the runtime is known to be gone, not just the supervisor. The runtime
itself is never signalled: the supervisor would treat that as a crash and
restart it. An attach-mode daemon (ollama) is not spark's and keeps running.
"""

from __future__ import annotations

import os
import signal
import time

import click

from ..catalog import read_instances
from ..errors import SparkError
from .context import build_context
from .render import console

#: Wait beyond the supervisor's own shutdown grace before reporting a hang.
_SLACK_S = 15.0


def match_instances(running: list[dict], label: str | None) -> list[dict]:
    """All of ``running`` for no label; else those whose alias (any case) or port is ``label``."""
    if label is None:
        return running
    want = label.strip().lower()
    return [
        r
        for r in running
        if str(r.get("model_alias", "")).lower() == want or str(r.get("port")) == want
    ]


def _describe(r: dict) -> str:
    return f"{r.get('model_alias')} (:{r.get('port')})"


@click.command(name="stop")
@click.argument("label", required=False)
def stop_command(label: str | None):
    """Stop the spark server for LABEL (model alias or port); no LABEL stops all of them."""
    ctx = build_context()
    running = read_instances(ctx.paths)
    targets = [
        r
        for r in match_instances(running, label)
        if isinstance(r.get("pid"), int) and r["pid"] > 1 and r["pid"] != os.getpid()
    ]
    if not targets:
        if label is None:
            console.print("[dim]no spark servers running[/dim]")
            return
        raise SparkError(
            f"No running spark server matches '{label}'.",
            code="STOP_NOT_FOUND",
            remediation=[
                "Running now: " + ", ".join(_describe(r) for r in running)
                if running
                else "No spark servers are running.",
                "Use a model alias or port from that list, or `spark stop` to stop all.",
            ],
            context={"label": label},
        )

    pending: dict[int, dict] = {}
    for r in targets:
        pid = r["pid"]
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue  # exited between the read and the signal: already stopped
        ctx.telemetry.info("cli", "stop_requested", model=r.get("model_alias"), pid=pid)
        pending[pid] = r

    wait_s = ctx.config.supervisor.shutdown_grace_s + _SLACK_S
    deadline = time.monotonic() + wait_s
    while pending and time.monotonic() < deadline:
        live = {r.get("pid") for r in read_instances(ctx.paths)}
        for pid in [p for p in pending if p not in live]:
            r = pending.pop(pid)
            ctx.telemetry.info("cli", "stopped", model=r.get("model_alias"), pid=pid)
        if pending:
            time.sleep(0.2)

    for r in targets:
        if r["pid"] not in pending:
            console.print(f"[green]✓[/green] stopped [cyan]{_describe(r)}[/cyan]")
    if pending:
        hung = list(pending.values())
        ctx.telemetry.error(
            "cli", "stop_timeout", pids=[r["pid"] for r in hung], waited_s=round(wait_s, 1)
        )
        raise SparkError(
            "Still running after SIGTERM: " + ", ".join(_describe(r) for r in hung) + ".",
            code="STOP_TIMEOUT",
            remediation=[
                f"Its server log says why: {ctx.paths.data_dir}/logs/servers/<model>.log",
                "Retry `spark stop`, or Ctrl+C in the terminal running `spark run`.",
                "Avoid kill -9 on the spark process: it would orphan the runtime "
                "(and its memory) behind it.",
            ],
            context={"pids": [r["pid"] for r in hung]},
        )
