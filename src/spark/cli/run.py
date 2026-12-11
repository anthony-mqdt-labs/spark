"""`spark <model>` / `spark run <model>` — launch the optimal runtime server."""

from __future__ import annotations

import http.client
import json
import math
import threading
import time
import urllib.parse

import click

from ..errors import SparkError
from ..probe.host import load_or_probe
from ..runner import Supervisor
from ..runtimes import entry_for_backend, get_backend, select_backend_for
from .context import build_context
from .render import console, hint, render_server_log, success


@click.command(name="run")
@click.argument("model")
@click.option(
    "--backend", "backend_override", default=None, help="Force a specific runtime backend."
)
@click.option(
    "--dflash",
    is_flag=True,
    help="Enable the model's DFlash speculative-decoding profile (opt-in; "
    "needs a [dflash] section in the model's registry entry).",
)
@click.option(
    "--force",
    is_flag=True,
    help="Bypass the memory gate, the missing-weights refusal, and the "
    "already-serving refusal (the fetch disk floor still applies).",
)
@click.option("--reprobe", is_flag=True, help="Re-probe host before launching.")
def run_command(model: str, backend_override: str | None, dflash: bool, force: bool, reprobe: bool):
    """Launch the best-optimized inference server for MODEL."""
    ctx = build_context()
    from ..errors import ModelNotFoundError
    from ..inventory import build_inventory, resolve_for_run

    # One scan serves both resolution and the "did you mean" suggestions; a
    # failed run used to scan the whole hub cache twice.
    inv = build_inventory(ctx.paths, ctx.config, with_bytes=False)
    hit = resolve_for_run(model, ctx.paths, ctx.config, inventory=inv)
    if hit is None:
        suggestions = inv.runnable_ids[:8]
        remediation = []
        if suggestions:
            remediation.append(f"Runnable here: {', '.join(suggestions)}")
        remediation += [
            "See everything: spark list",
            f"Fetch it: spark download {model}",
        ]
        raise ModelNotFoundError(
            f"No runnable model matches '{model}'.",
            remediation=remediation,
            context={"query": model, "runnable": suggestions},
        )
    entry = hit.entry
    if hit.ephemeral:
        console.print(
            f"[dim]unregistered weights ({hit.via}) — running as "
            f"[cyan]{entry.id}[/cyan]; persist with: spark adopt {entry.id}[/dim]"
        )

    if dflash:
        if entry.dflash is None:
            from ..errors import ModelError

            raise ModelError(
                f"Model '{entry.id}' has no DFlash profile to enable.",
                remediation=[
                    "Add a [dflash] section to its registry entry, or drop --dflash.",
                ],
                context={"model": entry.id},
            )
        entry = entry.with_dflash()

    profile = load_or_probe(
        ctx.config,
        ctx.paths.host_profile_file,
        max_age_s=ctx.config.probe.max_age_s,
        force=reprobe,
    )
    available = profile.available_runtimes
    if not available:
        from ..errors import BackendUnavailableError

        raise BackendUnavailableError(
            "No inference runtimes are available on this host.",
            remediation=["Install one (see `spark doctor` for hints)."],
        )

    backend_name = backend_override or select_backend_for(entry, ctx.config, available)
    if backend_name not in available:
        from ..errors import BackendUnavailableError

        raise BackendUnavailableError(
            f"Requested backend '{backend_name}' is not available.",
            remediation=[f"Available: {', '.join(available)}"],
        )

    if entry.backend and backend_name != entry.backend:
        why = "forced with --backend" if backend_override else f"'{entry.backend}' is not available"
        console.print(
            f"[yellow]![/yellow] [dim]{entry.id} is pinned to {entry.backend}; "
            f"launching {backend_name} ({why})[/dim]"
        )
    entry, dropped = entry_for_backend(entry, backend_name)
    if dropped:
        console.print(
            f"[yellow]![/yellow] [dim]dropped {entry.backend}-tuned flags "
            f"{', '.join(dropped)} (not validated for {backend_name})[/dim]"
        )

    backend = get_backend(backend_name, ctx.config)
    ctx.telemetry.info(
        "cli",
        "run_dispatch",
        model=entry.id,
        backend=backend_name,
        dflash=dflash,
        pinned_backend=entry.backend,
        dropped_overrides=dropped,
    )

    label = backend_name + (" · dflash" if dflash else "")

    ticker = UsageTicker()

    def _on_ready(info) -> None:
        _print_ready(entry.id, label, info)
        ticker.follow(info.base_url)

    sup = Supervisor(backend, entry, ctx.config, profile, ctx.paths, ctx.secrets, force=force)
    try:
        result = sup.run(on_ready=_on_ready)
    except SparkError:
        # Server output was redirected off the terminal; surface its tail so the
        # failure reason is visible, then let the top-level renderer show the error.
        render_server_log(sup.log_path, sup.log_tail())
        raise
    except KeyboardInterrupt:
        # The supervisor traps SIGINT/SIGTERM itself (it sets a stop event), so a
        # KeyboardInterrupt only reaches here if a signal landed before its
        # handler was installed. Nothing was spawned in that window; say so.
        _print_stopped(entry.id)
        raise
    finally:
        ticker.stop()  # leaves the final totals on screen
    # Supervisor.run() terminates every child it spawned in a finally block (and
    # removes the published instance), so a clean return means no spark-owned
    # server process outlives this command — including the Ctrl+C path, which
    # surfaces here as a normal "stop_requested" result, not an exception.
    _print_stopped(entry.id, restarts=result.restarts)


def _print_stopped(model_id: str, restarts: int | None = None) -> None:
    """One-line shutdown confirmation plus the obvious next step."""
    detail = f" · restarts: {restarts}" if restarts is not None else ""
    success(f"{model_id} stopped{detail} · no spark-owned process left behind")
    hint(f"spark run {model_id}", "start it again")


def _print_ready(model_id: str, label: str, info) -> None:
    """Vite-style clean startup banner, printed the moment the server is healthy."""
    from .context import spark_version

    ver = spark_version()
    console.print()
    console.print(
        f"  [bold green]spark[/bold green] [dim]v{ver}[/dim]  "
        f"ready in [bold]{info.elapsed_s:.1f}s[/bold]"
    )
    console.print(f"  [cyan]→[/cyan]  [bold]Local:[/bold]   [cyan]{info.base_url}[/cyan]")
    console.print(f"  [cyan]→[/cyan]  [bold]Model:[/bold]   {model_id} [dim]({label})[/dim]")
    if info.api_model_id and info.api_model_id != model_id:
        # Store-backed models are addressed by absolute path, hub-backed ones by
        # repo id — the request body must carry this, not the spark alias.
        console.print(f"  [cyan]→[/cyan]  [bold]API id:[/bold]  [dim]{info.api_model_id}[/dim]")
    console.print(f"  [cyan]→[/cyan]  [bold]Logs:[/bold]   [dim]{info.log_path}[/dim]")
    if info.note:
        console.print(f"  [yellow]![/yellow]  [dim]{info.note}[/dim]")
    hint("Ctrl+C", "stop the server")


# --- live usage lines -----------------------------------------------------------
# Every spark proxy serves running totals at GET /spark/usage (shims/usage.py):
# the hosted-provider proxy, the mlx_lm filter proxy, and the supervisor's usage
# tap in front of local runtimes. A server that answers 404 there (attach-mode
# daemons, usage_tap = false) gets no lines. Local servers show prompt-cache
# reuse and context use; hosted ones show plan limits. Only numbers parsed from
# the snapshot are rendered: no upstream text reaches the terminal.

_POLL_S = 1.0


def _num(v: object) -> float | None:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _dur(seconds: float) -> str:
    m = max(0, int(seconds)) // 60
    d, rem = divmod(m, 1440)
    h, m = divmod(rem, 60)
    if d:
        return f"{d}d{h}h"
    return f"{h}h{m:02d}m" if h else f"{m}m"


def _window(lim: dict, slot: str, age_s: float) -> str | None:
    """One Codex-style window (`x-codex-<slot>-*` headers), if upstream sent it."""
    pct = _num(lim.get(f"x-codex-{slot}-used-percent"))
    if pct is None:
        return None
    mins = int(_num(lim.get(f"x-codex-{slot}-window-minutes")) or 0)
    if mins <= 0:
        name = "5h" if slot == "primary" else "weekly"
    elif mins % 1440 == 0:
        name = f"{mins // 1440}d"
    else:
        name = f"{mins // 60}h" if mins % 60 == 0 else f"{mins}m"
    out = f"{name} {pct:.0f}% used"
    after = _num(lim.get(f"x-codex-{slot}-reset-after-seconds"))
    at = _num(lim.get(f"x-codex-{slot}-reset-at"))
    left = after - age_s if after is not None else (at - time.time() if at is not None else None)
    if left is not None:
        out += f" · resets in {_dur(left)}"
    return out


def limit_text(snap: dict, now: float) -> str:
    lim = snap.get("limits") or {}
    age = now - (_num(snap.get("limits_at")) or now)
    parts = [w for slot in ("primary", "secondary") if (w := _window(lim, slot, age))]
    if not parts:
        for unit in ("tokens", "requests"):
            left = _num(lim.get(f"x-ratelimit-remaining-{unit}"))
            cap = _num(lim.get(f"x-ratelimit-limit-{unit}"))
            if left is not None and cap:
                parts.append(f"{left:,.0f}/{cap:,.0f} {unit} left")
    hit = _num(snap.get("limit_hit_at"))
    if hit is not None and now - hit < 5 * 3600:
        parts.append(f"[red]limit reached {_dur(now - hit)} ago[/red]")
    return " · ".join(parts) or "[dim]not reported by upstream[/dim]"


def _pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "–"


def cache_text(totals: dict) -> str:
    basis = totals["cache_basis_tokens"]
    if not basis:
        return "[dim]not reported by this runtime yet[/dim]"
    cached = totals["cached_tokens"]
    return f"[bold]{_pct(cached, basis)}[/bold] of prompt tokens reused [dim]({cached:,} / {basis:,})[/dim]"


def context_text(snap: dict) -> str:
    last = snap.get("last") if isinstance(snap.get("last"), dict) else None
    ctx = _num(snap.get("context_tokens"))
    if last is None:
        return "[dim]no request yet[/dim]"
    used = int(_num(last.get("input")) or 0) + int(_num(last.get("output")) or 0)
    if not ctx:
        return f"last request {used:,} tokens"
    pct = 100 * used / ctx
    color = "red" if pct >= 90 else "yellow" if pct >= 75 else "bold"
    return f"last request [{color}]{used:,} / {int(ctx):,} ({pct:.0f}%)[/{color}]"


def _clock(seconds: float) -> str:
    s = max(0, int(seconds))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s" if m else f"{s}s"


def now_text(snap: dict) -> str:
    """What the server is doing this second: idle, or N requests in flight with
    the runtime's prompt progress (llama.cpp reports it every 2K tokens)."""
    live = [r for r in snap.get("inflight") or [] if isinstance(r, dict)]
    if not live:
        return "[dim]idle[/dim]"
    oldest = max(_num(r.get("age_s")) or 0 for r in live)
    head = f"[bold]{len(live)} in flight[/bold] · {_clock(oldest)}"
    p = snap.get("progress") if isinstance(snap.get("progress"), dict) else {}
    done, total, rate = _num(p.get("done")), _num(p.get("total")), _num(p.get("rate"))
    if done is not None and total and done < total:
        part = f"reading prompt {int(done):,} / {int(total):,} ({100 * done / total:.0f}%)"
        if rate:
            part += f" · ~{_clock((total - done) / rate)} left"
        return f"{head} · [yellow]{part}[/yellow]"
    if done is not None:
        return f"{head} · generating"
    return f"{head} · working"


def usage_lines(totals: dict, snap: dict, now: float) -> str:
    reqs = totals["requests"]
    line = (
        f"  [cyan]→[/cyan]  [bold]Now:[/bold]     {now_text(snap)}\n"
        f"  [cyan]→[/cyan]  [bold]Tokens:[/bold]  in [bold]{totals['input_tokens']:,}[/bold]"
        f" · out [bold]{totals['output_tokens']:,}[/bold]"
        f" [dim]· {reqs} request{'s' if reqs != 1 else ''}"
    )
    if totals["errors"]:
        line += f" · {totals['errors']} failed"
    if totals["cancelled"]:
        line += f" · {totals['cancelled']} cancelled by client"
    if totals["uncounted"]:
        line += f" · {totals['uncounted']} without usage (not counted)"
    line += "[/dim]"
    if snap.get("kind") == "local":
        return (
            line
            + f"\n  [cyan]→[/cyan]  [bold]Cache:[/bold]   {cache_text(totals)}"
            + f"\n  [cyan]→[/cyan]  [bold]Context:[/bold] {context_text(snap)}"
        )
    return line + f"\n  [cyan]→[/cyan]  [bold]Limit:[/bold]   {limit_text(snap, now)}"


class UsageTicker:
    """Polls the proxy once a second and redraws the usage lines under the banner.

    Totals survive a proxy restart: the proxy's counters reset with it, so the
    ticker folds the last snapshot of each process (keyed by its ``started``).
    """

    _KEYS = (
        "requests",
        "errors",
        "cancelled",
        "uncounted",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "cache_basis_tokens",
    )

    def __init__(self) -> None:
        self.started = False
        self._addr = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._carried = dict.fromkeys(self._KEYS, 0)
        self._last: dict = {}

    def follow(self, base_url: str) -> None:
        self._addr = urllib.parse.urlsplit(base_url).netloc  # a restart may move ports
        if not self.started:
            self.started = True
            if console.is_terminal:  # piped output stays line-oriented
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def fold(self, snap: dict) -> dict:
        """Totals across proxy processes; returns the running sum."""
        if self._last and snap.get("started") != self._last.get("started"):
            for k in self._KEYS:
                self._carried[k] += int(_num(self._last.get(k)) or 0)
        self._last = snap
        return {k: self._carried[k] + int(_num(snap.get(k)) or 0) for k in self._KEYS}

    def _fetch(self) -> tuple[int, dict | None]:
        conn = http.client.HTTPConnection(self._addr, timeout=2)  # no env proxies
        try:
            conn.request("GET", "/spark/usage")
            resp = conn.getresponse()
            body = resp.read(64 * 1024)
            if resp.status != 200:
                return resp.status, None
            snap = json.loads(body)
            return 200, snap if isinstance(snap, dict) else None
        finally:
            conn.close()

    def _loop(self) -> None:
        from rich.live import Live

        live = None
        try:
            while not self._stop.is_set():
                try:
                    status, snap = self._fetch()
                except (OSError, http.client.HTTPException, ValueError):
                    status, snap = 0, None  # restarting: keep the last frame
                if status == 404 and live is None:
                    return  # not a provider proxy: no usage to show
                if snap is not None:
                    text = usage_lines(self.fold(snap), snap, time.time())
                    if live is None:
                        live = Live(text, console=console, auto_refresh=False)
                        live.start()
                    live.update(text, refresh=True)
                self._stop.wait(_POLL_S)
        finally:
            if live is not None:
                live.stop()
