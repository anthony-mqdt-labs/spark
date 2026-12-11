"""Runtime backend abstraction + registry.

All supported backends are server-launchers driven by a :class:`RuntimeDef`. The
generic implementation fills the TOML ``args_template`` and reports a health URL;
per-runtime subclasses override only the bits that differ (e.g. model-path
resolution). This keeps launch *flags* in config (data) and launch *logic* minimal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Type

from ..config.schema import ModelEntry, RuntimeDef, SparkConfig
from ..errors import ConfigError


class _SafeMap(dict):
    """format_map mapping that raises a clear error on unknown placeholders."""

    def __missing__(self, key: str):  # noqa: D401
        raise KeyError(key)


def _fill(token: str, ctx: dict[str, object]) -> str:
    if "{" not in token:
        return token
    try:
        return token.format_map(_SafeMap(ctx))
    except KeyError as exc:
        raise ConfigError(
            f"Unknown placeholder {exc} in launch template token {token!r}.",
            code="CFG_INVALID",
            remediation=[
                "Valid placeholders: {model_path}, {model_dir}, {model_id}, {host}, {port}.",
            ],
        ) from exc


def override_flags(overrides: dict[str, str]) -> list[str]:
    """Render per-model launch_overrides as extra CLI flags.

    ``{"--max-tokens": "2048"}`` -> ``["--max-tokens", "2048"]``;
    a value of "" yields a bare boolean flag ``["--trust-remote-code"]``."""
    out: list[str] = []
    for k, v in overrides.items():
        out.append(k)
        if v not in ("", None):
            out.append(str(v))
    return out


class Backend:
    """Generic server backend driven entirely by its RuntimeDef."""

    def __init__(self, rt: RuntimeDef, config: SparkConfig) -> None:
        self.rt = rt
        self.config = config

    # -- identity --------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.rt.name

    @property
    def default_port(self) -> int:
        return self.rt.server.default_port

    @property
    def openai_compatible(self) -> bool:
        return self.rt.server.openai_compatible

    @property
    def requires_local_weights(self) -> bool:
        """Whether spark must find this model's weights on disk before launching."""
        return self.rt.requires_local_weights

    @property
    def accepts_reserved_fd(self) -> bool:
        """Whether the launched child can adopt a port spark reserved for it.

        Only spark's own filter-proxy shim can. Other runtimes bind their own
        port after a bind-then-release probe, leaving a small residual TOCTOU
        window spark cannot close without runtime cooperation.
        """
        return False

    # Whether the runtime's HTTP surface comes up *before* its model is resident
    # (mlx_lm/mlx_vlm do: they load lazily on the first request, and answer
    # /v1/models from a cache scan without loading anything). When True, the
    # supervisor confirms readiness with a real generation rather than trusting
    # the health endpoint.
    lazy_loads_model: bool = False

    # -- model resolution ------------------------------------------------------
    def resolve_model_ref(self, entry: ModelEntry) -> str:
        """The string handed to the runtime as the model. Local path preferred;
        otherwise the HF repo id (most runtimes can fetch it)."""
        ref = entry.path or entry.hf_repo or entry.id
        return ref

    def resolve_model_dir(self, entry: ModelEntry) -> str:
        """Directory handed to runtimes that serve a *directory* of models (only
        ``{model_dir}`` templates use this). Default empty; staged by
        :meth:`prepare` in backends that need it (e.g. oMLX)."""
        return ""

    def api_model_id(self, entry: ModelEntry) -> str:
        """What a client must send as the request ``model`` field.

        Defaults to the launch ref (true for path/repo-addressed servers);
        backends whose server ignores the field (prism shim) publish the
        registry id instead, so consumers don't cargo-cult a snapshot path.
        """
        return self.resolve_model_ref(entry)

    # -- launch ----------------------------------------------------------------
    def build_launch_cmd(self, entry: ModelEntry, host: str, port: int) -> list[str]:
        ctx: dict[str, object] = {
            "model_path": self.resolve_model_ref(entry),
            "model_dir": self.resolve_model_dir(entry),
            "model_id": entry.id,
            "host": host,
            "port": port,
        }
        args = [_fill(tok, ctx) for tok in self.rt.server.args_template]
        return [self.rt.server.binary, *args, *override_flags(entry.launch_overrides)]

    def secret_env_map(self) -> dict[str, str]:
        return dict(self.rt.server.secret_env)

    def token_broker(self, secrets):
        """A parent-side broker that hands the child short-lived tokens over an
        inherited socket (``spark.secrets.broker``), or None. Only for
        credentials that rotate, which env injection cannot carry."""
        return None

    def extra_env(self) -> dict[str, str]:
        return dict(self.rt.server.env)

    # -- preparation -----------------------------------------------------------
    def prepare(self, entry: ModelEntry, *, secrets=None) -> None:
        """Hook run before launch (e.g. pull a model, verify weights). Default
        no-op. Raise a SparkError with remediation to abort the launch."""
        return None

    @property
    def attach_if_running(self) -> bool:
        return self.rt.server.attach_if_running

    # -- health ----------------------------------------------------------------
    def health_url(self, host: str, port: int) -> str:
        path = self.rt.server.health_path
        if not path.startswith("/"):
            path = "/" + path
        return f"http://{host}:{port}{path}"

    def openai_base_url(self, host: str, port: int) -> str:
        """The base URL clients should point at."""
        if self.openai_compatible:
            return f"http://{host}:{port}/v1"
        return f"http://{host}:{port}"

    def ready_timeout_s(self) -> float:
        return self.rt.server.ready_timeout_s

    def parse_progress(self, line: str) -> tuple[int, int, float] | None:
        """``(done, total, tokens_per_s)`` if a server log line reports prompt
        progress; runtimes that report none keep this default."""
        return None

    # -- prompt-cache persistence -----------------------------------------------
    def prompt_cache_dir(self, entry: ModelEntry) -> Path | None:
        """Where saved prompt caches live for this model, or None (feature off)."""
        return None

    def slot_io(self, host: str, port: int, action: str, filename: str) -> tuple[int, dict]:
        """Save/restore the server's slot to/from ``filename`` in that directory."""
        return 0, {}

    # -- readiness --------------------------------------------------------------
    def warmup(self, entry: ModelEntry, host: str, port: int, timeout_s: float) -> tuple[bool, str]:
        """Force one minimal generation so a lazy runtime actually loads the model.

        Returns ``(ok, detail)`` and never raises: the supervisor turns a False
        into a launch failure (restart, then an actionable terminal error), which
        is the only way to notice a server that answers HTTP while being unable
        to produce a token. Backends with eager loading never call this.
        """
        if not self.openai_compatible:
            return True, "warmup not applicable (non-OpenAI runtime)"

        import json
        import urllib.error
        import urllib.request

        url = f"{self.openai_base_url(host, port)}/chat/completions"
        payload = {
            "model": self.resolve_model_ref(entry),
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "temperature": 0,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if not 200 <= resp.status < 300:
                    return False, f"HTTP {resp.status}"
                return True, "generated" if resp.read(4096) else "empty response"
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read(400).decode(errors="replace").strip()
            except Exception:  # noqa: BLE001 - diagnostics only
                pass
            return False, f"HTTP {exc.code}{': ' + detail if detail else ''}"
        except Exception as exc:  # noqa: BLE001 - any failure means "not ready"
            return False, f"{type(exc).__name__}: {exc}"


# --- registry ------------------------------------------------------------------
_REGISTRY: dict[str, Type[Backend]] = {}


def register(name: str):
    def deco(cls: Type[Backend]) -> Type[Backend]:
        _REGISTRY[name] = cls
        return cls

    return deco


def get_backend(name: str, config: SparkConfig) -> Backend:
    if name not in config.runtimes:
        raise ConfigError(
            f"Unknown runtime '{name}'.",
            code="CFG_NOT_FOUND",
            remediation=["See available runtimes with `spark doctor`."],
        )
    rt = config.runtimes[name]
    cls = _REGISTRY.get(name)
    if cls is None:
        # Hosted providers are pure config: any runtime with a provider URL
        # gets the key-injecting proxy backend.
        cls = _REGISTRY["_provider"] if rt.server.provider_base_url else Backend
    return cls(rt, config)


def entry_for_backend(entry: ModelEntry, backend_name: str) -> tuple[ModelEntry, list[str]]:
    """The entry as it should launch on ``backend_name``.

    ``launch_overrides`` are tuned (and D11-validated) for the entry's pinned
    backend. Launching a *different* one — pinned runtime uninstalled, or an
    explicit ``--backend`` — would hand it foreign flags, and the server dies on
    argparse through every restart. So they are dropped, and the dropped flags
    returned for the caller to report. Unpinned entries keep theirs.
    """
    if not entry.backend or entry.backend == backend_name or not entry.launch_overrides:
        return entry, []
    dropped = sorted(entry.launch_overrides)
    return entry.model_copy(update={"launch_overrides": {}}), dropped


def select_backend_for(
    entry: ModelEntry,
    config: SparkConfig,
    available: list[str],
) -> str:
    """Pick the backend for a model: its registered choice if available, else the
    highest-preference available runtime whose model_format is compatible."""
    if entry.backend and entry.backend in available:
        return entry.backend

    def compatible(rt_name: str) -> bool:
        rt = config.runtimes.get(rt_name)
        if not rt:
            return False
        if entry.model_format in ("any", ""):
            return True
        return rt.model_format in ("any", entry.model_format)

    for cand in config.general.preference:
        if cand in available and compatible(cand):
            return cand
    # last resort: any available
    for cand in available:
        if compatible(cand):
            return cand
    from ..errors import BackendUnavailableError

    raise BackendUnavailableError(
        f"No available runtime can serve model '{entry.id}'.",
        remediation=[
            "Install a compatible runtime (see `spark doctor` for hints).",
            f"Model format is '{entry.model_format}'.",
        ],
        context={"model": entry.id, "available": available},
    )
