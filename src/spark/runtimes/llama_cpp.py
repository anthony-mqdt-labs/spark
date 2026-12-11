"""llama.cpp backend — GGUF via Metal.

Resolves the model to either a local ``.gguf`` file (``--model``) or a Hugging
Face repo (``-hf user/repo``), which llama-server can fetch directly. The static
Metal flags (-ngl/-fa/--jinja) come from the runtime TOML; only the *model*
argument is computed here."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

from ..config.schema import ModelEntry
from ..errors import ModelNotFoundError
from .base import Backend, _fill, override_flags, register


#: ``slot print_timing: id 0 | task 1 | prompt processing, n_tokens = 8192,
#: progress = 0.41, t = 215.78 s / 37.96 tokens per second``
_PROGRESS = re.compile(
    r"prompt processing, n_tokens =\s*(\d+), progress = ([\d.]+), "
    r"t =\s*[\d.]+ s /\s*([\d.]+) tokens per second"
)

#: Seconds for one slot save/restore call (a few hundred MB of state, ~0.3 s here).
_SLOT_IO_TIMEOUT_S = 60.0


def _slot_call(host: str, port: int, action: str, filename: str) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://{host}:{port}/slots/0?action={action}",
        data=json.dumps({"filename": filename}).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=_SLOT_IO_TIMEOUT_S) as resp:
            return resp.status, json.loads(resp.read(64 * 1024) or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {}
    except (OSError, ValueError) as exc:
        return 0, {"error_type": type(exc).__name__}


@register("llama_cpp")
class LlamaCppBackend(Backend):
    """Prompt-cache persistence: when a model's launch_overrides set
    ``--slot-save-path``, spark saves and restores llama.cpp slots there, one per
    distinct large prompt prefix (policy: runner/prompt_cache.py). A saved file
    carries the recurrent-state checkpoints too, so hybrid models resume from a
    shared prefix, not only from an identical conversation."""

    def parse_progress(self, line: str) -> tuple[int, int, float] | None:
        m = _PROGRESS.search(line)
        if not m:
            return None
        done, frac, rate = int(m.group(1)), float(m.group(2)), float(m.group(3))
        if frac <= 0:
            return None
        return done, max(done, round(done / frac)), rate

    def prompt_cache_dir(self, entry: ModelEntry) -> Path | None:
        raw = entry.launch_overrides.get("--slot-save-path")
        return Path(raw).expanduser() if raw else None

    def slot_io(self, host: str, port: int, action: str, filename: str) -> tuple[int, dict]:
        return _slot_call(host, port, action, filename)

    def _model_spec(self, entry: ModelEntry) -> tuple[str, str]:
        """Return (flag, value): either ('--model', /path/to.gguf) or ('-hf', repo)."""
        if entry.path:
            p = Path(entry.path).expanduser()
            if p.is_file() and p.suffix == ".gguf":
                return ("--model", str(p))
            if p.is_dir():
                gg = sorted(p.glob("*.gguf"))
                if gg:
                    # Prefer the first shard of a split model if present.
                    first = next((g for g in gg if "00001-of" in g.name), gg[0])
                    return ("--model", str(first))
        if entry.hf_repo:
            return ("-hf", entry.hf_repo)
        raise ModelNotFoundError(
            f"No GGUF file or HF repo for model '{entry.id}'.",
            remediation=[
                "Re-download a GGUF build: spark download <user>/<repo>-GGUF",
                "Or point the registry entry's path at a local .gguf file.",
            ],
            context={"model": entry.id},
        )

    def build_launch_cmd(self, entry: ModelEntry, host: str, port: int) -> list[str]:
        flag, value = self._model_spec(entry)
        ctx: dict[str, object] = {
            "model_path": value,
            "model_id": entry.id,
            "host": host,
            "port": port,
        }
        out = [self.rt.server.binary]
        skip = False
        for tok in self.rt.server.args_template:
            if skip:
                skip = False
                continue
            if tok == "--model":
                out += [flag, value]  # swap in the resolved model flag/value
                skip = True  # drop the original "{model_path}" token
                continue
            out.append(_fill(tok, ctx))
        return out + override_flags(entry.launch_overrides)
