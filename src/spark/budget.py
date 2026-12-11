"""Resource budgeting: unified-memory footprint and disk headroom.

On a 16 GB Apple Silicon box these are real launch gates, not advisory. Estimates
are deliberately conservative; the operator can override with ``--force``.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .config.schema import DiskPolicy, MemoryPolicy, ModelEntry, SparkConfig
from .inventory import infer_quant_and_params
from .probe.host import HostProfile
from .registry.availability import Availability

GIB = 2**30


@dataclass
class BudgetCheck:
    ok: bool
    estimate_bytes: int | None
    budget_bytes: int
    detail: str


def usable_memory_bytes(profile: HostProfile, policy: MemoryPolicy) -> int:
    return int(profile.total_memory_bytes * policy.usable_fraction)


def hydrate_budget_metadata(
    entry: ModelEntry, availability: Availability, config: SparkConfig
) -> ModelEntry:
    """Fill the fields the memory gate needs from a disk-first launch's inputs.

    Such launches synthesize their entry from a filename (quant/params) and the
    availability check (size). Without hydration ``check_memory`` sees "unknown"
    and silently returns ok=True for a 70B model. ``config`` is accepted as the
    policy source of truth for callers; the estimate itself currently depends on
    the entry and the observed weights only. The registry entry is never mutated.
    """
    inferred_quant, inferred_params = infer_quant_and_params(
        entry.hf_repo or entry.path or entry.id
    )
    updates: dict[str, object] = {}
    if not entry.quant and inferred_quant:
        updates["quant"] = inferred_quant
    if entry.params_billions is None and inferred_params is not None:
        updates["params_billions"] = inferred_params
    if not entry.size_bytes and availability.bytes_present > 1:
        updates["size_bytes"] = availability.bytes_present
    if not updates:
        return entry
    return entry.model_copy(update=updates)


def estimate_footprint_bytes(entry: ModelEntry, policy: MemoryPolicy) -> int | None:
    """Rough resident footprint = weights * overhead.

    A measured ``resident_bytes`` wins (it already includes KV and runtime
    overhead); else a quant-aware parameter estimate; else on-disk size."""
    if entry.resident_bytes:
        return entry.resident_bytes
    if entry.params_billions and entry.quant:
        bpp = policy.bytes_per_param.get(entry.quant.lower())
        if bpp:
            weights = entry.params_billions * 1e9 * bpp
            return int(weights * policy.overhead_multiplier)
    if entry.size_bytes:
        return int(entry.size_bytes * policy.overhead_multiplier)
    return None  # unknown — caller decides whether to warn or proceed


def check_memory(entry: ModelEntry, profile: HostProfile, policy: MemoryPolicy) -> BudgetCheck:
    budget = usable_memory_bytes(profile, policy)
    est = estimate_footprint_bytes(entry, policy)
    if est is None:
        return BudgetCheck(
            ok=True,
            estimate_bytes=None,
            budget_bytes=budget,
            detail="footprint unknown (no params/quant/size) — proceeding without a memory gate",
        )
    ok = est <= budget
    detail = (
        f"est {est / GIB:.1f} GiB vs budget {budget / GIB:.1f} GiB "
        f"({profile.total_memory_bytes / GIB:.0f} GiB total * {policy.usable_fraction:g})"
    )
    return BudgetCheck(ok=ok, estimate_bytes=est, budget_bytes=budget, detail=detail)


def free_disk_bytes(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0


def check_disk(path: Path, need_bytes: int, policy: DiskPolicy) -> BudgetCheck:
    free = free_disk_bytes(path)
    floor = int(policy.min_free_gib * GIB)
    remaining_after = free - need_bytes
    ok = remaining_after >= floor
    detail = (
        f"free {free / GIB:.1f} GiB, need {need_bytes / GIB:.1f} GiB, "
        f"floor {policy.min_free_gib:g} GiB -> {remaining_after / GIB:.1f} GiB left"
    )
    return BudgetCheck(ok=ok, estimate_bytes=need_bytes, budget_bytes=floor, detail=detail)
