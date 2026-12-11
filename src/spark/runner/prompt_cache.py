"""Saved prompt caches, one per distinct large prompt prefix.

Agents send the same long prefix (system prompt + tool schemas, ~10-20K tokens)
at the start of every conversation, and different jobs send different ones
(Hermes chat vs Hermes cron). A cold prefill of that prefix costs minutes on a
small machine; a saved llama.cpp slot restores it in ~0.2 s.

Identity without content: a prefix is fingerprinted as cumulative SHA-256 hashes
at every 1 KiB of its text (system messages, then tool schemas, the order a chat
template renders them). Two fingerprints share as many leading hashes as their
texts share leading KiB, so "yesterday's file still covers today's prompt up to
the date line" is measurable while the index holds no prompt text.

Policy:
* first completed request of an unseen prefix -> save its slot (cap: MAX_FILES,
  least recently used evicted);
* a large request -> restore the best saved match if it beats what the slot
  holds and nothing else is in flight. The server has one slot, so a small
  request (Hermes' title generation right after the first turn) evicts the
  prefix: the slot then holds nothing worth keeping and the next large request
  restores again. llama.cpp's RAM cache does not cover this hybrid model;
* clean stop -> refresh the file of the prefix last served; start -> restore the
  most recently used file.
Prompts under MIN_CHARS (title generation, probes) are ignored: they are cheap
to recompute and must never displace a large prefix.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

CHUNK_CHARS = 1024
MIN_CHARS = 16 * 1024  # ~4K tokens
MAX_FILES = 8  # ~0.4 GB per 20K-token prompt: ~3.3 GB worst case for agent prompts
#: Leading chunks two prefixes must share before a saved file is worth restoring.
MIN_MATCH_CHUNKS = 8
#: A saved file covering this share of a prefix counts as "already saved".
COVERED = 0.9

#: ``(action, filename) -> (http_status, reply)``: the backend's slot API.
SlotIO = Callable[[str, str], tuple[int, dict]]


def prefix_text(doc: object) -> str:
    """Leading system/developer messages, then tool schemas, as one string."""
    if not isinstance(doc, dict) or not isinstance(doc.get("messages"), list):
        return ""
    parts: list[str] = []
    for m in doc["messages"]:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer"):
            break
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        parts.append(c if isinstance(c, str) else "")
    if doc.get("tools") is not None:
        parts.append(json.dumps(doc["tools"], separators=(",", ":")))
    return "\x00".join(parts)


def fingerprint(doc: object) -> list[str] | None:
    text = prefix_text(doc)
    if len(text) < MIN_CHARS:
        return None
    h = hashlib.sha256()
    out = []
    data = text.encode()
    for i in range(0, len(data), CHUNK_CHARS):
        h.update(data[i : i + CHUNK_CHARS])
        out.append(h.copy().hexdigest()[:16])
    return out


def shared(a: list[str] | None, b: list[str] | None) -> int:
    """Leading chunks two fingerprints have in common."""
    n = 0
    for x, y in zip(a or (), b or (), strict=False):  # lengths differ by design
        if x != y:
            break
        n += 1
    return n


class PromptCacheStore:
    def __init__(self, directory: Path, stem: str, io: SlotIO, log, inflight: Callable[[], int]):
        self._dir = directory
        self._stem = stem
        self._io = io
        self._log = log
        self._inflight = inflight  # requests in the relay right now, including the caller's
        self._lock = threading.Lock()
        self._index_path = directory / f"{stem}.index.json"
        self._entries: list[dict] = self._load()
        self._current: list[str] | None = None  # prefix the slot holds

    # -- index -------------------------------------------------------------------
    def _load(self) -> list[dict]:
        try:
            raw = json.loads(self._index_path.read_text())
        except (OSError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        return [
            e
            for e in raw
            if isinstance(e, dict)
            and isinstance(e.get("file"), str)
            and "/" not in e["file"]  # the index is data: never a path out of the dir
            and isinstance(e.get("chunks"), list)
            and (self._dir / e["file"]).is_file()
        ]

    def _store(self) -> None:
        tmp = self._index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries))
        os.replace(tmp, self._index_path)

    def _best(self, fp: list[str]) -> tuple[dict | None, int]:
        best, n = None, 0
        for e in self._entries:
            k = shared(fp, e["chunks"])
            if k > n:
                best, n = e, k
        return best, n

    # -- slot calls ----------------------------------------------------------------
    def _restore(self, entry: dict, why: str) -> bool:
        status, out = self._io("restore", entry["file"])
        if status != 200:
            # Built for other flags (cache type, context): it would fail every time.
            (self._dir / entry["file"]).unlink(missing_ok=True)
            self._entries.remove(entry)
            self._store()
            self._log.warn("prompt_cache", "prompt_cache_discarded", status=status, why=why)
            return False
        entry["used"] = time.time()
        self._current = entry["chunks"]
        self._store()
        self._log.info(
            "prompt_cache",
            "prompt_cache_restored",
            why=why,
            tokens=out.get("n_restored"),
            ms=(out.get("timings") or {}).get("restore_ms"),
        )
        return True

    def _save(self, fp: list[str], entry: dict | None, why: str) -> None:
        name = entry["file"] if entry else f"{self._stem}-{uuid.uuid4().hex[:8]}.bin"
        tmp = f"{self._stem}.saving.bin"
        status, out = self._io("save", tmp)
        # ~4 chars per token: a slot holding far fewer tokens than the prefix has
        # moved on to a small prompt (title generation) and is not this prefix.
        floor = len(fp) * CHUNK_CHARS // 8
        if status != 200 or (out.get("n_saved") or 0) < floor:
            (self._dir / tmp).unlink(missing_ok=True)
            self._log.info(
                "prompt_cache",
                "prompt_cache_not_saved",
                status=status,
                why=why,
                tokens=out.get("n_saved"),
            )
            return
        os.replace(self._dir / tmp, self._dir / name)
        if entry is None:
            entry = {"file": name}
            self._entries.append(entry)
        entry.update(chunks=fp, used=time.time(), tokens=out.get("n_saved"))
        for old in sorted(self._entries, key=lambda e: e.get("used", 0))[:-MAX_FILES]:
            (self._dir / old["file"]).unlink(missing_ok=True)
            self._entries.remove(old)
        self._store()
        self._log.info(
            "prompt_cache",
            "prompt_cache_saved",
            why=why,
            tokens=out.get("n_saved"),
            bytes=out.get("n_written"),
            files=len(self._entries),
        )

    # -- hooks -----------------------------------------------------------------------
    def on_start(self) -> None:
        with self._lock:
            if self._entries:
                self._restore(max(self._entries, key=lambda e: e.get("used", 0)), "start")

    def on_request(self, doc: object) -> list[str] | None:
        fp = fingerprint(doc)
        if fp is None:
            return None
        with self._lock:
            best, n = self._best(fp)
            self._log.info(
                "prompt_cache",
                "prompt_cache_match",
                chunks=len(fp),
                best_shared=n,
                slot_shared=shared(fp, self._current),
            )
            if (
                best is not None
                and n >= MIN_MATCH_CHUNKS
                and n > shared(fp, self._current)
                and self._inflight() <= 1
            ):
                self._restore(best, "request")
        return fp

    def on_complete(self, fp: list[str] | None, ok: bool) -> None:
        if fp is None:
            if ok:  # a small prompt now fills the single slot: the prefix is gone
                with self._lock:
                    self._current = None
            return
        if not ok:
            return
        with self._lock:
            self._current = fp
            best, n = self._best(fp)
            if n >= COVERED * len(fp) or self._inflight() > 0:
                return  # already saved (or the slot moved on to another request)
            self._save(fp, None, "new_prefix")

    def on_stop(self) -> None:
        with self._lock:
            if self._current is None or self._inflight() > 0:
                return  # never overwrite a saved prefix with a small prompt's slot
            best, n = self._best(self._current)
            entry = best if best is not None and n >= COVERED * len(self._current) else None
            self._save(self._current, entry, "stop")
