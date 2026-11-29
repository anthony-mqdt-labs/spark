"""Chat Completions ⇄ Responses translation for ChatGPT-plan upstreams (spec 0005).

Pure functions, no I/O. The consumer contract is
``SYMBIOTE-LLM-CONTRACT.md``: system plus user/assistant/developer text, plain
or streamed. Function tools use the SIWC-supported ``additional_tools`` input
item (flat Chat tools are *not* accepted at Responses top level on this route).

SIWC preview rules applied (developers.openai.com/siwc/…/preview-limitations):
- system-role items are rejected, so system text goes to ``instructions``;
- ``store: false`` and ``stream: true`` are required;
- ``temperature``, ``top_p``, ``max_output_tokens`` and friends are rejected, so
  they are dropped, and the caller logs what was dropped.

Anything outside this scope is refused with a 400 that names the field, so a
mistranslation is never silent.
"""

from __future__ import annotations

import json
import time

#: Present-and-meaningful → refuse (no faithful translation in this scope).
_REFUSE = (
    "functions",
    "function_call",
    "response_format",
    "audio",
    "modalities",
    "prediction",
)

#: errors-and-recovery page: error.code → HTTP status for the consumer.
_STATUS_BY_CODE = {
    "subscription_sharing_usage_limit_exceeded": 429,
    "subscription_sharing_user_not_eligible": 403,
    "subscription_sharing_unsupported_capability": 400,
    "subscription_sharing_usage_unavailable": 503,
    "subscription_sharing_user_unavailable": 503,
    "subscription_sharing_route_not_supported": 403,
    "subscription_sharing_invalid_user": 401,
    "chatpass_v2_scope_not_authorized": 403,
    "chatpass_v2_invalid_authorization_context": 403,
    "rate_limit_exceeded": 429,
}


class TranslationError(ValueError):
    def __init__(self, param: str, message: str) -> None:
        super().__init__(message)
        self.param = param


def _text(content: object, where: str, *, allow_empty: bool = False) -> str:
    if content is None and allow_empty:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for i, part in enumerate(content):
            if not (isinstance(part, dict) and part.get("type") == "text"):
                raise TranslationError(f"{where}[{i}]", "only text content parts are supported")
            parts.append(str(part.get("text", "")))
        return "".join(parts)
    raise TranslationError(where, "content must be a string or a list of text parts")


def _additional_tools(tools: object) -> dict:
    """Flat Chat Completions function tools → one SIWC ``additional_tools`` item.

    Docs: group function/custom tools in namespaces or supply them through
    ``additional_tools`` input items; top-level ``tools`` is not an option on
    this route.
    """
    if not isinstance(tools, list) or not tools:
        raise TranslationError("tools", "tools must be a non-empty list")
    out = []
    for i, tool in enumerate(tools):
        where = f"tools[{i}]"
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise TranslationError(f"{where}.type", "only type='function' tools are supported")
        fn = tool.get("function")
        if not isinstance(fn, dict):
            raise TranslationError(f"{where}.function", "function must be an object")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise TranslationError(f"{where}.function.name", "name must be a non-empty string")
        params = fn.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise TranslationError(f"{where}.function.parameters", "parameters must be an object")
        item: dict = {
            "type": "function",
            "name": name,
            "parameters": params or {},
            "strict": fn.get("strict"),
        }
        if fn.get("description") is not None:
            item["description"] = str(fn["description"])
        out.append(item)
    return {"type": "additional_tools", "role": "developer", "tools": out}


def _assistant_tool_calls(raw: object, where: str) -> list[dict]:
    if not isinstance(raw, list) or not raw:
        raise TranslationError(where, "tool_calls must be a non-empty list")
    out = []
    for i, call in enumerate(raw):
        at = f"{where}[{i}]"
        if not isinstance(call, dict) or call.get("type") != "function":
            raise TranslationError(f"{at}.type", "only type='function' tool calls are supported")
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = fn.get("name")
        call_id = call.get("id")
        if not isinstance(name, str) or not name:
            raise TranslationError(f"{at}.function.name", "name must be a non-empty string")
        if not isinstance(call_id, str) or not call_id or len(call_id) > 64:
            raise TranslationError(f"{at}.id", "id must be a non-empty string of at most 64 chars")
        out.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": str(fn.get("arguments") or "{}"),
            }
        )
    return out


def chat_to_responses(body: object) -> tuple[dict, list[str]]:
    """(responses_request, dropped_param_names). Streaming is translated too:
    the upstream is always streamed, and the proxy decides whether to collect
    it into one completion or relay it as Chat Completions SSE chunks."""
    if not isinstance(body, dict):
        raise TranslationError("body", "request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise TranslationError("model", "model is required")
    for key in _REFUSE:
        if body.get(key) not in (None, [], {}):
            raise TranslationError(key, f"'{key}' is not supported by this provider")
    choice = body.get("tool_choice")
    if choice not in (None, "auto", "required", "none"):
        raise TranslationError("tool_choice", "only 'auto', 'required' or 'none' are supported")
    if body.get("n") not in (None, 1):
        raise TranslationError("n", "only n=1 is supported")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise TranslationError("messages", "messages must be a non-empty list")

    instructions: list[str] = []
    items: list[dict] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise TranslationError(f"messages[{i}]", "each message must be an object")
        role = m.get("role")
        is_tool_reply = role == "tool"
        allow_empty = is_tool_reply or (role == "assistant" and bool(m.get("tool_calls")))
        text = _text(m.get("content"), f"messages[{i}].content", allow_empty=allow_empty)
        if role == "system":
            instructions.append(text)
        elif role == "developer":
            items.append({"role": "developer", "content": text})
        elif role == "user":
            items.append({"role": "user", "content": text})
        elif role == "assistant":
            calls = m.get("tool_calls")
            if calls:
                items.extend(_assistant_tool_calls(calls, f"messages[{i}].tool_calls"))
            if text:
                items.append({"role": "assistant", "content": text})
        elif is_tool_reply:
            call_id = m.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise TranslationError(
                    f"messages[{i}].tool_call_id", "tool_call_id must be a non-empty string"
                )
            items.append(
                {"type": "function_call_output", "call_id": call_id, "output": text}
            )
        else:
            raise TranslationError(f"messages[{i}].role", f"role {role!r} is not supported")
    if not items:
        raise TranslationError("messages", "at least one user/developer/assistant message needed")

    tools = body.get("tools")
    if tools and choice != "none":
        items.append(_additional_tools(tools))

    out: dict = {"model": model, "input": items, "store": False, "stream": True}
    if instructions:
        out["instructions"] = "\n\n".join(instructions)
    consumed = {"model", "messages", "stream", "n", "tools", "tool_choice", *_REFUSE}
    dropped = sorted(k for k in body if k not in consumed)
    return out, dropped


def _output_text(response: dict) -> str:
    """Text from a final Responses object (fallback when no deltas streamed)."""
    texts = []
    for item in response.get("output") or []:
        if isinstance(item, dict) and item.get("type") == "message":
            for c in item.get("content") or []:
                if isinstance(c, dict) and c.get("type") == "output_text":
                    texts.append(str(c.get("text", "")))
    return "".join(texts)


def _output_calls(response: dict) -> list[dict]:
    """Final function_call items (fallback when no argument deltas streamed)."""
    calls = []
    for item in response.get("output") or []:
        if isinstance(item, dict) and item.get("type") == "function_call":
            calls.append(
                {
                    "id": str(item.get("call_id") or item.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(item.get("name") or ""),
                        "arguments": str(item.get("arguments") or "{}"),
                    },
                }
            )
    return calls


class ResponseCollector:
    """Folds a Responses SSE stream into one result. Feed decoded lines; the
    result counts only after ``response.completed`` (or ``response.incomplete``).

    ``feed_line`` returns the parsed event (or ``None`` for non-data lines) so a
    streaming caller can relay deltas immediately while still collecting the
    final usage, finish reason and tool calls here.
    """

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.done = False
        self.finish = "stop"
        self.usage: dict = {}
        self.error: dict | None = None
        self.tool_calls: list[dict] = []
        self._calls: dict[str, dict] = {}
        self._final_text = ""
        self._data: list[str] = []

    @property
    def text(self) -> str:
        return "".join(self.parts) or self._final_text

    def call_for_item(self, item_id: str) -> tuple[int, dict] | None:
        """(index, tool_call) for a streaming arguments event, if seen."""
        call = self._calls.get(item_id)
        if call is None:
            return None
        return self.tool_calls.index(call), call

    def feed_line(self, line: str) -> dict | None:
        line = line.rstrip("\r\n")
        if not line:
            return self._dispatch()
        if line.startswith("data:"):
            self._data.append(line[5:].lstrip())
        # `event:`, `id:`, `retry:` and `:` comments carry nothing we need.
        return None

    def close(self) -> dict | None:
        return self._dispatch()

    def _dispatch(self) -> dict | None:
        if not self._data:
            return None
        raw = "\n".join(self._data)
        self._data = []
        if raw == "[DONE]":
            return None
        try:
            ev = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(ev, dict):
            return None
        kind = ev.get("type")
        if kind == "response.output_text.delta":
            self.parts.append(str(ev.get("delta") or ""))
        elif kind == "response.output_item.added":
            item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
            if item.get("type") == "function_call":
                call = {
                    "id": str(item.get("call_id") or item.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(item.get("name") or ""),
                        "arguments": str(item.get("arguments") or ""),
                    },
                }
                self._calls[str(item.get("id") or "")] = call
                self.tool_calls.append(call)
        elif kind == "response.function_call_arguments.delta":
            call = self._calls.get(str(ev.get("item_id") or ""))
            if call is not None:
                call["function"]["arguments"] += str(ev.get("delta") or "")
        elif kind == "response.function_call_arguments.done":
            call = self._calls.get(str(ev.get("item_id") or ""))
            if call is not None:
                call["function"]["arguments"] = str(ev.get("arguments") or "")
        elif kind == "response.output_item.done":
            item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
            if item.get("type") == "function_call":
                call = self._calls.get(str(item.get("id") or ""))
                if call is not None:
                    call["id"] = str(item.get("call_id") or call["id"])
                    call["function"]["name"] = str(item.get("name") or "")
                    call["function"]["arguments"] = str(item.get("arguments") or "")
        elif kind in ("response.completed", "response.incomplete"):
            resp = ev.get("response") if isinstance(ev.get("response"), dict) else {}
            self.usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
            self._final_text = _output_text(resp)
            if not self.tool_calls:
                self.tool_calls = _output_calls(resp)
            if self.tool_calls:
                self.finish = "tool_calls"
            if kind == "response.incomplete":
                self.finish = "length"
            self.done = True
        elif kind in ("response.failed", "error"):
            if kind == "response.failed":
                resp = ev.get("response") if isinstance(ev.get("response"), dict) else {}
                err = resp.get("error")
            else:
                err = ev.get("error") if isinstance(ev.get("error"), dict) else ev
            self.error = err if isinstance(err, dict) else {"message": str(err)}
            self.done = True
        return ev


def error_status(err: dict) -> int:
    return _STATUS_BY_CODE.get(str(err.get("code") or ""), 502)


def _usage(usage: dict) -> dict:
    prompt = int(usage.get("input_tokens") or 0)
    completion = int(usage.get("output_tokens") or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": int(usage.get("total_tokens") or prompt + completion),
    }


def to_chat_completion(
    model: str,
    text: str,
    usage: dict,
    finish: str,
    rid: str,
    tool_calls: list[dict] | None = None,
) -> dict:
    message: dict = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish = "tool_calls"
    return {
        "id": f"chatcmpl-{rid}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish,
            }
        ],
        "usage": _usage(usage),
    }


def to_chat_chunk(
    model: str,
    rid: str,
    delta: dict | None = None,
    finish: str | None = None,
    usage: dict | None = None,
) -> dict:
    """One OpenAI-shaped SSE chunk. ``usage`` is emitted on the terminal chunk."""
    out: dict = {
        "id": f"chatcmpl-{rid}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}],
    }
    if usage is not None:
        out["usage"] = _usage(usage)
    return out


def models_payload(ids: list[str]) -> dict:
    return {
        "object": "list",
        "data": [{"id": i, "object": "model", "owned_by": "openai"} for i in ids],
    }
