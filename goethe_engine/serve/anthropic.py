"""Anthropic's /v1/messages: the request as a chat request, the answer as messages events."""
import json
import uuid

from . import openai as SO


def from_anthropic(b):
    """An Anthropic Messages request as a chat request: system, text, thinking, tool_use and tool_result blocks, custom tools; tool_choice
    any or tool forces a call (required, or the named function)."""
    ms = [dict(role="system", content=SO._text(b["system"]))] if b.get("system") else []
    for m in b.get("messages") or []:
        if not isinstance(m, dict):
            raise SO.ApiError(400, "each message must be an object", code="invalid_parameter", param="messages")
        c = m.get("content")
        if not isinstance(c, list):
            ms.append(dict(role=m.get("role"), content=c))
            continue
        text, think, calls = SO._text(c, ()), "", []   # refuses media parts
        for p in (p for p in c if isinstance(p, dict)):
            t = p.get("type")
            if t == "text":
                text += p.get("text", "")
            elif t == "thinking":
                think += p.get("thinking", "")
            elif t == "tool_use":
                calls.append(SO._call(p.get("id"), p.get("name"), p.get("input")))
            elif t == "tool_result":
                ms.append(dict(role="tool", tool_call_id=p.get("tool_use_id"), content=SO._text(p.get("content"))))
        if text or think or calls:
            ms.append(dict(role=m.get("role"), content=text, **({"reasoning_content": think} if think else {}), **({"tool_calls": calls} if calls else {})))
    out = dict(SO._common(b, "max_tokens"), messages=ms)
    tools = [dict(type="function", function=dict(name=t["name"], description=t.get("description", ""), parameters=t.get("input_schema") or {}))
             for t in b.get("tools") or [] if isinstance(t, dict) and t.get("name") and t.get("type") in (None, "custom")]
    if tools:
        out["tools"] = tools
    if b.get("tool_choice"):
        c = b["tool_choice"]
        t = c.get("type")   # not an object: a malformed request (converted)
        out["tool_choice"] = dict(type="function", function=dict(name=c.get("name"))) if t == "tool" else \
            dict(auto="auto", any="required", none="none").get(t, c)   # another shape: refused as a chat tool_choice
        if c.get("disable_parallel_tool_use") is True:
            out["parallel_tool_calls"] = False
    if b.get("stop_sequences"):
        out["stop"] = b["stop_sequences"]
    return out


class MessagesOut:
    """Anthropic's Messages shape: thinking, text and tool_use content blocks; streamed as message_start, one start/delta/stop run per
    block, message_delta (stop_reason, output tokens) and message_stop."""
    STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}

    def __init__(self, h, body, chat, plen):
        self.h, self.plen, self.id, self.open, self.n, self.last = h, plen, "msg_" + uuid.uuid4().hex[:24], None, 0, None

    def ev(self, kind, **kw):
        self.h._sse(dict(type=kind, **kw), event=kind)

    def start(self, n):
        self.ev("message_start", message=dict(id=self.id, type="message", role="assistant", content=[], model=self.h.srv.name, stop_reason=None,
                                              stop_sequence=None, usage=dict(input_tokens=self.plen, output_tokens=0)))

    def close(self):
        if self.open:
            self.ev("content_block_stop", index=self.n)
            self.n, self.open = self.n + 1, None

    def part(self, i, k, v, c=None):
        if k == "tool":
            self.close()
            f = v["function"]
            self.ev("content_block_start", index=self.n, content_block=dict(type="tool_use", id=v["id"], name=f["name"], input={}))
            self.ev("content_block_delta", index=self.n, delta=dict(type="input_json_delta", partial_json=f["arguments"]))
            self.open = "tool"
            return self.close()
        kind = "thinking" if k == "reasoning" else "text"
        if self.open != kind:
            self.close()
            self.ev("content_block_start", index=self.n, content_block={"type": kind, kind: ""})
            self.open = kind
        self.ev("content_block_delta", index=self.n, delta={"type": f"{kind}_delta", kind: v})

    def finish(self, i, c):
        self.close()
        self.last = c

    def done(self, u):
        self.ev("message_delta", delta=dict(stop_reason=self.STOP[self.last.finish], stop_sequence=None), usage=usage_of(u))
        self.ev("message_stop")

    def error(self, e):
        self.ev("error", error=dict(type=e.kind, message=str(e)))

    def body(self, chs, u):
        c = chs[0]
        blocks = ([dict(type="thinking", thinking=c.reasoning, signature="")] if c.reasoning else []) + ([dict(type="text", text=c.text)] if c.text else [])
        blocks += [dict(type="tool_use", id=t["id"], name=t["function"]["name"], input=json.loads(t["function"]["arguments"] or "{}")) for t in c.calls]
        return dict(id=self.id, type="message", role="assistant", model=self.h.srv.name, content=blocks, stop_reason=self.STOP[c.finish],
                    stop_sequence=None, usage=usage_of(u))


def usage_of(u):
    """Anthropic's usage: input_tokens leaves out the prompt tokens served from the prefix cache, which cache_read_input_tokens counts."""
    cached = u.get("prompt_tokens_details", {}).get("cached_tokens")
    out = dict(input_tokens=u["prompt_tokens"] - (cached or 0), output_tokens=u["completion_tokens"])
    if cached is not None:
        out["cache_read_input_tokens"] = cached
    return out
