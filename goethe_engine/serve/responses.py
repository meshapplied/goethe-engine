"""OpenAI's /v1/responses (stateless): the request as a chat request, the answer as response events."""
import time
import uuid

from . import openai as SO


def from_responses(b):
    """An OpenAI Responses request as a chat request: instructions, input messages (developer as system), function_call and
    function_call_output items, function tools; reasoning items are the model's own past thinking and are not replayed."""
    ms = [dict(role="system", content=b["instructions"])] if b.get("instructions") else []
    items = b.get("input")
    for it in [dict(role="user", content=items)] if isinstance(items, str) else items or []:
        if not isinstance(it, dict):
            raise SO.ApiError(400, "each input item must be an object", code="invalid_parameter", param="input")
        t = it.get("type", "message")
        if t == "message":
            ms.append(dict(role="system" if it.get("role") == "developer" else it.get("role"), content=SO._text(it.get("content"), param="input")))
        elif t == "function_call":
            call = SO._call(it.get("call_id"), it.get("name"), it.get("arguments"))
            if ms and ms[-1]["role"] == "assistant":
                ms[-1].setdefault("tool_calls", []).append(call)
            else:
                ms.append(dict(role="assistant", content="", tool_calls=[call]))
        elif t == "function_call_output":
            ms.append(dict(role="tool", tool_call_id=it.get("call_id"), content=SO._text(it.get("output"), param="input")))
    out = dict(SO._common(b, "max_output_tokens"), messages=ms)
    tools = [dict(type="function", function=dict(name=t["name"], description=t.get("description", ""), parameters=t.get("parameters") or {}))
             for t in b.get("tools") or [] if isinstance(t, dict) and t.get("type") == "function" and t.get("name")]
    if tools:
        out["tools"] = tools
    if b.get("tool_choice") is not None:
        c = b["tool_choice"]
        out["tool_choice"] = dict(type="function", function=dict(name=c.get("name"))) if isinstance(c, dict) else c
    return out


class ResponsesOut:
    """OpenAI's Responses shape: reasoning, message and function_call output items; streamed as response.created, output_item.added,
    text deltas and output_item.done per item, then response.completed with the usage."""

    def __init__(self, h, body, chat, plen):
        self.h, self.id, self.items, self.open, self.created, self.finish_reason = h, "resp_" + uuid.uuid4().hex[:24], [], None, int(time.time()), None

    def ev(self, kind, **kw):
        self.h._sse(dict(type=kind, **kw), event=kind)

    def response(self, status, u=None, finish=None):
        r = dict(id=self.id, object="response", created_at=self.created, status=status, model=self.h.srv.name, output=self.items)
        if u is not None:
            r["usage"] = dict(input_tokens=u["prompt_tokens"], output_tokens=u["completion_tokens"], total_tokens=u["total_tokens"],
                              output_tokens_details=dict(reasoning_tokens=0))
            if "prompt_tokens_details" in u:
                r["usage"]["input_tokens_details"] = u["prompt_tokens_details"]
        if finish == "length":
            r["status"], r["incomplete_details"] = "incomplete", dict(reason="max_output_tokens")
        return r

    @staticmethod
    def item(kind, text="", call=None):
        uid = uuid.uuid4().hex[:24]
        if kind == "tool":
            f = call["function"]
            return dict(type="function_call", id="fc_" + uid, call_id=call["id"], name=f["name"], arguments=f["arguments"], status="completed")
        if kind == "reasoning":
            return dict(type="reasoning", id="rs_" + uid, summary=[], content=[dict(type="reasoning_text", text=text)])
        return dict(type="message", id="msg_" + uid, role="assistant", status="completed", content=[dict(type="output_text", text=text, annotations=[])])

    def start(self, n):
        self.ev("response.created", response=self.response("in_progress"))

    def close(self):
        if self.open:
            self.ev("response.output_item.done", output_index=len(self.items) - 1, item=self.items[-1])
            self.open = None

    def part(self, i, k, v, c=None):
        kind = "reasoning" if k == "reasoning" else "tool" if k == "tool" else "message"
        if self.open != kind or kind == "tool":
            self.close()
            self.items.append(self.item(kind, call=v if kind == "tool" else None))
            self.ev("response.output_item.added", output_index=len(self.items) - 1, item=self.items[-1])
            self.open = kind
        it, at = self.items[-1], len(self.items) - 1
        if kind == "message":
            it["content"][0]["text"] += v
            self.ev("response.output_text.delta", item_id=it["id"], output_index=at, content_index=0, delta=v)
        elif kind == "reasoning":
            it["content"][0]["text"] += v
            self.ev("response.reasoning_text.delta", item_id=it["id"], output_index=at, content_index=0, delta=v)

    def finish(self, i, c):
        self.close()
        self.finish_reason = c.finish

    def done(self, u):
        self.ev("response.completed", response=self.response("completed", u, self.finish_reason))

    def error(self, e):
        self.ev("response.failed", response=dict(self.response("failed"), error=dict(code=e.code or e.kind, message=str(e))))

    def body(self, chs, u):
        c = chs[0]
        self.items = ([self.item("reasoning", c.reasoning)] if c.reasoning else []) + ([self.item("message", c.text)] if c.text else [])
        self.items += [self.item("tool", call=t) for t in c.calls]
        return self.response("completed", u, c.finish)
