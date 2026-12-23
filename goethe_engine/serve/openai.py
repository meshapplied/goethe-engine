"""The OpenAI request surface: its fields, sampling and tool options, and the chat and completion writer (ChatOut)."""
import json
import time
import uuid

from ..core.errors import EngineError
from ..text.tokenizer import Turn, calls, kinds


MAX_BODY = 8 << 20
UNSUPPORTED = ("functions", "function_call", "suffix", "best_of", "echo")
CHAT_ONLY = ("tools", "tool_choice", "parallel_tool_calls", "reasoning_effort")
# The body fields each route reads; any other non-null field is refused (unsupported_parameter), never silently ignored.
FIELDS = {"generate": ("model", "messages", "prompt", "stream", "stream_options", "user", "max_tokens", "max_completion_tokens", "temperature",
                       "top_p", "top_k", "seed", "n", "stop", "frequency_penalty", "presence_penalty", "response_format", "min_p",
                       "repetition_penalty", "logit_bias", "logprobs", "top_logprobs", "prompt_logprobs", "allowed_token_ids", "min_tokens", "priority",
                       "include_stop_str_in_output") +
                      UNSUPPORTED + CHAT_ONLY,
          "embed": ("model", "input", "encoding_format", "user", "normalize", "dimensions", "truncation")}


def known_fields(body, task):
    k = next((k for k, v in body.items() if v is not None and k not in FIELDS[task]), None)
    if k is not None:
        raise ApiError(400, f"{k} is not a parameter of this endpoint", code="unsupported_parameter", param=k)


class ApiError(Exception):
    """An HTTP error in the one shape every engine front door uses: {"error": {type, code (spec/errors.json), param, message}}."""

    def __init__(self, status, msg, kind="invalid_request_error", code=None, param=None):
        super().__init__(msg)
        self.status, self.kind, self.code, self.param = status, kind, code, param

    def body(self):
        return {"error": {"message": str(self), "type": self.kind, "param": self.param, "code": self.code}}


class Choice:
    """One output sequence: its turn's parts, stop strings on its content, the first tool call only when one_call, forced calls."""

    def __init__(self, tok, stops, fmt=None, one_call=False, prompt=(), keep_stop=False, min_tokens=0, forced=False):
        self.keep_stop, self.min_tokens = keep_stop, min_tokens   # include_stop_str_in_output: the stop string ends the content with it;
        # no stop string is looked for before min_tokens tokens (vLLM's rule)
        self.turn, self.stops, self.one_call, self.held, self.text, self.reasoning = Turn(tok, fmt, prompt), stops, one_call, "", "", ""
        self.forced = forced   # the content is forced calls (forced_calls): held whole, then read as calls
        self.calls, self.stopped, self.finish, self.ntok = [], False, None, 0
        self.lp, self.lp_sent, self.lp_off = [], 0, 0   # (token, (log-probability, top)) per token; how many a stream sent; text offset

    def feed(self, ids, final=False, lps=None):
        """The parts safe to send now; a completed stop string ends the content before it."""
        if self.stopped:
            return []
        self.ntok += len(ids)
        self.lp += zip(ids, lps or ())
        out, parts = [], list(self.turn.feed(ids, final))
        if self.forced:
            self.held += "".join(v for k, v in parts if k == "content")
            parts = [(k, v) for k, v in parts if k != "content"] + [("tool", c) for c in (final and calls(self.held, "parameters")) or ()]
            self.held = "" if any(k == "tool" for k, _ in parts) else self.held
        for k, v in parts:
            if k == "content":
                self.held += v
            elif k == "reasoning":
                self.reasoning += v
                out.append((k, v))
            elif not (self.one_call and self.calls):
                self.calls.append(dict(id="call_" + uuid.uuid4().hex[:24], type="function", function=v))
                out.append((k, dict(index=len(self.calls) - 1, **self.calls[-1])))
        cut = min(((i, len(s)) for s in self.stops if (i := self.held.find(s)) >= 0), default=None) if self.ntok >= self.min_tokens else None
        if cut:
            text, self.held, self.stopped, self.finish = self.held[:cut[0] + cut[1] * self.keep_stop], "", True, "stop"
        else:
            keep = 0 if final else len(self.held) if self.forced else max((len(s) - 1 for s in self.stops), default=0)
            text, self.held = self.held[:len(self.held) - keep], self.held[len(self.held) - keep:]
        if text:
            self.text += text
            out.append(("content", text))
        return out

    def unsent(self):
        """The logprobs a stream has not sent yet."""
        out, self.lp_sent = self.lp[self.lp_sent:], len(self.lp)
        return out


def message(m):
    """An OpenAI chat message as a template takes it: text content, tool call arguments parsed from their JSON string."""
    bad = lambda why: ApiError(400, why, code="invalid_parameter", param="messages")
    if not isinstance(m, dict) or not isinstance(m.get("role"), str):
        raise bad("each message needs a role")
    c = m.get("content")
    if isinstance(c, list):
        c = _text(c, ("text",))
    if not isinstance(c, str) and c is not None:
        raise bad("message content must be text")
    out = dict(role=m["role"], content=c or "", **{k: m[k] for k in ("name", "tool_call_id", "reasoning_content") if isinstance(m.get(k), str)})
    calls = m.get("tool_calls") or []
    if not isinstance(calls, list):
        raise bad("tool_calls must be a list")
    for tc in calls:
        f = tc.get("function") if isinstance(tc, dict) else None
        a = f.get("arguments") if isinstance(f, dict) else None
        try:
            a = json.loads(a) if isinstance(a, str) and a.strip() else a or {}
        except ValueError:
            raise bad("a tool call's arguments are not JSON")
        if not (isinstance(f, dict) and isinstance(f.get("name"), str) and isinstance(a, dict)):
            raise bad("a tool call needs function.name and object arguments")
        out.setdefault("tool_calls", []).append(dict(id=tc.get("id"), type="function", function=dict(name=f["name"], arguments=a)))
    return out


def chat_options(body, tok):
    """Template arguments of a chat request; tools the model may choose are refused when the engine cannot read its calls back (a
    forced call is read from the grammar's JSON, forced_calls)."""
    tools, choice = body.get("tools"), body.get("tool_choice")
    if tools is not None and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
        raise ApiError(400, "tools must be a list of tool objects", code="invalid_parameter", param="tools")
    names = [(t.get("function") or {}).get("name") if isinstance(t.get("function"), dict) else None for t in tools or []]
    named = isinstance(choice, dict) and choice.get("type") == "function" and isinstance(choice.get("function"), dict)
    if choice not in (None, "auto", "none") and not ((choice == "required" or named and choice["function"].get("name") in names) and names
                                                     and all(isinstance(n, str) for n in names)):
        raise ApiError(400, "tool_choice is auto, none, required or {type: function, function: {name}} naming one of the tools, each "
                       "tool a function with a name", code="invalid_parameter", param="tool_choice")
    if tools and choice in (None, "auto") and "tool" not in kinds(tok.turn):
        raise ApiError(400, "tools are not supported: the engine cannot read this model's tool calls", code="unsupported_parameter", param="tools")
    kw = dict(tools=tools if tools and choice != "none" else None)
    if body.get("reasoning_effort") is not None:
        kw["reasoning_effort"] = body["reasoning_effort"]
    return kw


def parse_stop(v):
    if v is None:
        return ()
    v = [v] if isinstance(v, str) else v
    if not isinstance(v, list) or len(v) > 4 or not all(isinstance(s, str) and s for s in v):
        raise ApiError(400, "stop must be a non-empty string or up to 4 of them", code="invalid_parameter", param="stop")
    return tuple(v)


def response_format(rf):
    """The structured parameter of OpenAI's response_format (None for text)."""
    t = rf.get("type") if isinstance(rf, dict) else None
    if rf is None or t == "text":
        return None
    js = rf.get("json_schema") if t == "json_schema" else dict(schema={"type": "object"})
    schema = js.get("schema") if isinstance(js, dict) else None
    if t not in ("json_object", "json_schema") or not isinstance(schema, dict):
        raise ApiError(400, "response_format is text, json_object or json_schema with json_schema.schema an object", code="invalid_parameter",
                       param="response_format")
    return dict(kind="json_schema", spec=json.dumps(schema))


def forced_calls(body):
    """The structured parameter of a forced tool call (tool_choice required or a named function, checked by chat_options): JSON
    {name, parameters} per call, a list for required (one item without parallel calls), read back by tokenizer.calls; else None."""
    choice = body.get("tool_choice")
    if choice in (None, "auto", "none"):
        return None
    fs = [t["function"] for t in body.get("tools") or [] if isinstance(t, dict) and isinstance(t.get("function"), dict)]
    one = lambda f: {"type": "object", "properties": {"name": {"const": f["name"]}, "parameters": f.get("parameters") or {"type": "object"}},
                     "required": ["name", "parameters"], "additionalProperties": False}
    if choice != "required":
        return dict(kind="json_schema", spec=json.dumps(one(next(f for f in fs if f["name"] == choice["function"]["name"]))))
    s = dict(type="array", minItems=1, items={"anyOf": [one(f) for f in fs]}, **({"maxItems": 1} if body.get("parallel_tool_calls") is False else {}))
    return dict(kind="json_schema", spec=json.dumps(s))


def sampling(body, srv, chat=False):
    known_fields(body, "generate")
    for k in UNSUPPORTED:
        if body.get(k) not in (None, False):
            raise ApiError(400, f"{k} is not supported", code="unsupported_parameter", param=k)
    if body.get("include_stop_str_in_output") not in (None, True, False):
        raise ApiError(400, "include_stop_str_in_output is a boolean", code="invalid_parameter", param="include_stop_str_in_output")
    if body.get("prompt_logprobs") is not None and body.get("stream"):
        raise ApiError(400, "prompt_logprobs is not streamed: send it without stream", code="unsupported_parameter", param="prompt_logprobs")
    structured, forced = response_format(body.get("response_format")), chat and forced_calls(body)
    if structured and forced:
        raise ApiError(400, "response_format and a forced tool_choice both constrain the output: send one", code="invalid_parameter",
                       param="tool_choice")
    structured = structured or forced or None
    lp, top = body.get("logprobs"), body.get("top_logprobs")   # chat: a boolean and the top count; completions: the top count
    if chat:
        if lp not in (None, True, False):
            raise ApiError(400, "logprobs is a boolean (top_logprobs: how many top tokens)", code="invalid_parameter", param="logprobs")
        if top is not None and not (lp is True and isinstance(top, int) and not isinstance(top, bool) and 0 <= top <= 20):
            raise ApiError(400, "top_logprobs is 0 .. 20 with logprobs true", code="invalid_parameter", param="top_logprobs")
        lp = (top or 0) if lp else None
    elif top is not None:
        raise ApiError(400, "top_logprobs is a chat parameter (completions: logprobs is the top count)", code="unsupported_parameter",
                       param="top_logprobs")
    mt = body.get("max_completion_tokens", body.get("max_tokens"))
    req = dict(temperature=body.get("temperature", 1.0), top_p=body.get("top_p"), top_k=body.get("top_k"), seed=body.get("seed"),
               max_tokens=srv.ctx if mt is None else mt, n=body.get("n"), logprobs=lp,
               structured=structured, **{k: body.get(k) for k in ("min_p", "repetition_penalty", "presence_penalty", "frequency_penalty", "logit_bias",
                                                           "prompt_logprobs", "allowed_token_ids", "min_tokens", "priority")})
    from ..core.sampling import from_request
    try:
        req = checked("generate", req, srv)
        if "structured" in req:
            srv.grammar()
        return from_request(req)
    except EngineError as e:   # the pack's refusal of a grammar names the field the client sent
        raise ApiError(400, str(e), code=e.code, param="response_format" if e.param == "structured" else e.param)


def checked(task, req, srv):
    """params.check against the served pack's bucket (the one mechanism of api.Model), as an HTTP 400 with the error code."""
    from ..core import params
    try:
        return params.check(task, req, getattr(getattr(srv.engine, "be", None) or getattr(srv.engine, "backend", None), "bucket", None))
    except EngineError as e:
        raise ApiError(400, str(e), code=e.code, param=e.param)


def converted(conv, body):
    """conv(body): a request of the wrong shape is refused with a 400, as _prompt refuses a chat one."""
    try:
        return conv(body)
    except (KeyError, AttributeError, TypeError) as e:
        raise ApiError(400, f"bad request: {e}", code="invalid_request")


MEDIA_PARTS = ("image_url", "input_image", "image", "input_audio", "audio_url", "video_url", "file", "input_file", "document")   # parts no
# chat model here reads yet: refused, never dropped


def _text(c, kinds=("text", "input_text", "output_text"), param="messages"):
    """The text of a content value: a string, or the text parts of a list of parts; a media part is refused, never dropped."""
    if isinstance(c, str) or c is None:
        return c or ""
    for p in c:
        if isinstance(p, dict) and p.get("type") in MEDIA_PARTS:
            raise ApiError(400, f"a {p['type']} content part: this model reads text only", code="unsupported_parameter", param=param)
    return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in kinds)


def _call(cid, name, args):
    return dict(id=cid, type="function", function=dict(name=name, arguments=args if isinstance(args, str) else json.dumps(args or {})))


def _common(b, max_key):
    """The sampling fields both front doors share, under their chat names; the rest of what harnesses send (metadata, thinking, store...)
    is not a generation parameter and is dropped."""
    out = {k: b[k] for k in ("temperature", "top_p", "top_k", "stream", "parallel_tool_calls") if b.get(k) is not None}
    if b.get(max_key) is not None:
        out["max_tokens"] = b[max_key]
    if b.get("n") not in (None, 1):
        raise ApiError(400, "n must be 1 on this endpoint", code="unsupported_parameter", param="n")
    return out


class ChatOut:
    """The OpenAI chat and text completion shapes, streamed (chunks, then [DONE]) or whole."""

    def __init__(self, h, body, chat, plen):
        self.h, self.chat = h, chat
        self.usage_on = bool((body.get("stream_options") or {}).get("include_usage"))
        self.cid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        self.obj = "text_completion" if not chat else "chat.completion.chunk" if body.get("stream") else "chat.completion"
        self.lp_on = body.get("logprobs") not in (None, False) or h.srv.rl   # rl mode: always
        self.policy = None   # rl mode: the policy the request ran on, once a choice finished

    def mk(self, ch, receipt=False, **kw):
        r = self.h.srv.receipt_of(self.policy)
        fp = dict(system_fingerprint="fp_" + r["id"][5:]) if r else {}   # fp_<receipt id>: the id the receipt is served under
        return dict(id=self.cid, object=self.obj, created=int(time.time()), model=self.h.srv.name, choices=ch, **fp, **kw,
                    **(dict(x_goethe_receipt=r) if receipt else {}))

    def delta(self, i, k, v, c=None):
        lp = {"logprobs": self.lps(c, c.unsent())} if self.lp_on and c else {}
        if not self.chat:
            return dict(index=i, text=v, finish_reason=None, **lp)
        return dict(index=i, finish_reason=None, delta={"tool_calls": [v]} if k == "tool" else {"reasoning_content" if k == "reasoning" else "content": v},
                    **lp)

    def lps(self, c, got):
        """OpenAI's logprobs of (token, (log-probability, top)) entries: chat content items, or the completions arrays (text_offset
        continues over a stream's chunks)."""
        d = self.h.srv.tok.decode
        if self.chat:
            item = lambda t, x: dict(token=d([t]), logprob=x, bytes=list(d([t]).encode()))
            return dict(content=[dict(item(t, x), top_logprobs=[item(i, y) for i, y in top]) for t, (x, top) in got])
        toks, off = [d([t]) for t, _ in got], []
        for t in toks:
            off.append(c.lp_off)
            c.lp_off += len(t)
        return dict(tokens=toks, token_logprobs=[x for _, (x, _) in got], top_logprobs=[{d([i]): y for i, y in top} for _, (_, top) in got],
                    text_offset=off)

    def start(self, n):
        if self.chat:
            for i in range(n):
                self.h._sse(self.mk([dict(index=i, delta={"role": "assistant", "content": ""}, finish_reason=None)]))

    def part(self, i, k, v, c=None):
        self.h._sse(self.mk([self.delta(i, k, v, c)]))

    def finish(self, i, c):
        self.h._sse(self.mk([dict(self.delta(i, "content", "", c), finish_reason=c.finish)], receipt=True))

    def done(self, u):
        if self.usage_on:
            self.h._sse(self.mk([], usage=u))
        self.h._sse(b"[DONE]")

    def error(self, e):
        self.h._sse(e.body())
        self.h._sse(b"[DONE]")

    def body(self, chs, u):
        def final(i, c):
            lp = {"logprobs": self.lps(c, c.lp)} if self.lp_on else {}
            if not self.chat:
                return dict(index=i, text=c.text, finish_reason=c.finish, **lp)
            msg = dict(role="assistant", content=c.text if c.text or not c.calls else None)
            msg.update({k: v for k, v in (("reasoning_content", c.reasoning), ("tool_calls", c.calls)) if v})
            return dict(index=i, finish_reason=c.finish, message=msg, **lp)
        return self.mk([final(i, c) for i, c in enumerate(chs)], usage=u, receipt=True)
