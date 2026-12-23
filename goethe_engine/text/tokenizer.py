"""Text <-> token ids for the server. ByteTokenizer needs nothing (dev, tests, the CPU reference model); HFTokenizer
wraps a Hugging Face tokenizer directory through transformers (optional dependency: pip install goethe-engine[serve])."""
import functools
import json
import os
import re
import secrets

from ..core.errors import InvalidParameter

# Turn formats, one row per model family, each read from the family's own chat template (the turn-format fixture names repo and revision):
# opening marker -> (part, closing marker; None: until the next marker), the call's arguments key, and where a call is not a JSON object
# {name, arguments key} (or a list of them) its form, a regex with groups name and args (a JSON object) or a reader of the part's text;
# marks: more markers of the family;
# text_args: the template writes a call's arguments as given, so earlier calls reach it as JSON text, not as the object serve parsed;
# writes: text the family's chat template holds (a call syntax that shares its markers with another family's).
# A vocabulary holding every marker of a row as one token, under a template holding its writes, reads its output by the first such row;
# text outside every part is content.
# A row without a tool part reads no calls: serve refuses tools for it.
_THINK = {"<think>": ("reasoning", "</think>")}
_QWEN = {"<tool_call>": ("tool", "</tool_call>")}
_DS = {"<\uff5ctool\u2581calls\u2581begin\uff5c>": ("head", None), "<\uff5ctool\u2581call\u2581begin\uff5c>": ("head", None),
       "<\uff5ctool\u2581sep\uff5c>": ("tool", None), "<\uff5ctool\u2581call\u2581end\uff5c>": ("head", None),
       "<\uff5ctool\u2581calls\u2581end\uff5c>": ("content", None)}   # type <sep> name, fenced JSON arguments: one call per sep
_DS_CALL = r"(?P<name>[^\n]+)\n```json\n(?P<args>.*)\n```"
_XML_ARG = r"\s*<parameter=([^>\n]+)>\r?\n(.*?)\r?\n</parameter>"


def xml_calls(text, whole=True, tools=None):
    """[{name, arguments}] of <function=NAME> blocks of <parameter=K> values: the text's one block (whole), else every block in it;
    None when the text is not one. A value is text where the request's tool schema (tools) types it string, else JSON when it parses
    (the template writes strings and numbers alike). O(len(text) + tools)."""
    def value(name, k, v):
        d = lambda x, key: x.get(key) if isinstance(x, dict) else None    # a malformed schema reads as none
        fs = [d(t, "function") for t in (tools if isinstance(tools, list) else ())]
        typ = next((d(d(d(f, "parameters"), "properties"), k) for f in fs if d(f, "name") == name), None)
        if d(typ, "type") in ("string", ["string"]):
            return v
        try:
            return json.loads(v)
        except ValueError:
            return v
    ms = [m for m in re.finditer(r"<function=([^>\n]+)>(.*?)</function>", text, re.S) if re.fullmatch(f"(?:{_XML_ARG})*\\s*", m[2], re.S)]
    if whole and not (len(ms) == 1 and ms[0].span() == (0, len(text))):
        return None
    return [{"name": m[1], "arguments": {k: value(m[1], k, v) for k, v in re.findall(_XML_ARG, m[2], re.S)}} for m in ms]


TURNS = (dict(parts={"<|message_model|>": ("head", None), "<|content_thinking|>": ("reasoning", "<|end_message|>"),
                     "<|content_text|>": ("content", "<|end_message|>"), "<|content_invoke_tool_json|>": ("tool", "<|end_message|>")}, args="args"),
         dict(parts={**_THINK, **_QWEN}, args="arguments", call=xml_calls, writes="<function="),   # Qwen4: XML calls
         dict(parts={**_THINK, **_QWEN}, args="arguments"),                                       # Qwen3
         dict(parts=_QWEN, args="arguments"),                                                    # Qwen2.5
         dict(parts={**_THINK, **_DS}, args="args", call=_DS_CALL, text_args=True),              # DeepSeek-R1
         dict(parts=_DS, args="args", call=_DS_CALL, text_args=True),                            # DeepSeek-V3
         dict(parts={"[TOOL_CALLS]": ("tool", None)}, args="arguments", marks=("[INST]", "[/INST]")),   # Mistral, Mixtral (v3 vocabulary)
         dict(parts={}, marks=("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")),        # Llama 3: calls are bare JSON, not read
         dict(parts={}, marks=("<start_of_turn>", "<end_of_turn>")),                              # Gemma
         dict(parts={}, marks=("<|im_start|>", "<|im_end|>")))                                    # ChatML (InternLM2): no call syntax


def kinds(fmt):
    """The part kinds a turn format reads (none without one)."""
    return {k for k, _ in (fmt or {}).get("parts", {}).values()}


def calls(text, args, form=None, tools=None):
    """[{name, arguments (a JSON string)}] of a tool part's text: by form (a reader of the text and the request's tools, or a regex
    with groups name and args), else a JSON object {name, args} or a list of them; None when it is not that (the text then stays
    content). O(len(text))."""
    try:
        if callable(form):
            js = form(text.strip(), tools=tools)
        elif form:
            m = re.fullmatch(form, text.strip(), re.S)
            js = m and [{"name": m["name"].strip(), args: json.loads(m["args"])}]
        else:
            j = json.loads(text)
            js = j if isinstance(j, list) else [j]
    except ValueError:
        return None
    ok = js and all(isinstance(j, dict) and isinstance(j.get("name"), str) and isinstance(j.get(args, {}), dict) for j in js)
    return [dict(name=j["name"], arguments=json.dumps(j.get(args, {}), ensure_ascii=False)) for j in js] if ok else None


def template_messages(messages, fmt):
    """messages with each earlier tool call's arguments in the form the turn format's template takes: JSON text where it says
    text_args, else the object serve parsed. O(calls)."""
    if not (fmt or {}).get("text_args"):
        return messages
    text = lambda c: dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"], ensure_ascii=False)))
    return [dict(m, tool_calls=[text(c) for c in m["tool_calls"]]) if m.get("tool_calls") else m for m in messages]


# One earlier tool call (and its result) every template that keeps tool history writes into the prompt; the user turn names nothing of it.
HISTORY = [dict(role="user", content="Hi."),
           dict(role="assistant", content="", tool_calls=[dict(id="call00000", type="function",   # nine alphanumerics: the strictest id a template checks
                                                               function=dict(name="lookup_city", arguments={"city": "Paris", "days": 3}))]),
           dict(role="tool", tool_call_id="call00000", content="sunny")]


def keeps_history(render, form=None):
    """True when render(HISTORY) (the prompt text) carries the earlier call: its name and its arguments, as a JSON object or as the
    row's call reader (form) reads them. A template that drops the call (one that writes it only when the turn's content is None, a
    key transformers 5 deletes) or refuses the conversation does not. O(len(text)^2) over one short fixed prompt, once per tokenizer."""
    f = HISTORY[1]["tool_calls"][0]["function"]
    try:
        text = render(HISTORY)
    except (KeyError, AttributeError, TypeError, ValueError):
        return False

    def objects():
        for i in (i for i, c in enumerate(text) if c == "{"):
            try:
                yield json.JSONDecoder().raw_decode(text, i)[0]
            except ValueError:
                pass
    read = form(text, False) if callable(form) else []
    return f["name"] in text and (f["arguments"] in objects() or f["arguments"] in [c["arguments"] for c in read])


DATA = ("user", "system", "tool")   # roles whose content is data: never read as control tokens


class ByteTokenizer:
    """Ids 0..255 are bytes; 256 is the end token."""

    vocab_size, eos_ids, turn = 257, (256,), None
    pieces = [bytes([i]) for i in range(256)] + [b""]   # each id's text, as a grammar compiler reads the vocabulary
    tool_history = False   # its template writes no tool calls

    def encode(self, text):
        return list(text.encode())

    def embed_input(self, text):
        return self.encode(text)

    def chat(self, messages, tools=None, **kw):
        if tools or kw:
            raise ValueError("the byte tokenizer has no chat template for tools or template options")
        return self.encode("".join(f"<|{m['role']}|>{m['content']}\n" for m in messages) + "<|assistant|>")

    def chat_prompt(self, messages, *, checkpoint, **kw):
        ids = self.chat(messages, **kw)
        return ids, self.last_start(messages, ids, **kw) if checkpoint else None

    def last_start(self, messages, prompt, **kw):
        """Where chat(messages)'s last message starts, else None. O(len(prompt))."""
        return len(self.chat(messages[:-1])) - len("<|assistant|>") if len(messages) > 1 else None

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


def model_stop_ids(path):
    """The stop ids the model directory declares: generation_config.json's eos_token_id, else config.json's (an int or a
    list, e.g. a chat model's end of turn next to its end of text). Empty when neither names any."""
    for name in ("generation_config.json", "config.json"):
        try:
            with open(os.path.join(path, name)) as f:
                v = json.load(f).get("eos_token_id")
        except (OSError, ValueError, AttributeError):
            continue
        ids = [v] if isinstance(v, int) else [x for x in v if isinstance(x, int)] if isinstance(v, list) else []
        if ids:
            return ids
    return []


class HFTokenizer:
    def __init__(self, path):
        from transformers import AutoTokenizer, PreTrainedTokenizerBase
        self.t = AutoTokenizer.from_pretrained(path)
        self._text_template = type(self.t).apply_chat_template is PreTrainedTokenizerBase.apply_chat_template
        e = self.t.eos_token_id
        # A generation ends on the tokenizer's eos and on every stop id the model declares.
        ids = ([] if e is None else [e]) + model_stop_ids(path)
        self.vocab_size, self.eos_ids = len(self.t), tuple(dict.fromkeys(ids))
        tid = lambda s: self.t.convert_tokens_to_ids(s)
        ok = lambda r: r.get("writes", "") in str(self.t.chat_template) and all(isinstance(tid(s), int) and tid(s) != self.t.unk_token_id
                           for s in [*r.get("marks", ()), *(x for o, (_, c) in r["parts"].items() for x in (o, c) if x)])
        self.turn = next((dict(parts={tid(o): (k, c and tid(c)) for o, (k, c) in r["parts"].items()}, args=r.get("args"), call=r.get("call"),
                               text_args=r.get("text_args", False), edges=frozenset(self.t.get_added_vocab().values())) for r in TURNS if ok(r)), None)
        self.marks = re.compile("|".join(map(re.escape, sorted(self.t.get_added_vocab(), key=len, reverse=True))) or "(?!)")
        # a request with earlier tool calls is refused (serve) where the template would drop them; this also compiles the template now
        self.tool_history = keeps_history(lambda ms: self.decode(self.chat(ms)), (self.turn or {}).get("call"))

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False)

    @functools.cached_property
    def plain(self):
        """The tokenizer without its added tokens: text encodes by the model alone, never into a control token. O(vocab), on first use."""
        from tokenizers import Tokenizer
        j = json.loads(self.t.backend_tokenizer.to_str())
        j["added_tokens"] = []
        return Tokenizer.from_str(json.dumps(j))

    def embed_input(self, text):
        """An embedding model's input: the text with the tokenizer's special tokens (cls / sep, bos / eos) as the model was trained."""
        return self.t.encode(text, add_special_tokens=True)

    def chat(self, messages, tools=None, **kw):
        return self.chat_prompt(messages, tools, checkpoint=False, **kw)[0]

    def chat_prompt(self, messages, tools=None, *, checkpoint, **kw):
        """Build the prompt and optional checkpoint, sharing the full render for the standard text template."""
        if not getattr(self.t, "chat_template", None):
            raise ValueError("the tokenizer has no chat template: use /v1/completions")
        from jinja2 import TemplateError
        ms, data, nonce = list(template_messages(messages, self.turn)), {}, secrets.token_hex(8)
        if any(m["role"] in DATA and self.marks.search(m.get("content") or "") for m in ms):
            # a control token's text in user, system or tool content: the content renders as a placeholder, then encodes as plain text
            if not hasattr(self.t, "backend_tokenizer"):
                raise ValueError("message content holds a control token's text, which this tokenizer cannot encode as plain text")
            for i, m in enumerate(ms):
                if m["role"] in DATA and m.get("content"):
                    k = f"\ue000{nonce}{i}\ue000"
                    data[k], ms[i] = m["content"], dict(m, content=k)
        reuse = checkpoint and len(ms) > 1 and not data and self._text_template and kw.keys() <= {"reasoning_effort"}
        try:
            r = self.t.apply_chat_template(ms, tools=tools, add_generation_prompt=True, tokenize=not (data or reuse), **kw)
        except TemplateError as e:
            if "reasoning_effort" in kw:   # the template refuses only that value when it renders without it
                try:
                    self.t.apply_chat_template(ms, tools=tools, add_generation_prompt=True, tokenize=False,
                                               **{k: v for k, v in kw.items() if k != "reasoning_effort"})
                except TemplateError:
                    pass
                else:
                    raise InvalidParameter(f"reasoning_effort {kw['reasoning_effort']!r} is refused by the chat template: {e}",
                                           "reasoning_effort")
            raise ValueError(f"the chat template refused the request: {e}")
        if data:
            ids = [i for s in re.split(f"(\ue000{nonce}[0-9]+\ue000)", r)   # O(len(prompt))
                   for i in (self.plain.encode(data[s], add_special_tokens=False).ids if s in data else self.encode(s))]
        elif reuse:
            ids = list(self.t(r, add_special_tokens=False, padding=False, truncation=False)["input_ids"])
        else:
            ids = list(r["input_ids"] if hasattr(r, "keys") else r)   # transformers 5 returns a mapping
        return ids, self.last_start(messages, ids, tools, whole=r if reuse else None, **kw) if checkpoint else None

    def last_start(self, messages, prompt, tools=None, *, whole=None, **kw):
        """Where prompt (chat(messages)) starts its last message, when the earlier messages render as its prefix, else None: the point a
        next turn that changes only that message (a reminder, a budget line) still shares. O(len(prompt)) text, the last message encoded."""
        from jinja2 import TemplateError
        if len(messages) < 2:
            return None
        ms = template_messages(messages, self.turn)
        try:
            head = self.t.apply_chat_template(ms[:-1], tools=tools, add_generation_prompt=False, tokenize=False, **kw)
            if whole is None:
                whole = self.t.apply_chat_template(ms, tools=tools, add_generation_prompt=True, tokenize=False, **kw)
        except TemplateError:
            return None
        tail = self.encode(whole[len(head):]) if whole.startswith(head) else []
        k = len(prompt) - len(tail)
        return k if tail and 0 < k < len(prompt) - 1 and prompt[k:] == tail else None

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=True)


class TextStream:
    """Incremental detokenizer: feed(ids) -> the new text; a trailing partial character is held back."""

    def __init__(self, tok):
        self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0

    def feed(self, new):
        self.ids += new
        old = self.tok.decode(self.ids[self.prefix:self.read])
        cur = self.tok.decode(self.ids[self.prefix:])
        if len(cur) > len(old) and not cur.endswith("\ufffd"):
            self.prefix, self.read = self.read, len(self.ids)
            return cur[len(old):]
        return ""

    def flush(self):
        old = self.tok.decode(self.ids[self.prefix:self.read])
        cur = self.tok.decode(self.ids[self.prefix:])
        self.prefix = self.read = len(self.ids)
        return cur[len(old):]


class Turn:
    """Turn ids as (reasoning | content, text) pieces and whole (tool, call) parts; a call that does not parse stays content. O(1) per id,
    and at the start O(the prompt's ids after its last added token)."""

    def __init__(self, tok, fmt=None, prompt=()):
        f = fmt or {}
        self.tok, self.parts, self.args, self.form, self.tools = tok, f.get("parts", {}), f.get("args"), f.get("call"), f.get("tools")
        self._open(None, None)
        if self.parts:
            edges = f.get("edges", ())
            for t in reversed(prompt):   # a prompt that ends inside a closed part starts the turn there
                if t in self.parts:
                    if self.parts[t][1] is not None:
                        self._open(*self.parts[t])
                    break
                if t in edges:   # a closing marker or role header ends the search
                    break

    def _open(self, kind, close):
        self.kind, self.close, self.ts, self.call = kind, close, TextStream(self.tok), ""

    def feed(self, ids, final=False):
        out = []
        for t in ids:
            if t in self.parts or (t == self.close and t is not None):
                self._end(out)
                self._open(*self.parts.get(t, (None, None)))
            else:
                self._put(out, self.ts.feed([t]))
        if final:
            self._end(out)
        return [p for p in out if p[1]]

    def _put(self, out, s):
        if self.kind == "tool":
            self.call += s
        elif self.kind != "head":
            out.append((self.kind or "content", s))

    def _end(self, out):
        self._put(out, self.ts.flush())
        if self.kind == "tool":
            cs = calls(self.call, self.args, self.form, self.tools)
            out += [("tool", c) for c in cs] if cs else [("content", self.call)]
        self._open(None, None)
