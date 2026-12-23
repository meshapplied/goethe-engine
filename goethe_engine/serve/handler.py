"""goethe-engine serve: the OpenAI-compatible upstream goethed proxies to (stdlib http.server, one engine thread).

Routes: POST /v1/chat/completions, POST /v1/completions, POST /v1/messages (Anthropic) and /v1/messages/count_tokens, POST /v1/responses
(OpenAI Responses, stateless) (JSON or SSE) for a text model; the last two are chat requests in another shape, translated at this door; POST /v1/embeddings for an embedding model;
POST /v1/audio/transcriptions for an encoder-decoder (JSON {frames: [[f32] * F] * T, prompt: decoder ids, max_tokens}: the features the
model's encoder takes; greedy unless its pack check proved sampled transcription: then temperature and seed too); GET /v1/models, GET /health;
POST /tokenize and /detokenize (a text model's ids); GET /metrics (Prometheus text).
Requests from many handler threads join one Engine; the engine thread steps it (continuous batching) and fans the
token deltas out to per-request queues. Localhost by default."""
import base64
import hmac
import json
import os
import queue
import sys
import time
import uuid
from dataclasses import replace
from http.server import BaseHTTPRequestHandler

from ..pack import manifest as PM
from ..core.errors import DeviceFault, EngineError
from ..text.tokenizer import Turn
from . import anthropic as SA
from . import openai as SO
from . import responses as SR
from . import server as SS


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Writes are buffered and sent at each flush, without Nagle: a stream's opening (status, headers, first events) leaves with its first
    # token in one segment, so a relay that holds a small segment until the previous one is acknowledged (an ssh tunnel) costs no round
    # trip, and a kept-alive connection no delayed-ACK stall (40 ms per streamed request on loopback, measured).
    wbufsize, disable_nagle_algorithm, hold, srv = 1 << 16, True, False, None
    timeout = 60   # seconds a socket read or write may block: a silent or stalled client cannot hold a thread forever

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass   # the client went away: between requests on a kept-alive connection, or before the last flush

    def log_message(self, *a):
        pass

    def handle_one_request(self):
        self.command, self.status, self.tokens, self.rid, t0 = None, None, None, None, time.monotonic()
        try:
            super().handle_one_request()
        finally:
            if self.command:   # one line per request answered or dropped: status - when the client left before one went out
                print(f"access {self.command} {getattr(self, 'path', '').split('?')[0]} status={self.status or '-'} tokens={'-' if self.tokens is None else self.tokens} "
                      f"ms={(time.monotonic() - t0) * 1000:.0f} id={self.rid}", file=sys.stderr, flush=True)

    def parse_request(self):
        ok = super().parse_request()
        got = self.headers.get("X-Request-Id") if ok else None
        self.rid = got if got and SS.RID.fullmatch(got) else uuid.uuid4().hex   # echoed on every answer, errors included
        return ok

    def send_response(self, code, message=None):
        self.status = code
        super().send_response(code, message)

    def end_headers(self):
        self.send_header("X-Request-Id", self.rid or uuid.uuid4().hex)
        super().end_headers()

    # --- plumbing
    def _json(self, status, obj):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _error(self, e):
        self._json(e.status, e.body())

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _sse(self, obj, event=None):
        raw = (f"event: {event}\n".encode() if event else b"") + b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
        if not self.hold:
            self.wfile.flush()

    def _authed(self):
        k = self.srv.key
        if not k:
            return True
        got = self.headers.get("Authorization", "")
        return hmac.compare_digest(got.encode(), f"Bearer {k}".encode())

    def do_GET(self):
        s, path = self.srv, self.path.split("?")[0]
        if path == "/health":
            return self._json(503, {"status": "dead", "error": s.dead}) if s.dead else self._json(200, {"status": "ok"})
        if not self._authed():
            return self._error(SO.ApiError(401, "invalid api key", "authentication_error"))
        if path == "/metrics":
            try:
                raw = s.metrics_text().encode()
            except SO.ApiError as e:
                return self._error(e)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            return self.wfile.write(raw)
        if path == "/v1/models":
            return self._json(200, {"object": "list", "data": [dict(id=s.name, object="model", created=s.created,
                                                                    owned_by="goethe-engine", max_model_len=s.ctx,
                                                                    kind=SS.KIND_WORD["embedding" if s.embedding else "media" if s.media else "encoder-decoder" if s.seq2seq else "decoder"])]})
        if path.startswith("/v1/receipts/") and (r := next((r for r in [s.receipt, *s.old] if r and r["id"] == path[13:]), None)):
            return self._json(200, r)
        self._error(SO.ApiError(404, f"no route {path}", "not_found_error"))

    def do_POST(self):
        with self.srv.lock:
            self.srv.active += 1
        try:
            self._post()
            self.wfile.flush()   # the answer is out before a draining shutdown counts it done
        finally:
            with self.srv.lock:
                self.srv.active -= 1

    def _post(self):
        path = self.path.split("?")[0]
        try:
            n = int(c) if (c := self.headers.get("Content-Length") or "0").isascii() and c.isdigit() else -1
            if not 0 <= n <= SO.MAX_BODY:
                self.close_connection = True     # the body stays unread: the connection cannot carry another request
                raise SO.ApiError(413, "body too large", code="invalid_request") if n > SO.MAX_BODY else SO.ApiError(400, "Content-Length must be a byte count",
                                                                                                    code="invalid_request")
            raw = self.rfile.read(n)             # read before any refusal, else a kept-alive connection parses it as the next request
            if not self._authed():
                raise SO.ApiError(401, "invalid api key", "authentication_error")
            if path == "/v1/rl/weights" and self.srv.rl:   # the one admin route: there is none unless the mode is on
                return self._weights(raw)
            if path not in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/audio/transcriptions", "/v1/messages",
                            "/v1/messages/count_tokens", "/v1/responses", "/tokenize", "/detokenize"):
                raise SO.ApiError(404, f"no route {path}", "not_found_error")
            kind = "embedding" if self.srv.embedding else "encoder-decoder" if self.srv.seq2seq else "media" if self.srv.media else "decoder"
            want = {"/v1/embeddings": ("embedding",), "/v1/audio/transcriptions": ("encoder-decoder", "media")}.get(path, ("decoder",))
            if kind not in want:
                word = SS.KIND_WORD[kind]
                raise SO.ApiError(400, f"{path}: this model is {'an' if word[0] in 'ae' else 'a'} {word} model, not "
                                    f"{' or '.join(('an ' if SS.KIND_WORD[w][0] in 'ae' else 'a ') + SS.KIND_WORD[w] for w in dict.fromkeys(want))} model",
                               code="unsupported_task")
            if self.srv.media:
                return self._transcribe_media(raw)
            try:
                body = json.loads(raw)
            except (ValueError, RecursionError):
                raise SO.ApiError(400, "body is not JSON", code="invalid_request")
            if not isinstance(body, dict):
                raise SO.ApiError(400, "body must be an object", code="invalid_request")
            if self.srv.dead:
                raise SO.ApiError(503, f"engine stopped: {self.srv.dead}", "server_error", code="device_fault")
            if self.srv.embedding:
                return self._embeddings(body)
            if self.srv.seq2seq:
                return self._transcribe(body)
            if path.endswith("tokenize"):
                return self._tokenize(body, path == "/tokenize")
            if path.startswith("/v1/messages"):
                return self._messages(body)
            if path == "/v1/responses":
                return self._responses(body)
            self._complete(body, path.endswith("chat/completions"))
        except SO.ApiError as e:
            self._error(e)
        except DeviceFault as e:   # embedding / media runners call the device on this thread: the handle is poisoned, stop serving
            self.srv.fault(e)
            self._error(SO.ApiError(503, f"engine stopped: {self.srv.dead}", "server_error", code="device_fault"))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception as e:   # this request's own failure (its tokenizer, its media): it alone gets a 500, the server serves on
            if self.status is None:
                self._error(SO.ApiError(500, f"{type(e).__name__}: {e}", "server_error"))
            else:   # an answer is under way: only closing the connection ends it
                self.close_connection = True

    def _weights(self, raw):
        """POST /v1/rl/weights {"weights": path | [paths]}: swap the model's weights in place once the requests queued before it finished;
        {"policy": {version, sha256}, "receipt": id}. The paths are the server's own files (a trainer shares a disk with it)."""
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise SO.ApiError(400, "body is not JSON", code="invalid_request")
        w = body.get("weights") if isinstance(body, dict) else None
        w = [w] if isinstance(w, str) else w
        if not (isinstance(w, list) and w and all(isinstance(x, str) for x in w)):
            raise SO.ApiError(400, "weights is a file path or a list of them", code="invalid_parameter", param="weights")
        d = self.srv.weights_dir
        if d is None:
            raise SO.ApiError(400, "no weights directory: serve --rl-weights-dir DIR names the one the server reads", code="refused", param="weights")
        w = [os.path.realpath(os.path.join(d, x)) for x in w]   # relative to it, or absolute inside it; links resolved
        if any(os.path.commonpath([d, x]) != d for x in w):
            raise SO.ApiError(400, "weights must be files inside --rl-weights-dir", code="refused", param="weights")
        try:
            policy, r = self.srv.update(w)
        except DeviceFault:
            raise   # the engine stopped: 503 (_post)
        except EngineError as e:
            raise SO.ApiError(400, str(e), code=e.code, param=e.param)
        self._json(200, dict(policy=policy, receipt=r["id"]))

    # --- embeddings
    def _embeddings(self, body):
        s, inp = self.srv, body.get("input")
        if body.get("encoding_format", "float") not in ("float", "base64"):
            raise SO.ApiError(400, "encoding_format must be float or base64", code="invalid_parameter", param="encoding_format")
        if isinstance(inp, str) or (isinstance(inp, list) and inp and all(isinstance(t, int) for t in inp)):
            inp = [inp]
        if not isinstance(inp, list) or not inp or not all(isinstance(x, str) or (isinstance(x, list) and x and all(
                isinstance(t, int) for t in x)) for x in inp):
            raise SO.ApiError(400, "input must be a string, a list of strings, a list of token ids or a list of such lists", code="invalid_parameter",
                           param="input")
        SO.known_fields(body, "embed")
        items = [s.tok.embed_input(x) if isinstance(x, str) else x for x in inp]
        r = SO.checked("embed", dict(normalize=body.get("normalize", True) is not False, dimensions=body.get("dimensions"),
                                  truncation=body.get("truncation")), s)
        if r.get("truncation") == "right":       # as api.Model.embed: cut each input to the longest the pack embeds
            be = getattr(s.engine, "be", None) or getattr(s.engine, "backend", None)
            items = [list(t)[:min(be.max_len, be.max_cols)] for t in items]
        try:
            res = s.engine.submit(items, norm=r["normalize"] and "dimensions" not in r).get(timeout=s.request_timeout)
        except PM.PackError as e:
            raise SO.ApiError(400, str(e), code=e.code)
        except queue.Empty:
            raise SO.ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
        if isinstance(res, DeviceFault):
            raise res
        if isinstance(res, BaseException):
            raise SO.ApiError(500, f"{type(res).__name__}: {res}", "server_error")
        if "dimensions" in r:
            from ..models.embed import normalize
            res = res[:, :r["dimensions"]]
            res = normalize(res) if r["normalize"] else res
        rows = []
        for i, r in enumerate(res):
            e = base64.b64encode(r.astype("<f4").tobytes()).decode() if body.get("encoding_format") == "base64" else r.tolist()
            rows.append(dict(object="embedding", index=i, embedding=e))
        n = self.tokens = sum(len(t) for t in items)
        self._json(200, dict(object="list", data=rows, model=s.name, usage=dict(prompt_tokens=n, total_tokens=n)))

    # --- transcriptions (media model): OpenAI multipart
    def _transcribe_media(self, raw):
        """POST /v1/audio/transcriptions, multipart/form-data: file (WAV in the core path; other containers through ffmpeg when it is on
        PATH), model, prompt (the instruction: only when the pack declares it), response_format json | text, temperature 0 only,
        language (only when declared). The prompt is the text model's chat template over the media marker and the instruction."""
        import email.parser
        s = self.srv
        ct = self.headers.get("Content-Type", "")
        if not ct.startswith("multipart/form-data"):
            raise SO.ApiError(400, "body must be multipart/form-data (file, model, ...)", code="invalid_request")
        msg = email.parser.BytesParser().parsebytes(b"Content-Type: " + ct.encode() + b"\r\n\r\n" + raw)
        if not msg.is_multipart():
            raise SO.ApiError(400, "multipart body without parts", code="invalid_request")
        fields, upload = {}, None
        for part in msg.get_payload():
            name = part.get_param("name", header="content-disposition")
            if name == "file":
                upload = part.get_payload(decode=True)
            elif name:
                fields[name] = (part.get_payload(decode=True) or b"").decode("utf-8", "replace")
        if not upload:
            raise SO.ApiError(400, "file is required", code="invalid_parameter", param="file")
        for k in fields:
            if k not in ("model", "prompt", "response_format", "temperature", "language"):
                raise SO.ApiError(400, f"{k} is not supported", code="unsupported_parameter", param=k)
        if fields.get("temperature") not in (None, "", "0", "0.0"):
            raise SO.ApiError(400, "temperature: transcription is greedy (temperature 0 only)", code="unsupported_parameter", param="temperature")
        fmt = fields.get("response_format", "json")
        if fmt not in ("json", "text"):
            raise SO.ApiError(400, "response_format must be json or text", code="invalid_parameter", param="response_format")
        bucket = s.engine.be.bucket
        req = {k: fields[k] for k in ("language",) if fields.get(k)}
        if fields.get("prompt"):
            req["instruction"] = fields["prompt"]
        r = SO.checked("transcribe", req, s)
        instr = r.get("instruction", (bucket.get("io") or {}).get("instruction", s.instruction or ""))
        pcm = decode_audio(upload, s.engine.be.rate)
        max_new = (bucket.get("io") or {}).get("max_new_tokens") or max(1, bucket["maxctx"] // 4)
        try:
            with s.lock:
                prompt = s.engine.text.render(s.engine.be.marker + instr)
                ids = s.engine.transcribe([pcm], prompt, max_new)
                text = s.engine.text.detokenize(ids)
                usage = dict(input_tokens=s.engine.last_input, output_tokens=len(ids), total_tokens=s.engine.last_input + len(ids))
        except PM.PackError as e:
            raise SO.ApiError(400, str(e), code=e.code)
        if fmt == "text":
            b = text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("X-Usage", json.dumps(usage))          # a text reply carries its usage in a header
            self.end_headers()
            self.wfile.write(b)
            return
        self._json(200, dict(text=text, usage=usage))

    # --- transcriptions (encoder-decoder)
    def _transcribe(self, body):
        import numpy as np
        s = self.srv
        try:
            frames = np.asarray(body.get("frames"), dtype=np.float32)
            prompt = body.get("prompt")
            if not (isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt)):
                raise ValueError("prompt must be the decoder's start token ids")
            params = SO.sampling(dict({k: v for k, v in body.items() if k != "frames"}, temperature=body.get("temperature", 0)), s)
            rid, q = s.submit(prompt, params, frames=frames)
        except (ValueError, TypeError, RuntimeError) as e:
            raise SO.ApiError(400, str(e), code=getattr(e, "code", "invalid_request"), param=getattr(e, "param", None))
        deadline = None if s.request_timeout is None else time.monotonic() + s.request_timeout
        ids = []
        try:
            while True:
                wait = None
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise SO.ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
                    wait = rem
                try:
                    o = q.get(timeout=wait)
                except queue.Empty:
                    raise SO.ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
                if o is None:
                    raise SO.ApiError(503, f"engine stopped: {s.dead}", "server_error", code="device_fault")
                ids += o.token_ids
                if o.finished:
                    break
        except BaseException:
            s.cancel(rid)
            raise
        finally:
            s.release(rid)
        self._json(200, dict(text=s.tok.decode(ids), tokens=ids))

    # --- completions
    def _prompt(self, body, chat):
        """(prompt ids, checkpoint: where a chat prompt's last message starts when the client may replace it next turn, else None)."""
        tok = self.srv.tok
        try:
            if chat:
                ms = body.get("messages")
                if not isinstance(ms, list) or not ms:
                    raise SO.ApiError(400, "messages must be a non-empty list", code="invalid_parameter", param="messages")
                ms = [SO.message(m) for m in ms]
                if not tok.tool_history and any(m.get("tool_calls") for m in ms):
                    raise SO.ApiError(400, "earlier tool calls are not supported: this model's chat template leaves them out of the prompt",
                                   code="unsupported_parameter", param="messages")
                kw = SO.chat_options(body, tok)
                return tok.chat_prompt(ms, checkpoint=ms[-1]["role"] != "tool", **kw)   # a tool result stays in the next turn
            k = next((k for k in SO.CHAT_ONLY if body.get(k) is not None), None)
            if k:
                raise SO.ApiError(400, f"{k} is a chat parameter: use /v1/chat/completions", code="unsupported_parameter", param=k)
            p = body.get("prompt")
            if isinstance(p, list) and len(p) == 1 and isinstance(p[0], str):
                p = p[0]
            if isinstance(p, str):
                return tok.encode(p), None
            if isinstance(p, list) and p and all(isinstance(t, int) and not isinstance(t, bool) for t in p):
                if not all(0 <= t < tok.vocab_size for t in p):
                    raise SO.ApiError(400, f"prompt token ids are 0 .. {tok.vocab_size - 1}", code="invalid_parameter", param="prompt")
                return p, None
        except (KeyError, AttributeError, TypeError) as e:
            raise SO.ApiError(400, f"bad request: {e}", code="invalid_request")
        except ValueError as e:
            raise SO.ApiError(400, str(e), code="invalid_parameter", param=getattr(e, "param", None) or ("messages" if chat else "prompt"))
        raise SO.ApiError(400, "prompt must be a string, a one-element list of one, or a list of token ids", code="invalid_parameter", param="prompt")

    def _complete(self, body, chat, fmt=None):
        s = self.srv
        prompt, mark = self._prompt(body, chat)
        params, stops = replace(SO.sampling(body, s, chat), checkpoint=mark), SO.parse_stop(body.get("stop"))
        if params.grammar and chat and s.tok.turn and (t := Turn(s.tok, s.tok.turn, prompt)).kind is not None:
            params = replace(params, grammar_after=t.close)   # the prompt opened a reasoning block: the output is constrained after it
        stream = bool(body.get("stream"))
        deadline = None if s.request_timeout is None else time.monotonic() + s.request_timeout
        rid, q = s.submit(prompt, params)
        last = time.perf_counter()
        w = (fmt or SO.ChatOut)(self, body, chat, len(prompt))
        chs, closed, engine_done, plp, cached, started = {}, set(), set(), None, None, False
        try:
            while len(closed) < params.n:
                wait = 1.0
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise SO.ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
                    wait = min(wait, rem)
                try:
                    o = q.get(timeout=wait)
                except queue.Empty:
                    if s.dead and not s.thread.is_alive():   # dead with a live loop: draining, this request still finishes
                        o = None
                    elif deadline is not None and time.monotonic() >= deadline:
                        raise SO.ApiError(504, f"request timed out after {s.request_timeout:g}s", "server_error", code="timeout")
                    else:
                        o = False
                if o is None:
                    raise SO.ApiError(503, f"engine stopped: {s.dead}", "server_error", code="device_fault")
                if o is False:
                    if stream and not started:
                        self._sse_start()
                        self.hold = True
                        w.start(params.n)
                        self.hold = False
                        started = True
                    if started:
                        self.wfile.flush()
                    continue
                if o.finished and o.finish_reason == "error":
                    raise SO.ApiError(500, o.error or "engine error", "server_error")
                if stream and not started:
                    self._sse_start()
                    self.hold = True    # the opening leaves with the first token, or alone after a second without one
                    w.start(params.n)
                    self.hold = False
                    started = True
                if o.finished:
                    engine_done.add(o.index)
                    w.policy = o.stats.get("policy")
                    if o.index == 0:
                        cached = o.stats.get("cached_tokens")
                plp = o.prompt_logprobs or plp
                if o.token_ids:   # serve's latencies: the request's first token, then each later one (a delta's gap shared by its tokens)
                    now, k = time.perf_counter(), len(o.token_ids)
                    for v in [(now - last) / k] * k if chs else [now - last]:
                        s.observe("inter_token_latency_seconds" if chs else "time_to_first_token_seconds", v)
                    last = now
                if o.index in closed:
                    continue
                if (c := chs.get(o.index)) is None:
                    c = chs[o.index] = SO.Choice(s.tok, stops, dict(s.tok.turn, tools=body.get("tools")) if chat and s.tok.turn else None,
                                              body.get("parallel_tool_calls") is False, prompt, body.get("include_stop_str_in_output") is True,
                                              params.min_tokens, chat and SO.forced_calls(body) is not None)
                parts = c.feed(o.token_ids, final=o.finished, lps=o.logprobs)
                if o.finished and not c.finish:
                    c.finish = "length" if o.finish_reason == "length" else "tool_calls" if c.calls else "stop"
                if c.finish:
                    closed.add(o.index)
                if stream:
                    for k, v in parts:
                        w.part(o.index, k, v, c)
                    if c.finish:
                        w.finish(o.index, c)
            if len(engine_done) < params.n:
                s.cancel(rid)   # a stop string ended the choices early: free the engine's work
            u = dict(prompt_tokens=len(prompt), completion_tokens=sum(c.ntok for c in chs.values()))
            u["total_tokens"] = u["prompt_tokens"] + u["completion_tokens"]
            self.tokens = u["completion_tokens"]
            if cached is not None:   # prompt tokens served from the prefix cache; absent when a stop string ended choice 0 before the engine did
                u["prompt_tokens_details"] = dict(cached_tokens=cached)
            if stream:
                w.done(u)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                b = w.body([chs[i] for i in sorted(chs)], u)
                if params.prompt_logprobs is not None:   # vLLM's shape: None for the first prompt token, then {id: {logprob,
                    b["prompt_logprobs"] = [None] + [{str(i): dict(logprob=x, decoded_token=s.tok.decode([i])) for i, x in [(t, lp)] + top}
                                                     for t, (lp, top) in zip(prompt[1:], (plp or [None])[1:])]   # decoded_token}} of it and the top n
                self._json(200, b)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):   # gone, or stalled past Handler.timeout: free the engine's work
            s.cancel(rid)
            self.close_connection = True
        except Exception as e:   # an ApiError, or this request's own failure (its tokenizer): it alone fails, its engine work is aborted
            s.cancel(rid)
            if not isinstance(e, SO.ApiError):
                e = SO.ApiError(500, f"{type(e).__name__}: {e}", "server_error")
            if started:   # headers are out: an error event, then end the stream
                w.error(e)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                self.close_connection = True
            else:
                raise e
        finally:
            s.release(rid)

    def _tokenize(self, body, enc):
        """POST /tokenize (a prompt, or chat messages through the template: the ids the model reads) and /detokenize (ids: their text)."""
        s = self.srv
        if enc:
            ids = self._prompt(body, "messages" in body)[0]
            return self._json(200, dict(tokens=ids, count=len(ids), max_model_len=s.ctx))
        ids = body.get("tokens")
        if not (isinstance(ids, list) and all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < s.tok.vocab_size for t in ids)):
            raise SO.ApiError(400, "tokens must be a list of token ids", code="invalid_parameter", param="tokens")
        self._json(200, dict(prompt=s.tok.decode(ids)))

    def _messages(self, body):
        """POST /v1/messages (Anthropic Messages) and /v1/messages/count_tokens: the request as a chat request, the answer in Anthropic's shape."""
        chat = SO.converted(SA.from_anthropic, body)
        if self.path.split("?")[0].endswith("/count_tokens"):
            return self._json(200, dict(input_tokens=len(self._prompt(chat, True)[0])))
        self._complete(chat, True, SA.MessagesOut)

    def _responses(self, body):
        """POST /v1/responses (OpenAI Responses, stateless: store and previous_response_id are not kept): the request as a chat request."""
        if body.get("previous_response_id"):
            raise SO.ApiError(400, "previous_response_id is not supported: send the whole conversation as input", code="unsupported_parameter",
                           param="previous_response_id")
        self._complete(SO.converted(SR.from_responses, body), True, SR.ResponsesOut)


def decode_audio(data, rate):
    """float32 mono PCM at rate: a WAV at that rate in the core path (stdlib); anything else (another rate, mp3, flac, ogg) through
    ffmpeg when it is on PATH, else refused (code unsupported_media, HTTP 415)."""
    import shutil
    import subprocess
    import numpy as np
    from ..models.media import read_wav
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            return read_wav(data, rate)
        except PM.PackError as e:
            if "Hz" not in str(e) or not shutil.which("ffmpeg"):
                raise SO.ApiError(415 if "Hz" in str(e) else 400, str(e), code="unsupported_media", param="file")
    if not shutil.which("ffmpeg"):
        raise SO.ApiError(415, f"the upload is not a {rate} Hz WAV and ffmpeg is not on PATH to convert it", code="unsupported_media", param="file")
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(rate), "pipe:1"],
                       input=data, capture_output=True, timeout=600)
    if r.returncode or not r.stdout:
        raise SO.ApiError(415, f"ffmpeg could not decode the upload: {r.stderr.decode(errors='replace')[-200:]}", code="unsupported_media", param="file")
    return np.frombuffer(r.stdout, np.float32).copy()
