"""One engine API over every model type: open(pack, weights) -> Model, whose task kind comes from the pack manifest.

  generate    model.type decoder: prompts -> tokens (batch ladder, prefill chain or seq form, sampling; a drafter's weights open the
              pack's speculative pair, its rounds run on the device)
  embed       model.type embedding: token lists -> pooled float32 rows
  transcribe  model.type media (media rows into a decoder) or encoder-decoder (cross-attention): audio -> tokens

capabilities(pack) reads the manifest only (no blob, no device). A new model is a pack: nothing here names one."""
import copy
import io
import json
import os
import sys

from .pack import manifest as PM, verify as PV
from .core import numerics as NK, params as P_
from . import plugins as R
from .core.errors import Refused, UnsupportedParameter

KIND = {"decoder": "generate", "embedding": "embed", "encoder-decoder": "transcribe", "media": "transcribe"}


def manifest(pack):
    with io.open(pack, "rb") as f:     # io.open: this module defines open()
        return json.loads(PV.read_container(f, os.path.getsize(pack))[2])


def capabilities(pack):
    """{type, kind, bucket kinds, media kinds, contracts, ladder columns, prefill forms {W: form}, spec policy kinds, drafter roles} of a
    pack file (of the base file of [base, overlays...])."""
    m = manifest(pack[0] if isinstance(pack, (list, tuple)) else pack)
    t = R.model_type(m)
    bs = m["buckets"]
    return dict(type=t, kind=KIND[t], kinds=sorted({PM.axes(b)[1] for b in bs}),
                media=sorted({(b.get("io") or {}).get("media") for b in bs} - {None}), contracts=m["contracts"],
                ladder=sorted({b["ncol"] for b in bs if b.get("batch")}),
                prefill={b["prefill"]: b.get("form", "chain") for b in bs if b.get("prefill")},
                spec=sorted({s["policy"].get("kind") for s in m.get("spec", [])}), skus=sorted({b["sku"] for b in bs}))


def files(weights):
    """Weight file paths: a directory stands for its HF checkpoint, the files its model.safetensors.index.json names (an MTP drafter
    beside it is not one of them), else its *.safetensors, sorted."""
    out = []
    for w in [weights] if isinstance(weights, str) else weights:
        if not os.path.isdir(w):
            out.append(w)
            continue
        ix = os.path.join(w, "model.safetensors.index.json")
        try:
            names = set(json.load(io.open(ix))["weight_map"].values()) if os.path.isfile(ix) else [f for f in os.listdir(w) if f.endswith(".safetensors")]
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise Refused(f"{ix}: not a safetensors index ({type(e).__name__}: {e})")
        out += sorted(os.path.join(w, f) for f in names)
    return out


class Model:
    """A pack (a file, or [base, overlays...]) opened on one device (or on mesh: a group of ranks in lockstep over its axes) for its task kind. B, ctx, plen, numerics, act, kv, drafter, pool_tokens
    (the KV pool in tokens; default the largest that fits), mode (an engine mode, registry.MODES): decoder handles only. config: scheduler Config fields over the defaults the backend implies (its max_len, prefix cache, max_seqs cap)."""

    def __init__(self, pack, weights, *, drafter=None, B=1, ctx=None, plen=None, numerics=NK.DEFAULT, act="auto", kv="auto", device=-1,
                 sku=None, mesh=None, trusted=None, store=None, config=None, eos_ids=(), pool_tokens=None, mode=None, **kw):
        self.type = R.pack_type(pack)
        self.kind = KIND[self.type]
        PM.need(mode is None or self.type == "decoder", f"mode {mode}: a decoder model's, this is a {self.type} model")
        if self.type in ("decoder", "encoder-decoder"):
            kw.update(B=B, ctx=ctx, plen=plen, act=act, kv=kv, drafter_weights=drafter and files(drafter), seqs=(config or {}).get("max_num_seqs"),
                      pool_tokens=pool_tokens)
        else:
            PM.need(pool_tokens is None, f"this {self.type} model keeps no KV pool to size")
        PM.need(mesh is None or device == -1, "pass mesh or device, not both: the mesh names its devices")
        self.backend = R.open_backend(pack, files(weights), mesh=mesh or R.Mesh.single(device), sku=sku, trusted=trusted, store=store,
                                      numerics=numerics, **kw)
        self._kv, self._eos_ids, self._mode = kv, eos_ids, mode
        self._configure(config)

    def _configure(self, config):
        self.cfg, kv = None, self._kv
        if self.type in ("decoder", "encoder-decoder"):    # the media path stays torch free: a pinned body binds its own cuBLAS,
            from dataclasses import replace                 # and torch preloads the wheels' copies
            from .core.scheduler import Config
            be, c = self.backend, dict(config or {})
            c["max_num_seqs"] = min(c.get("max_num_seqs") or be.max_seqs, be.max_seqs)
            from .core.spec import caps_of
            lim = caps_of(be).max_len
            if lim and (c.get("max_model_len") or 0) > lim:   # e.g. a stream bucket keeps room for its own rows: the handle's limit, said once
                print(f"goethe-engine: max_model_len {c['max_model_len']} is above this handle's {lim}; using {lim}",
                      file=sys.stderr, flush=True)
                c["max_model_len"] = lim
            kv_dtype = be.geometry.dtype if kv == "auto" else kv
            self.cfg = replace(Config(max_model_len=lim or 4096, prefix_cache=caps_of(be).prefix_cache, kv_dtype=kv_dtype),
                               **{k: v for k, v in c.items() if v is not None})
        self.runner = R.runner(self.backend, self.cfg, **({"eos_ids": self._eos_ids, **({"mode": self._mode} if self._mode else {})} if self.type == "decoder" else {}))

    def with_config(self, config):
        """This handle with a fresh runner of config: the backend (the device open) is shared, so only one of the two is closed."""
        m = copy.copy(self)
        m._configure(config)
        return m

    def _need(self, kind):
        w = {"generate": "a text", "embed": "an embedding", "transcribe": "a speech"}       # the words customers see
        PM.need(self.kind == kind, f"this model is {w[self.kind]} model, not {w[kind]} model")

    def check(self, **req):
        """The request parameters validated against the task schema and this pack's io.params (params.check)."""
        return P_.check(self.kind, req, getattr(self.backend, "bucket", None))

    def sampling(self, **req):
        """SamplingParams of a generate request (checked)."""
        from .core.sampling import from_request
        r = self.check(**req)
        if "logprobs" in r:
            raise UnsupportedParameter("'logprobs': generate returns token ids only (the engine's RequestOutput.logprobs and serve carry them)",
                                       "logprobs")
        return from_request(r)

    def generate(self, prompts, max_tokens=64, **params):
        """Per prompt (a token id list) the generated ids; greedy unless params say otherwise (spec/params/generate.schema.json)."""
        self._need("generate")
        sp, r = self.sampling(max_tokens=max_tokens, **params), self.runner
        out = {}
        for i, p in enumerate(prompts):
            r.add_request(i, list(p), sp)
        for o in self._outputs(range(len(prompts))):
            out.setdefault((o.rid, o.index), []).extend(o.token_ids)
        return [out.get((i, 0), []) for i in range(len(prompts))]

    def _outputs(self, rids):
        """The runner's outputs until it idles. A failed request (device error, no valid token) is raised, never an empty or partial
        result, once the rest of rids are aborted: the next call starts on an idle runner."""
        r = self.runner
        while r.has_work():
            for o in r.step():
                if o.finish_reason == "error":
                    for rid in rids:
                        r.abort(rid)
                    while r.has_work():
                        r.step()
                    raise RuntimeError(f"request {o.rid}: {o.error or 'error'}")
                yield o

    def embed(self, items, normalize=True, **params):
        """float32 rows of token lists (spec/params/embed.schema.json): dimensions keeps the leading components (then normalizes),
        truncation right cuts an input to the longest the pack embeds."""
        self._need("embed")
        r = self.check(normalize=normalize, **params)
        if r.get("truncation") == "right":
            items = [list(t)[:min(self.backend.max_len, self.backend.max_cols)] for t in items]
        if "dimensions" not in r:
            return self.runner.embed(items, r["normalize"])
        from .models.embed import normalize as l2
        x = self.runner.embed(items, False)[:, :r["dimensions"]]
        return l2(x) if r["normalize"] else x

    def transcribe(self, media, prompt, max_new_tokens=2048, **params):
        """media: PCM arrays (one per marker of prompt, a chat-templated string) for a media pack; frames [T, F] and decoder prompt ids
        for an encoder-decoder pack (spec/params/transcribe.schema.json)."""
        self._need("transcribe")
        r = self.check(max_new_tokens=max_new_tokens, **params)
        extra = sorted(set(r) - {"max_new_tokens"})
        if extra:
            raise UnsupportedParameter(f"{extra}: declared by the pack, not implemented by this engine's {self.type} runner")
        if self.type == "media":
            return self.runner.transcribe(media, prompt, r["max_new_tokens"])
        from .core.sampling import SamplingParams
        self.runner.add_request(0, prompt, SamplingParams(max_tokens=r["max_new_tokens"]), frames=media)
        return [t for o in self._outputs([0]) for t in o.token_ids]

    def close(self):
        self.backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def open(pack, weights, **kw):
    return Model(pack, weights, **kw)
