"""Structured output behind the engine's own interface: a compiler makes a Matcher per sequence.

Matcher: mask() -> bool tensor [vocab] of allowed next tokens; accept(tok) -> bool; done() -> bool.
Compiler: compile(kind, spec) -> object with new_matcher(). kind is "json_schema", "regex", "ebnf" or "json"."""
import numpy as np
import torch


class XGrammarCompiler:
    def __init__(self, vocab, eos_ids=(), vocab_size=None):
        """vocab: the token pieces (str or bytes, raw), or a Hugging Face tokenizer (xgrammar reads how its pieces encode text)."""
        import xgrammar as xgr
        self.xgr, self.vocab_size = xgr, vocab_size or len(vocab)
        info = (xgr.TokenizerInfo(vocab, vocab_size=self.vocab_size, stop_token_ids=list(eos_ids) or None) if isinstance(vocab, list) else
                xgr.TokenizerInfo.from_huggingface(vocab, vocab_size=self.vocab_size, stop_token_ids=list(eos_ids) or None))
        self.c = xgr.GrammarCompiler(info)
        self.cache = {}

    def compile(self, kind, spec):
        key = (kind, spec)
        if key not in self.cache:
            c = self.c
            try:
                g = {"json_schema": lambda: c.compile_json_schema(spec), "regex": lambda: c.compile_regex(spec),
                     "ebnf": lambda: c.compile_grammar(spec), "json": c.compile_builtin_json_grammar}[kind]()
            except Exception as e:
                raise ValueError(f"grammar does not compile: {e}") from e
            self.cache[key] = _Compiled(self.xgr, g, self.vocab_size)
        return self.cache[key]


class _Compiled:
    def __init__(self, xgr, g, v):
        self.xgr, self.g, self.v = xgr, g, v

    def new_matcher(self):
        return _Matcher(self.xgr, self.xgr.GrammarMatcher(self.g), self.v)


class _Matcher:
    def __init__(self, xgr, m, v):
        self.xgr, self.m, self.v = xgr, m, v
        self.bm = xgr.allocate_token_bitmask(1, v)

    def mask(self):
        self.m.fill_next_token_bitmask(self.bm, 0)
        bits = (self.bm[0][:, None] >> torch.arange(32, dtype=torch.int32)) & 1
        return bits.reshape(-1)[:self.v].bool()

    def bitmask(self):
        """Contiguous uint32[ceil(vocab/32)] view of the packed LSB-first token bitmask (zero unpack)."""
        self.m.fill_next_token_bitmask(self.bm, 0)
        return self.bm[0].numpy().view(np.uint32)

    def accept(self, tok):
        return self.m.accept_token(tok)

    def done(self):
        return self.m.is_terminated()
