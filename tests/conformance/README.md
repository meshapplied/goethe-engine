# Conformance

`test_conformance.py` checks a pack against the C ABIs (open, step determinism, refusals). `test_engine_conformance.py` runs
`goethe_engine.conformance` (shipped in the wheel: any backend factory, `python -m goethe_engine.conformance pkg.module:factory`) on each
opened pack's backend and on the CPU reference backend: the same request gives the same tokens alone and across the lanes, with speculation
on and off, prefilled whole and in chunks, from the cache and cold (and `unique = 1` over 50 trials among random neighbours, budgets and
arrival times); an abort gives its blocks back; rollout logprobs are scoring's. Over HTTP every refusal is a coded 400 and a device fault a
503 with `/health` red.

    python -m pytest tests/conformance -q        # CPU: the C mock's toy packs, a plain one and a three-lane pair, about 30 s

On a GPU box, one pack, the one switch is `CONF_PACK` (the toy packs are then skipped):

    CONF_PACK=/path/model.gcpack CONF_WEIGHTS=/path/target.gguf[:/path/drafter.gguf] CONF_KEYID=<signer key id> \
      [CONF_SKU=..] [CONF_LANES=8] [CONF_DEVICE=0] [CONF_TRIALS=50] [CONF_TOKENIZER=/path/hf-tokenizer-dir] \
      python -m pytest tests/conformance -q

A drafter file after the target opens the pack's speculative pair (the speculation test needs it, else it is skipped). `CONF_TOKENIZER`
adds the HTTP refusals; the fault test needs the mock's injection, so on a device kill -9 the server under load instead (soak S3).
A property the pack cannot show (no prefix cache) is skipped with the reason, never passed.
