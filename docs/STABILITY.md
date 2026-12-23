# Stability

Three lists, in the Linux `Documentation/ABI` split. **Stable**: kept for every 1.x; a name, field, parameter or value is never renamed,
removed or retyped, and new ones are optional (`tests/test_frozen.py` holds the golden: `tests/frozen.json`, which also pins the experimental ports, so changing one is an explicit golden edit). **Experimental**: may change in
any minor release; use it pinned. **Internal**: no promise; import it only through a stable name.

## Stable

The Backend port (`goethe_engine.core.backend`), what a platform plugin implements:

- `Backend`: `geometry`, `vocab_size`, `max_seqs`, `step`, `copy_blocks`, `release`
- `Caps`: every optional value a backend declares; `KVGeometry`: `block_size`, `num_blocks`, `dtype`
- `Work`: one row per sequence per step; every field past `want` by name
- the optional method groups `AsyncStep` (`caps.async_step`), `Snapshots` (`caps.bounded` with `caps.state_pages`), `Verify` (`caps.commit`),
  `WarmBuckets` (`caps.graph_buckets`), `UpdateWeights` (`caps.update_weights`), `LogprobsOut` (`"logprobs"` in `caps.device_params`), each checked at open

The engine (`goethe_engine.core.engine`, `goethe_engine.core.scheduler`, `goethe_engine.core.sampling`):

- `Engine`: `add_request`, `abort`, `step`, `has_work`, `generate`, `warm`, `metrics`, `numerics`, `spec_algorithms`, `check`
- `RequestOutput`, `SamplingParams`, `Config`

Speculative decoding (`goethe_engine.core.spec`, `SPEC.md`): `Tree` and its invariant `Tree.ok`, the acceptance rules `manifest.ACCEPT`, the sampler's
RNG and salts (`sampling.uniform`, `spec.SALT_ACC`, `spec.SALT_RES`), the host drafter protocol `Drafter` (`spec.Drafter`), and the device round kinds
`spec.POLICIES` (what `Engine.spec_algorithms` lists).

Numerics (`goethe_engine.core.numerics`, the rest of it internal): the tiers `numerics.ORDER` (weakest to strictest; a stricter bucket may serve a weaker request) and the keywords
`numerics.KEYWORDS`.

Errors (`goethe_engine.core.errors`, `core/schema/errors.json`): `EngineError`, `Refused`, `OutOfMemory`, `DeviceFault`, `RequestFault`,
`UnsupportedParameter`, `InvalidParameter`, each with its code.

Plugin discovery (`goethe_engine.plugins`): the tables (a `Table`) `plugins.PLATFORMS` (a `Platform`), `plugins.MODEL_TYPES` and
`plugins.DRAFTERS`, filled by the core and by installed packages' entry points in the groups `goethe_engine.platforms`,
`goethe_engine.model_types` and `goethe_engine.drafters`, each loaded when first named. The reference drafters `goethe_engine.models.drafters`.

Conformance: `goethe_engine.conformance` (`conformance.check(factory)`, `python -m goethe_engine.conformance module:factory`).

Data a pack carries: `abi/gc.h` and `abi/gcm.h` 1.x (append-only, size-prefixed structs), the manifest schema
(`goethe_engine/pack/schema/manifest.schema.json`, checked by `goethe_engine.pack.manifest`, read and written by `goethe_engine.pack.verify`), the
request parameter schemas (`goethe_engine.core.params`, `goethe_engine/core/schema/params/`), the pack signature (`goethe_engine.pack.sign`) and the signed index
(`goethe_engine.pack.index`). The command line
(`goethe_engine.cli`, `goethe_engine.pack.cli`, `goethe_engine.serve.cli`, the README's CLI reference: commands, flags, exit codes) and the HTTP
API `goethe_engine.serve` serves (`goethe_engine.serve.handler`, `goethe_engine.serve.openai`, `goethe_engine.serve.anthropic`,
`goethe_engine.serve.responses`: routes, request and response shapes, error bodies), except what the next list names.

## Experimental

- Modes: `plugins.MODES` and `plugins.open_mode` (a name to the hooks `Engine(mode=)` takes), its entry point group `goethe_engine.modes`, the hook object `Mode`, the rl mode `goethe_engine.modes.rl` and its job `Update`
  (`serve --mode rl`, `rl check`, `/v1/rl/weights`), and the engine members only a mode uses: `Engine.update_weights`, `Engine.policy`.
- Parallelism: `Mesh` (`plugins.Mesh`), `plugins.open_replicas`, tensor and expert parallel ranks `goethe_engine.backends.mesh`, data parallel
  `goethe_engine.backends.replicas`.
- The `receipt` (`x_goethe_receipt`, `system_fingerprint`, `/v1/receipts/`): it has no version field yet.
- Model types past the decoder: `goethe_engine.models.embed`, `goethe_engine.models.seq2seq`, `goethe_engine.models.media`.

## Internal

Everything else, imported only through the names above: `goethe_engine.api` (the Python handle `serve` and `pack check` open),
`goethe_engine.pack.build` (the pack builder), `goethe_engine.check` (`pack check`), `goethe_engine.pack.select`, `goethe_engine.pack.fit`,
`goethe_engine.pack.branch`, `goethe_engine.backends.gc.abi` and `goethe_engine.backends.gc.backend` (the gc-c backend),
`goethe_engine.core.kv`, `goethe_engine.serve.server`, `goethe_engine.text.grammar`,
`goethe_engine.pack.structure`, `goethe_engine.text.tokenizer`, and the reference models
`goethe_engine.backends.ref` and `goethe_engine.backends.ref_seq2seq` (the `[ref]` extra, a test oracle).
