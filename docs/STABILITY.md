# Stability

Three lists, in the Linux `Documentation/ABI` split. **Stable**: kept for every 1.x; a name, field, parameter or value is never renamed,
removed or retyped, and new ones are optional (`tests/test_frozen.py` holds the golden: `tests/frozen.json`). **Experimental**: may change in
any minor release; use it pinned. **Internal**: no promise; import it only through a stable name.

## Stable

The Backend port (`goethe_engine.backend`), what a platform plugin implements:

- `Backend`: `geometry`, `vocab_size`, `max_seqs`, `step`, `copy_blocks`, `release`
- `Caps`: every optional value a backend declares; `KVGeometry`: `block_size`, `num_blocks`, `dtype`
- `Work`: one row per sequence per step; every field past `want` by name
- the optional method groups `AsyncStep` (`caps.async_step`), `Snapshots` (`caps.bounded` with `caps.state_pages`), `Verify` (`caps.commit`)

The engine (`goethe_engine.engine`, `goethe_engine.scheduler`, `goethe_engine.sampling`):

- `Engine`: `add_request`, `abort`, `step`, `has_work`, `generate`, `warm`, `metrics`, `numerics`, `spec_algorithms`, `check`
- `RequestOutput`, `SamplingParams`, `Config`

Speculative decoding (`goethe_engine.spec`, `SPEC.md`): `Tree` and its invariant `Tree.ok`, the acceptance rules `pack.ACCEPT`, the sampler's
RNG and salts (`sampling.uniform`, `spec.SALT_ACC`, `spec.SALT_RES`), the host drafter protocol `spec.Drafter`, and the device round kinds
`pack.POLICIES` (what `Engine.spec_algorithms` lists).

Numerics: the tiers `numerics_kw.ORDER` (weakest to strictest; a stricter bucket may serve a weaker request) and the keywords
`numerics_kw.KEYWORDS`.

Errors (`goethe_engine.errors`, `spec/errors.json`): `EngineError`, `Refused`, `OutOfMemory`, `DeviceFault`, `RequestFault`,
`UnsupportedParameter`, `InvalidParameter`, each with its code.

Plugin discovery (`goethe_engine.registry`): the tables `registry.PLATFORMS` (a `registry.Platform`), `registry.MODEL_TYPES` and
`registry.DRAFTERS`, filled by the core and by installed packages' entry points in the groups `goethe_engine.platforms`,
`goethe_engine.model_types` and `goethe_engine.drafters`, each loaded when first named. The reference drafters `goethe_engine.drafters`.

Conformance: `goethe_engine.conformance` (`conformance.check(factory)`, `python -m goethe_engine.conformance module:factory`).

Data a pack carries: `abi/gc.h` and `abi/gcm.h` 1.x (append-only, size-prefixed structs), the manifest schema
(`goethe_engine/spec/manifest.schema.json`, read and written by `goethe_engine.pack`), the request parameter schemas
(`goethe_engine.params`), the pack signature (`goethe_engine.sign`) and the signed index (`goethe_engine.index`). The command line
(`goethe_engine.cli`, the README's CLI reference: commands, flags, exit codes) and the HTTP API `goethe_engine.serve` serves (routes, request
and response shapes, error bodies), except what the next list names.

## Experimental

- Modes: `registry.MODES`, its entry point group `goethe_engine.modes`, the hook object `Mode`, the rl mode `goethe_engine.rl`
  (`serve --mode rl`, `rl check`, `/v1/rl/weights`), and the engine members only a mode uses: `Engine.update_weights`, `Engine.policy`.
- Parallelism: `registry.Mesh`, `registry.open_replicas`, tensor and expert parallel ranks `goethe_engine.mesh`, data parallel
  `goethe_engine.replicas`.
- The `receipt` (`x_goethe_receipt`, `system_fingerprint`, `/v1/receipts/`): it has no version field yet.
- The metal platform `goethe_engine.mlx_exec` (reference models only).
- Model types past the decoder: `goethe_engine.embed`, `goethe_engine.seq2seq`, `goethe_engine.media`.

## Internal

Everything else, imported only through the names above: `goethe_engine.api` (the Python handle `serve` and `pack check` open),
`goethe_engine.build` (the pack builder and `pack check`), `goethe_engine.gc_c` (the gc-c backend), `goethe_engine.kv`,
`goethe_engine.pack_backend`, `goethe_engine.grammar`, `goethe_engine.structure`, `goethe_engine.tokenizer`, `goethe_engine.numerics_kw`
beyond its tiers, and the reference models `goethe_engine.ref` and `goethe_engine.ref_seq2seq` (the `[ref]` extra, a test oracle).
