# goethe-engine

goethe-engine is the serving core that [Goethe](https://github.com/meshapplied/goethe) runs. It serves text models,
embedding models and speech-to-text models through an OpenAI-compatible API.

A model runs from a signed kernel pack: one `.gcpack` file per model and GPU architecture, plus the model's own
weights (GGUF or safetensors). Kernel packs are built and signed separately. A pack fits every model of the same
structure, finetunes included.

## Install

If you use Goethe, you don't need to do anything: Goethe installs goethe-engine and keeps it up to date.

To install it on its own, take the wheel from the [latest release](https://github.com/meshapplied/goethe-engine/releases):

    pip install goethe_engine-<version>-py3-none-any.whl

Add `[serve]` for tokenizers and chat templates, `[ref]` for the CPU reference model.

## Run

    goethe-engine serve --pack model.gcpack --weights model.gguf

The server listens on 127.0.0.1:30000 and speaks `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`,
`/v1/audio/transcriptions`, `/v1/models`, `/tokenize`, `/detokenize` and `/metrics` (Prometheus text), plus Anthropic's `/v1/messages` (and `/v1/messages/count_tokens`) and OpenAI's
`/v1/responses` (stateless), which are chat requests in another shape, so Claude Code and Codex can use a model directly. To try the API without a GPU, run `goethe-engine serve --ref`.
Each `/v1/chat/completions` and `/v1/completions` response carries a receipt of the open: `system_fingerprint` is `fp_<id>`, and `x_goethe_receipt` (the whole object: `pack` manifest sha256, `engine`, `platform`, `arch`, `tier` reference | invariant | tolerance, `det` the `--numerics` asked, `check` sha256 of the pack's passing `.check.json`, `signer` key id; unknown is `null`) is in the body, or in each choice's final stream chunk. `GET /v1/receipts/rcpt_<id>` returns it too. Computed once at start.
`GET /health` needs no key: 200 `{"status": "ok"}`, or 503 once the engine stopped on a device fault or is shutting down. A request whose own work fails (its grammar, its logits, its input, the device's reply for it) gets a 500 alone; the requests batched with it run on. On SIGTERM the server takes no new requests and lets those in flight finish, for at most 30 seconds.
Every answer carries `X-Request-Id` (the client's, if it is 1-128 of `[A-Za-z0-9_.:-]`, else generated), and each request writes one stderr line: `access METHOD PATH status=N tokens=N ms=N id=ID` (`-` where unknown). `/metrics` adds the gauges `goethe_engine_spec_acceptance` (accepted per drafted draft token, the last 64 finished requests and the live ones) and `goethe_engine_step_seconds` (smoothed device step). A watchdog marks the server dead (`/health` 503, waiting requests fail) when an engine holds work and finishes no step for 100 x its bucket's priced `step_us`, at least 30 s.
The other commands (checking a pack or a pack index) are in the CLI reference below.

## Safe by default

goethe-engine works offline and fails closed. It checks the pack's signature, every piece of the pack it reads, the
ABI and the GPU before it loads anything, and refuses the pack if any check fails.

## CLI reference

`goethe-engine <command> [flags]`. The `index` and `pack` commands work offline, print one JSON document (text lines for
`pack show`) on stdout and the reason on stderr. Exit 0 ok, 1 refused or failed, 2 usage error, 3 "no match" (`pack match`, `pack runs` only).
`goethe-engine --help` and `<command> --help` print the full flag text; `goethe-engine --version` prints the version.

| Command | Purpose | Exit |
|---|---|---|
| `serve` | OpenAI-compatible server for a pack and its weights | 0, 1, 2 |
| `rl check` | prove a rollout's logprobs are what prefill scores, whatever is batched beside it | 0, 1, 2 |
| `turn` | what a model's turn holds (reasoning, tool calls), by its turn format | 0, 1, 2 |
| `index verify` | check a signed pack index | 0, 1, 2 |
| `index build` | write and sign a pack index from signed packs | 0, 1, 2 |
| `pack match` | pick the pack for a model directory from an index | 0, 1, 2, 3 |
| `pack verify` | check a pack's signature and blobs | 0, 1, 2 |
| `pack show` | one line per bucket of a pack | 0, 1, 2 |
| `pack need` | byte ranges to download for a model directory | 0, 1, 2 |
| `pack runs` | does the visible device run this pack | 0, 1, 2, 3 |
| `pack plan` | what each variant downloads, from a pack's first bytes | 0, 1, 2 |
| `pack build` | build a pack from a declarative pack spec | 0, 1, 2 |
| `pack sign` | sign a pack's manifest (writes `PACK.sig`) | 0, 1, 2 |
| `pack check` | prove on a device that a pack's targets and speculative pairs keep their claims (writes `PACK.check.json`) | 0, 1, 2 |

### `serve`

Serves a pack with its weights, or `--ref` for the CPU reference model. Listens on 127.0.0.1:30000. Needs `[serve]`.
Exit 1: pack or flag refused, or `--pack`/`--weights` missing without `--ref`.

- `--pack FILE`, `--weights PATH...` (target, then a drafter; a media model: projector, then text model), `--overlay FILE` (repeatable), `--store DIR`
  (pack 4 blob store, default `$GOETHE_BLOB_STORE`), `--index DIR` (the signed pack index, `index.json` and `index.sig`: its entry's
  spec cell stands in where the pack has no pack check record), `--tokenizer DIR`, `--instruction TEXT` (media models), `--device N`, `--dp N` (data parallel: N replicas on devices 0 .. N-1, routed by cached prefix then load), `--tp N`, `--ep N`, `--pp N`, `--sp N` (each replica is one lockstep group of tp*ep*pp*sp ranks, devices 0 .. dp*group-1; needs a pack with rank programs of that mesh, a platform that runs those axes (cuda: tp, ep) and a gc.h 1.9 runtime, else refused typed)
- `--host H`, `--port P`, `--api-key K`, `--served-model-name S`, `--context-length N`, `--max-running-requests N`,
  `--max-waiting-requests N` (reject excess waiting requests with HTTP 429; default 4 x running),
  `--request-timeout S` (per-request wall timeout in seconds before cancelling and returning HTTP 504; default 3600, so no handler waits forever),
  `--max-num-batched-tokens N` (tokens one engine step runs at most, prefill chunks and decodes; default 2048),
  `--long-prefill-token-threshold N` (cap one long prompt's prefill chunk per step so decodes and short prompts share the step; default uncapped)
- `--numerics TIER` (below), `--act auto|a8|a16`, `--kv auto|f16|fp8|fp4_e4m3_b16`
- `--kv-pool-tokens N`: the KV pool holds N tokens instead of filling the device's free memory; needs a `--context-length` of at most
  N (one request at the served context), refused when it does not fit the free memory or the pack keeps no paged pool
- `--mode rl`: the rl mode (below); one decoder engine, so no `--dp`, no embedding or speech model
- `--rl-weights-dir DIR`: with `--mode rl`, the one directory `POST /v1/rl/weights` reads files from (unset: none)
- `--ref`, `--ref-type decoder|embedding|encoder-decoder`

    goethe-engine serve --pack model.gcpack --weights model.gguf --numerics invariant

### `rl check`

Opens the engine as `serve` does in rl mode (so a tolerance pack is refused, exit 1) and runs a few seeded requests that share a prefix on it, checking, bit for bit (`--tol` allows a difference): `batch` the same tokens and logprobs alone and batched with staggered
arrivals; `phase` the logprob decoding returned for each token equals the one prefill scoring gives it, alone and batched (`score_batch`). Prints `{"ok", "tol", "max_abs", "cached_tokens"}`; exit 0 when
every difference is within `--tol`, 1 when not, when the open is refused or when the sizes prove nothing (fewer than 2 requests, no token, a `--tol` not finite and >= 0). The same function, `goethe_engine.rl.check(engine)`, is what the engine runs on its prefix cache in rl mode (below).

- `--ref` (the CPU reference model), or `--pack FILE` and `--weights PATH...`, `--numerics TIER`, `--device N`
- `--requests N` (4), `--tokens N` (6), `--tol X` (0)

    goethe-engine rl check --ref

### `turn`

Prints `{"reasoning", "tools"}` for a Hugging Face tokenizer directory: whether the turn format the engine reads the model's output by
(one row per model family) has a reasoning part and a tool-call part; both false when no row matches its vocabulary. `serve` refuses
`tools` for a model whose row has no tool-call part, and earlier tool calls in a conversation for a model whose chat template leaves
them out of the prompt (checked once as the tokenizer loads). Needs `[serve]`.

- `DIR` (required)

    goethe-engine turn ./model

### `index verify`

Checks the index signature, the pinned key, the schema, expiry and rollback. Prints `{"serial", "expires", "keyid", "entries"}`.
Exit 1: bad signature, key not pinned, schema, `serial < --last-serial`, expired.

- `--index F`, `--sig F` (both required), `--last-serial N` (default 0), `--now RFC3339` (tests)

    goethe-engine index verify --index index.json --sig index.sig --last-serial 7


### `index build`

Writes `index.json` and `index.sig` into `--out` for the signed packs given with `--pack` (each with `PACK.sig` beside it), signed with
`--key`: one entry per (arch, target variant). An entry's `model` is that variant's `source` and files (name, bytes, sha256), its
`structure` that variant's fingerprint, and `model.with` the drafters its speculative pairs name, each with its own source and files.
With `--index F --sig F` (the current index) its entries for other pack files are kept, after it verifies, except those of each
`--drop F` pack, and `--serial` must be above its own. A paired target is listed only on the arches its pack check passed and ran every pair of that variant on, no variant on an arch
whose pack check failed, and a variant only when its sources pin a revision; an entry carries its variant's `max_ctx` and `lanes`
(`pack plan`) and, when pack check measured one on that arch (with cells), its widest TTFT, decode and shared-prefix cells (`ttft`, `decode`, `prefix`), else
none and the entry is listed all the same; what is left out is named in the output (`left_out`), and a pack with nothing to list is refused. The index is verified before anything is written. Exit 1: a pack older than abi minor 2, weights without sha256, files of two
formats in one variant, a current index that does not verify, a serial not above it.

- `--pack F` (repeatable), `--serial N`, `--expires YYYY-MM-DDTHH:MM:SSZ`, `--key PEM`, `--out DIR` (all required), `--index F --sig F`
  (the current index), `--drop F` (repeatable, with `--index`), `--untested` (an arch built but never checked is listed at tier `untested`; one whose check failed never is), `--tier T` (default base), `--min-engine V` (default this engine's version; raised to the first engine that implements every feature the pack `requires`)

    goethe-engine index build --pack model.gcpack --serial 9 --expires 2027-03-01T00:00:00Z --key index_key.pem --out site/
### `pack match`

Prints the best index entry whose structure the files of `--model-dir` have, for `--arch`, ABI major 3, a runtime this engine runs and
`min_engine <= --engine-version`; then tier, then `manifest_sha256`. Exit 3: valid index, no entry fits. Exit 1 as `index verify`.

- `--index F`, `--sig F`, `--model-dir DIR`, `--arch sm_XX` (all required), `--last-serial N`, `--now RFC3339`, `--tier T`, `--engine-version V`

    goethe-engine pack match --index index.json --sig index.sig --model-dir ./model --arch sm_120a

### `pack verify`

Without `--partial`, extracts and hash-checks every blob. With `--partial`, checks the manifest signature and only the blobs the branch
chosen by `--model-dir` needs, and adds `"weights"` (the model files to pass to `serve` as weights) and, when the folder holds the
pack's drafter (an MTP file beside the checkpoint, for example), `"drafter"`. Prints
`{"ok", "manifest_sha256", "keyid", "abi", "arch", "runtime", "buckets", "variants"}`. Exit 1: signature missing or bad, key not pinned,
container malformed, blob missing or not hashing to its name, ABI major not 3 or 4, runtime not run here, a feature the manifest `requires` this engine lacks, `--arch` differs, no variant has the model's structure.

- `FILE`, `--sig F` (default `FILE.sig`), `--overlay F` (repeatable), `--store DIR`, `--arch sm_XX`
- `--partial`, `--model-dir DIR`, `--sku S`, `--numerics TIER`, `--act A`, `--kv K` (branch selection for `--partial`)

    goethe-engine pack verify model.gcpack --partial --model-dir ./model

### `pack show`

One line per bucket: id, variant, contract, ncol, maxctx, file count. Takes `FILE`, `--sig F`, `--overlay F`, `--store DIR`, `--arch sm_XX`.

    goethe-engine pack show model.gcpack

### `pack need`

Reads a PREFIX file (the first bytes of a pack: 16 bytes, header, manifest) and prints
`{"manifest_sha256", "prefix": {"off", "len"}, "ranges": [{"off", "len", "sha256"}]}`: the byte ranges of the blobs the branch needs
(pack 4: also `"store"`, the hashes to fetch by name). Compare `manifest_sha256` with the index entry's; `pack verify` checks the signature
once the ranges are fetched. Exit 1: prefix malformed, no variant has the model's structure, blob missing from the header.

- `PREFIX`, `--model-dir DIR` (required), `--arch sm_XX`, `--sku S`, `--numerics TIER`, `--act A`, `--kv K`

    goethe-engine pack need model.prefix --model-dir ./model --arch sm_120a

### `pack runs`

Checks only the signature and manifest (no blob, no weights, no model load) and whether the visible device runs one of the pack's SKUs.
Prints `{"runs": true|false, "sku": name or null, "device", "sms", "why": reason or null}`.
Exit 0 runs, 3 no SKU runs, 1 pack refused.

- `FILE`, `--sig F`, `--overlay F`, `--store DIR`, `--arch sm_XX`, `--sku S`

    goethe-engine pack runs model.gcpack; echo $?


### `pack plan`

Reads a PREFIX file (the first bytes of a pack: 16 bytes, header, manifest) and prints `{"manifest_sha256", "variants": [{"id", "role",
"quant", "source", "files": [{"name", "bytes"}], "max_ctx", "lanes", "state", "runs", "why"}]}`: per variant the model files a download
fetches and from where (`source` {hf_repo, revision}), its longest context, the streams its fastest path serves, its state's bytes
(`{device, host}`: `{per_token, per_request, fixed}`), and whether the visible device runs one of its SKUs (`runs` null without a visible
device). No weights are needed; compare `manifest_sha256` with the index entry's. From pack ABI minor 2 every variant carries `desc.quant` and
`source`. Exit 1: prefix malformed, `--arch` differs.

- `PREFIX`, `--arch sm_XX`

    goethe-engine pack plan model.prefix --arch sm_120a

### `pack build`

Builds a pack from a pack SPEC (JSON, data only; the format is in the pack builder module): SKUs with their built library and
`requires`, variants with `quant`, `source` and their model files, plan blobs, bucket templates (expanded per SKU), speculative pairs and
measured bench rows. A template is named `contract.suffix` (its bucket id is `role.sku.contract.suffix`); `spec` and `measured` name
templates that way, and a name used twice is refused. From pack ABI minor 5 a template writes `platform` and `mesh` (`{}`: one
device), and a target template every `spec_caps` key (`verify`, `tree_mask`, `verify_widths`, `max_nodes`, `max_beam`,
`recurrent_commit`, `accept`, `round_step`, `state_restore`, `paged_kv`, `checkpoints` none | turn | block; false, `[]`, 1 or none where it
has none), `invariant_over` (what its determinism covers: `[]` at tolerance, else `chunk`, `batch` when `lanes` > 1, `restore` when it
checkpoints, `chained_rounds` with `round_step`), `io.bounds` (`{param: {minimum, exclusiveMinimum, maximum}}` narrowing `io.params`;
a pack with a bound lists `io_bounds` in `requires`), an optional boolean `prefill_invariant` (true: a sequence's KV and state after prefill do not depend on the rows beside it in a step, so prefill chunks share steps with other rows; absent or false: the engine prefills in chunks ending at multiples of the prefill bucket's rows from the sequence's start or cached-prefix end, each chunk alone in its step, alternating whole steps with decodes; ignored at tolerance) and `kv_groups` (`[{layers, kv_heads, head_dim, dtype, scale, window, ring_rows,
bytes_per_token}]`, each attention layer in one group; `[]` without KV), each checked against the runtime's layout when it opens. From
minor 6 every template writes `state_groups` instead (`[]` for none): one row per state its handle keeps, `{name, addressing, residency,
format, layers, bytes}` with addressing `paged` (per token in the KV pool, `ratio` tokens a row: 1 for K and V, more for a compressed
cache), `ring` (the last `rows` positions), `request` (per sequence) or `global` (once), residency `device` or `host`, and `attn`
(`{kv_heads, head_dim, window, scale}`) on the K + V rows, which name each attention layer once; an unknown addressing or residency is
refused. A minor 5 template's `kv_groups` read as such rows. An open refuses when the host has less memory available than the host rows
need or the runtime holds more; pack check proves the KV pool and per-sequence state within what the rows price and splits a chunked
prefill inside each compressed row and across each ring. From minor 7 a bucket's `kv` may be `fp4_e4m3_b16` and must name its attn
rows' format (`f16` covers f16 and bf16 rows). The builder reads what a build can read: structure from the model files, weight
sizes and sha256, `cuda` from `nvcc`; `step_us` and the hw record hash only from `measured`. It writes through `pack.write` and prints `{"manifest_sha256", "out", "variants", "buckets"}`.
Exit 1: a library not built, a manifest `pack.write` refuses, no `nvcc`.

- `SPEC`, `--out F` (required), `--key PEM` (sign), `--store DIR` (pack 4)

    goethe-engine pack build pack.json --out model.gcpack --key pack_key.pem

### `pack sign`

Writes `FILE.sig`: the signature over the pack's manifest (its magic fixes the domain), with `--key`; the pack itself is unchanged, so a
pack built and signed with one key is re-signed with another without a rebuild. Prints `{"sig", "keyid"}`.

- `FILE`, `--key PEM` (required)

    goethe-engine pack sign model.gcpack --key pack_key.pem

### `pack check`

Runs, on the visible device, the target of a signed pack alone, with or without speculative pairs: its runtime serves at least each
batch bucket's `lanes` (its `max_seqs`) and, at invariant numerics, a concurrent seeded batch of a bucket's `lanes` samples what each
sequence samples alone; at tolerance numerics, each bucket's `lanes` distinct prompts run together greedy for 8 tokens with their
top-20 log-probabilities, and a lane fails when its mean KL from the same prompt alone, per step up to and including the first token
that differs (over the tokens both lists hold plus one bin for the rest, infinite when either side's top token is missing from the
other's list), is above `TOL_KL` (goethe_engine/check.py), recorded as `tol` per bucket (the worst lane's mean). Then it runs every speculative pair of the device's SKU (per numerics tier; the one the loader picks, then each other one opened by its target bucket) at temperature 1 with seeds 1, 2
and 3, and greedy: a pair passes when its runtime serves exactly the target bucket's `lanes` (its `max_seqs`), greedy equals its target
alone (one sequence and, for `lanes` > 1, a batch), each seed samples what its target alone
samples and the seeds differ, each with every acceptance rule the handle serves per request (a rejection rule: sampling stays in the vocabulary and live, and its sampled tokens 2-3 over 4096 seeds are distributed as the target alone's by a
two-sample chi-square at p 0.01, recorded with N and p as `chi2`). It also proves, at invariant numerics,
that a prompt continues the same prefilled whole, in 16-token chunks, split before its last token and split at its last block boundary,
that on each handle with a prefix cache (a target alone, each batch width, each pair) a request that hits a cached prefix of whole
blocks continues as the same request cold, greedy and with each seed, alone and as B = min(8, `lanes`) requests sharing that prefix,
and, for an invariant pair whose bucket declares `spec_caps.state_restore`,
that a turn restored from its snapshot (after the turn before ran on past it and another conversation ran on the handle) continues
as a cold one, greedy and with each seed, and that the turn hit a snapshot at all. A pair whose bucket declares
`spec_caps.round_step` has its sampled rounds chained, so the seed check proves those too. From pack ABI minor 5 each checked target
bucket's declarations are claims too: every `invariant_over` value is proved on a handle of that bucket (`batch` by the batch check,
`chunk` by the chunk and split checks, `restore` by the restored turn, for a target alone through its prefix cache, `chained_rounds` by
the seed check), and `spec_caps.max_beam` above 1, `checkpoints` `block`, or `checkpoints` `turn` without a restore proof fail. Every check above always runs; the cells below run only with `--cells`
(default `--no-cells`, so the proofs fit one session and the cells are measured in their own). Beside a passing record of this pack by
this engine on the device's arch, `--cells` runs only the cells, on the handles that record checked, and adds them to it, each bucket's
in place of its own, writing the record after each handle's cells (a check stopped mid-way keeps every finished cell); `--cell-buckets ID...`
limits them to those target buckets (a pair's: its target's id) and keeps the other cells the record has; beside a failing
one it refuses; with none it runs the proofs too. Each stage's wall seconds (an open, a cell) go to stderr. With `--cells`, for
each target bucket alone with `lanes` B > 1 it measures, and never fails on, a TTFT cell: B new prompts admitted in one step against
B single prefills, recorded as `ttft` per bucket (`lanes`, `serial_ms`, `batch_ms` and `gain`, their ratio); for those and each pair
bucket with `lanes` B > 1, a decode cell: the greedy decode tokens/s of B requests together against one request's on the same handle,
recorded as `decode` per bucket (`lanes`, `one_tok_s`, `batch_tok_s` and `gain`, their ratio: about 1 for a serial loop); for each of
those whose handle keeps a prefix cache, a shared-prefix cell: B prompts behind one cached prefix (up to 256 tokens) admitted together
against the same prompts without the cache, recorded as `prefix` per bucket (`lanes`, `cold_ms`, `hit_ms`, `gain`, their ratio, and
`shared`, the fewest cached tokens any of the B hit). For each pair that serves exact acceptance it measures a spec cell: the greedy
decode tokens/s at each batch size b (powers of two up to `lanes`, and `lanes`) with its speculative rounds and without them on the
same handle, recorded as `spec` per bucket (`b`, `on_tok_s`, `off_tok_s`). For each such pair, with or without `--cells`, it proves that the
decode without rounds equals its target alone's (greedy and each seed). A record says `cells` true or false; one without cells
carries no `ttft`, `decode`, `prefix` or `spec`. A pair's cell comes from a passing record, else from the signed index entry of its manifest and
arch (the index `serve` is given). At open, where the cell measured the pair slower than without rounds at every size up to the
concurrency served (the caller's pin of running requests, else the pair's lanes; each size by the smallest measured b at or above it), the engine
opens its target alone instead; otherwise it opens the pair, which runs no round in a step whose number of active sequences the cell measured
faster without them. Every path
gives the same tokens. `index build` carries each pair's cell in its entry as `spec` (`{bucket: {b, on_tok_s, off_tok_s}}`). An encoder-decoder pack is checked
for its transcription instead: a request sampled on the device, greedy and at temperature 1 with each seed, must equal the engine's host
sampler over the same logits; a passing record lists its buckets as `sampled`, and `serve` takes a transcription `temperature` (and
`seed`) only on those (elsewhere it refuses the parameter, `unsupported_parameter`). Records
the result per arch in `FILE.check.json`, bound to the manifest's sha256 (a run on another arch's device adds that arch), along with per-bucket `bucket_proof_keys` and `carried_buckets`. With `--prior CHECK_JSON` (or an existing `FILE.check.json`), unchanged buckets whose `bucket_proof_key`, engine version, arch and passing prior verdict match carry their proofs so only new or changed buckets run on the device (any mismatch runs the full check). `index build`
lists a paired target (from minor 5 any target) only on arches with a passing record, and no variant on an arch whose record failed.
Prints `{"pairs", "targets", "failures", "proved", "cells", "bucket_proof_keys", "carried_buckets"}` (`proved`: per bucket the `invariant_over` values whose proof passed); exit 1 when
a check fails.

- `FILE`, `--weights TARGET DRAFTER` (required; `--weights TARGET` for a pack without speculative pairs, or one whose TARGET folder
  holds the files the pack's drafter names, such as an MTP drafter shipped in its checkpoint), `--sku S`, `--cells`
  or `--no-cells` (default), `--cell-buckets ID...` (with `--cells` beside a passing record), `--prior CHECK_JSON` (carry unchanged buckets' proofs from a prior passing record)

    goethe-engine pack check model.gcpack --weights ./model ./model/mtp.safetensors --cells
### rl mode

`serve --mode rl` (`Engine(backend, cfg, mode=plugins.open_mode("rl"))`, `api.open(..., mode="rl")`) runs the engine as an RL rollout server: the log-probability a rollout reports for a token is the one a trainer
computes for it. It is the engine's own primitives, switched on together; off, the engine reads none of it.

- Refused at open, typed (`refused`), unless the bucket's tier is `invariant` or `reference` (`--numerics invariant`), and with a prefix cache unless the consistency check below passes on it
  at open (else open with `prefix_cache=False`). A check that no cached block served (`cached_tokens` 0, such as a block as long as the context) proves nothing: the open turns the cache off.
- Sampled from the model's own distribution: a request that generates takes temperature 1 and nothing that reshapes it (`top_k`, `top_p`, `min_p`, penalties, `logit_bias`,
  `allowed_token_ids`, `min_tokens`, a grammar; greedy too), else `unsupported_parameter`, so the logprob returned is the sampled token's behaviour probability. A score samples nothing and takes any.
- Every sampled token's log-probability comes back (`RequestOutput.logprobs`; `logprobs: true` is implied over HTTP), computed on the host from the row's raw logits by the same function that scores a prompt, never by a device.
  A request's own `logprobs` N still adds its top N. Draft acceptance is exact (`accept: "rejection"` is `unsupported_parameter`).
- Scoring: `max_tokens: 0` with `prompt_logprobs: N` (any mode) runs the prefill rows of the given tokens through the same step path and samples nothing; it needs two tokens.
- `Engine.update_weights(weights)` swaps the loaded weights in place between steps and returns a job whose `result()` is the new policy `{version, sha256}`: it runs once the requests queued before it have
  finished, requests queued after it wait, the prefix cache is dropped, and `version` goes up by one. The backend checks every tensor's name, shape and dtype against the loaded model first and refuses
  (`refused`) with the old weights untouched. The reference model takes a name -> tensor mapping or one `torch.save` file; a gc-c pack refuses until its runtime ships `gc_update_weights` (proposed in `abi/gc.h`).
  Every request's final `stats` carries `policy`.
- Cost: nothing when off (the checks are `None` tests per request, none per token). On, one O(vocabulary) float64 log-softmax per sampled token on the host (`bench/timeline.py --ref|--nop --mode rl`):
  about 0.4 ms a token at a 152k vocabulary on one core, and the row has to come back to the host, so a device that samples without logits loses that path.
- HTTP: every choice carries `logprobs` without asking, `x_goethe_receipt` carries the `policy` the request ran on (its `stats.policy`, whatever update ran since; `system_fingerprint` follows it;
  the 64 receipts before the current one still resolve at `/v1/receipts/rcpt_<id>`), and `max_tokens: 0` with `prompt_logprobs` (`n` 1) scores the prompt. `POST /v1/rl/weights`
  `{"weights": "FILE" | ["FILE", ...]}` reads files only inside `--rl-weights-dir DIR` (a name relative to it, or an absolute path inside it; unset: every update is `refused`; the API key applies),
  runs the update above and answers `{"policy": {"version", "sha256"}, "receipt": "rcpt_<id>"}` once it ran; 400 `refused` when a path is outside the directory, the file is no tensor mapping,
  the weights do not match the model or the backend cannot update; 503 when the device faults. The route exists only in this mode (else 404). Updates answered in any order leave the newest policy's receipt served.

### Numerics tiers

`--numerics` on `serve`, `pack verify` and `pack need` (default `tolerance`). A tier is the least a request accepts: every bucket that meets it may serve, and the fastest (priced `step_us`; a pair by `pack check`'s measured tokens/s) runs. The receipt's `tier` names the bucket that ran, which can be stricter than the request. A backend states its tier in `Caps.numerics["determinism"]` (a pack bucket's `determinism`); one that states none is `tolerance`.

| Tier | Contract |
|---|---|
| `tolerance` | KL-bounded; tolerance, invariant and reference buckets all meet it. Default |
| `invariant` | opt-in: batch-invariant, a request's output does not depend on the batch it runs in |
| `invariant-hp` | opt-in: batch-invariant with 16-bit activations |
| `reference` | opt-in: bitwise llama.cpp validation tier, one stream |

## Docs

- `goethe_engine/pack/schema/`: the pack manifest schema; `goethe_engine/core/schema/`: the request parameters and error codes
- `abi/gc.h`: the C interface a pack's runtime implements
- `goethe_engine.pack.verify.write`: the one way to make a pack: it validates the manifest, takes exactly the blobs its buckets name, pins their sizes and frames pack 3 or 4 (sign with `verify.sign_pack`)
- `SPEC.md`: how speculative decoding works
- `docs/STABILITY.md`: which names are stable, experimental or internal
- `goethe_engine.conformance`: what any backend owes the engine, run on a backend factory: `python -m goethe_engine.conformance pkg.module:factory`

Tests: `pip install -e '.[test]' && python -m pytest -q` (CPU only; needs a C compiler and openssl).

## License

Apache-2.0.
