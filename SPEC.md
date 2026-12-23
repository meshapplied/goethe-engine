# Speculative decoding: one abstraction, every algorithm a policy

## The abstraction

| stage | what | where |
|---|---|---|
| proposal | a token tree: node 0 the anchor (last committed token, not yet run), drafted node i with parent < i, optional draft distribution q per node | `spec.Tree` |
| verify | one target pass over [anchor] + drafts: node i at position base + depth(i), attending to the cached prefix and its ancestors; a chain is the linear case | `Work.parents`, `Backend.step` |
| accept | per path from the anchor: exact (the target's own seeded sample, greedy: argmax, must equal a child) or rejection (multi-step speculative sampling) | `engine._post`, `spec.mss` |
| commit | the accepted path's rows to positions base .. base + len - 1, recurrent state after its last node, KV blocks of the computed rows into the radix tree | `Backend.commit`, `kv.commit`; GPU: `gc_commit` |

Policies build proposals and nothing else; no algorithm name appears in the engine core or a kernel.

| algorithm | policy | drafter (an ordinary model) |
|---|---|---|
| n-gram (prompt lookup) | `drafters.NgramDrafter` chain (`registry.DRAFTERS["ngram"]`) | none |
| ar:K | `drafters.TreeDrafter(m, "chain")` (`registry.DRAFTERS["tree"]`) | any LM (`ref.DraftLM`, `pack_backend._GcLM` on a GPU artifact) |
| SpecInfer | `TreeDrafter(m, "dynamic", temperature > 0)`: children drawn from q, q kept for rejection | any LM |
| EAGLE-1 | `TreeDrafter(EagleHead(taps=("result_norm",)), "static", choices)` | `ref.EagleHead`: fc [rms emb; rms f], own layers, target head |
| EAGLE-2 | `TreeDrafter(EagleHead(...), "dynamic", topk, depth)`: expand the topk best of each level by cumulative log-probability, rerank all, keep k | same |
| EAGLE-3 | same, `taps` = three l_out layers fused by a linear map, own hidden past the committed rows | same |
| Medusa | `TreeDrafter(MedusaHeads, "static", medusa_choices)` | `ref.MedusaHeads`: ResBlock heads on result_norm |
| MTP (DeepSeek-V3, Qwen3.5) | chain over `EagleHead(taps=("result_norm",))` (host) or a device round `mtp` in a pack runtime | the model's MTP module |
| DFlash | device round `walk` in a pack runtime | a block drafter |

## Pack interface

| what | rule |
|---|---|
| capabilities | the target bucket's `spec_caps` (every key written from pack ABI minor 5, `pack.day_one`) map to `backend.Caps` (`pack_backend.caps_of_bucket`); `spec.check` refuses with the first failing requirement and `Engine.spec_algorithms()` lists every device round kind of `pack.POLICIES` with None or its reason |
| lanes | a bucket's `lanes` (required from pack ABI minor 4) is the number of sequences one step serves: a batch bucket's columns, a pair target's sequences; the engine and a runtime read it from the manifest, never from a bucket id, and `pack check` proves a pair's runtime `max_seqs` equals it and a batch bucket's is at least it |
| plain rows on a pair | a pair's runtime serves a round only as one anchor, one wanted token, device picks, no bitmask (rt.cu refuses the rest, and the engine never sends it). A request with a grammar or a host parameter (penalties, `logit_bias`, `logprobs`, `min_p`, `min_tokens`, `allowed_token_ids`) runs as a plain row beside the rounds of other requests: a device bitmask where the runtime has one, else host logits in a second `gc_step` of the same engine step |
| device acceptance | a speculative pair loads only if its target bucket advertises it: `io.accept`, or for gc-c buckets a non-empty `spec_caps.accept` |
| acceptance sampling | exact: accept a draft only when it equals the target's seeded sample (a function of its logits and `splitmix64(seed, i)`); rejection: multi-step speculative sampling on the exact sampler distribution, residual relu(target - draft) |
| acceptance per request | `SamplingParams.accept` (unset: the pair's `spec_caps.default_accept`, else exact); a device pair serves every rule its `spec_caps.accept` lists when its runtime reads `GC_W_REJECT` per item (gc ABI 1.4), else only the one its open policy fixes; any other is refused |
| commit | accepted rows move forward in one pass (`path[j] >= j`), recurrent state of the last accepted node, KV blocks of the computed rows into the radix tree |
