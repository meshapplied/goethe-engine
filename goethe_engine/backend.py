from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class KVGeometry:
    block_size: int
    num_blocks: int
    layers: int
    kv_heads: int
    head_dim: int
    dtype: str = "f16"  # "f16" | "fp8" | from pack minor 6 a K/V format past gc.h's enum, the attn row's


@dataclass(slots=True)
class Work:
    sid: int  # sequence id, stable while the sequence lives
    tokens: list  # tokens to run; token i writes KV row pos + i
    pos: int
    blocks: list  # block table covering rows 0 .. pos + len - 1
    want: int  # logits rows wanted: those of the last `want` tokens
    greedy: bool = False  # every wanted row is argmax with no mask: the backend may return tokens instead of logits
    spec: bool = False  # a decode the backend may advance by a whole speculative round (needs spec_width)
    parents: list | None = None  # tree verify: parent index of each token (-1: the cached prefix); None: a chain
    feats: bool = False  # also return the tap features of every token row (caps taps)
    sample: bool = False  # ABI 1.3: device-side sampling or masked argmax using fields below
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int = 0
    step_idx: int = 0
    bitmask: object = None  # optional contiguous uint32[ceil(vocab/32)] packed token bitmask
    prev_token: bool = False  # ABI 1.3 GC_W_PREV_TOKEN: read tokens[0] from device last_token[sid]; with spec, pos is a lower bound and the backend (spec_prev_token) uses its own
    blocks_ver: int = -1  # monotonic version of blocks (< 0: compare by value)
    reject: bool = False  # ABI 1.4 GC_W_REJECT: this sampled spec round accepts its drafts by rejection sampling, else exact
    edits: tuple | None = None  # ABI 1.5, a token row: (min_p, repetition, presence, frequency penalties, {token: output count}, logit_bias, logprobs n)
    media: tuple | None = None  # ABI 1.6: (row_at, float16 rows [n, rows_dim * (1 + deepstack)] or None, int32 positions [pos_dims, n_tokens] or None, rope_delta)


class Backend(Protocol):
    geometry: KVGeometry
    vocab_size: int
    max_seqs: int

    def step(self, work: list):
        """float32 logits [sum(want), vocab] in work order; rows must not depend on the rest of the batch. Token i runs
        at position pos + depth(i) (spec.depths) and attends to rows < pos and to its ancestors' rows.
        If every item is greedy the backend may instead return one token list per item: want tokens (the argmax of
        each wanted row), or for a spec item 1 .. spec_width tokens (a round: the engine takes them as accepted drafts).
        If any item has feats: returns (rows, feats), feats [sum(len(tokens) of feats items), sum(tap widths)].
        A failure: errors.RequestFault(sids) when it is those sequences' own and nothing ran (they fail, the rest run again), DeviceFault
        when the handle is not trusted again (the engine stops), anything else fails the step's sequences. A token -1: that item has none."""

    def copy_blocks(self, pairs: list) -> None:
        """KV rows of block src into block dst, for each (src, dst)."""

    def release(self, sid: int) -> None:
        """The sequence left the batch (finished, aborted or preempted)."""

# Optional: update_weights(weights) -> sha256 hex (the loaded weights swapped in place between steps; called with no sequence live; weights:
# file paths as the open took them, or the backend's own mapping; all or nothing: a missing, extra or differently shaped or typed
# tensor, or a non-finite value, raises Refused and the old weights stay; a backend without it has no such attribute, or raises Refused on access),
# paged (False: a block is a whole sequence page, block_size = max_len: KV rows, window ring and recurrent state),
# state_pages (a page backend: spare pages num_blocks ... num_blocks + state_pages - 1 for copy_blocks only, its prefix cache
# keeps snapshots there; 0: no prefix cache), max_len (longest sequence the backend runs),
# spec_width (> 0: the backend drafts and verifies on its own, see Work.spec), caps (spec.CAPS keys: verify width,
# tree, taps, recurrent, logits, drafters), commit(sid, base, path): after a verify, the rows base + path[j] become
# rows base + j and the recurrent state is the one after token path[-1] (path[0] = 0; called for every item that
# carried drafts), accepts (a pair: the acceptance rules a request may pick, its default first; absent: ("exact",)).
