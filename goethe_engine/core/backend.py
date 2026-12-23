"""The Backend port, v1: the engine drives a device through these names only. A backend has geometry, vocab_size, max_seqs, step,
copy_blocks and release; it may set `caps` (a Caps; absent: Caps()), and implements an optional Protocol below exactly when its caps
say so. The engine reads every optional value from caps (spec.caps_of) and nothing else."""
from dataclasses import KW_ONLY, dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class KVGeometry:
    block_size: int
    num_blocks: int
    dtype: str = "f16"  # "f16" | "fp8" | from pack minor 6 a K/V format past gc.h's enum, the attn row's


@dataclass(slots=True)
class Work:
    sid: int  # sequence id, stable while the sequence lives
    tokens: list  # tokens to run; token i writes KV row pos + i
    pos: int
    blocks: list  # block table covering rows 0 .. pos + len - 1
    want: int  # logits rows wanted: those of the last `want` tokens
    _: KW_ONLY  # every field below by name: a field added later never misbinds
    greedy: bool = False  # every wanted row is argmax with no mask: the backend may return tokens instead of logits
    spec: bool = False  # a decode the backend may advance by a whole speculative round (needs caps.spec_width)
    parents: list | None = None  # tree verify: parent index of each token (-1: the cached prefix); None: a chain
    feats: bool = False  # also return the tap features of every token row (caps.taps)
    sample: bool = False  # ABI 1.3: device-side sampling or masked argmax using fields below
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int = 0
    step_idx: int = 0
    bitmask: object = None  # optional contiguous uint32[ceil(vocab/32)] packed token bitmask
    prev_token: bool = False  # ABI 1.3 GC_W_PREV_TOKEN: read tokens[0] from device last_token[sid]; with spec, pos is a lower bound and the backend (caps.spec_prev_token) uses its own
    blocks_ver: int = -1  # monotonic version of blocks (< 0: compare by value)
    reject: bool = False  # ABI 1.4 GC_W_REJECT: this sampled spec round accepts its drafts by rejection sampling, else exact
    edits: tuple | None = None  # ABI 1.5, a token row: (min_p, repetition, presence, frequency penalties, {token: output count}, logit_bias, logprobs n)
    media: tuple | None = None  # ABI 1.6: (row_at, float16 rows [n, rows_dim * (1 + deepstack)] or None, int32 positions [pos_dims, n_tokens] or None, rope_delta)


@dataclass(frozen=True, slots=True, kw_only=True)
class Caps:
    """What a backend can do beyond the required port, declared once; an unknown name is a TypeError where the backend builds it."""
    # speculative verify (spec.check reads these)
    verify: int | None = None  # most tokens one verify item may carry (None: any)
    tree: bool = False  # ancestor-mask verify
    taps: dict = field(default_factory=dict)  # target features exported per row {name: width}
    recurrent: str | None = None  # None | "chain" (rolls back along a chain) | "tree" (state per node) | "step" (advances every step, no rollback)
    logits: bool = True  # host logits for sampled rows
    round: str | None = None  # device policy of a backend that drafts and verifies on its own (spec.POLICIES kind)
    drafters: tuple | None = None  # drafter kinds a pack carries (None: drafters are host objects)
    state_restore: bool = False  # a pair handle restores its snapshot pages (spec_caps.state_restore), so its prefix cache is on
    round_step: bool = False  # a chained round samples at step_idx + (device position - pos) + row (spec_caps.round_step)
    commit: bool = False  # implements Verify: the engine commits the accepted path of a host-drafted tree
    # KV and prefix cache
    paged: bool = True  # False: a block is a whole sequence page, block_size = max_len: KV rows, window ring and recurrent state
    bounded: bool = False  # window ring or recurrent state in the sequence's slot: a prefix is not shareable by block
    state_pages: int = 0  # spare pages num_blocks .. num_blocks + state_pages - 1 for copy_blocks only (bounded: implements Snapshots)
    cache_unit: tuple = (1, 1)  # (slot bytes, block bytes): what the prefix cache's eviction ranking weighs
    prefix_cache: bool = True  # the default of Config.prefix_cache where the KV layout allows one
    max_len: int | None = None  # longest sequence the backend runs (None: any)
    max_cols: int | None = None  # most tokens one step may carry (None: any)
    prefill_rows: int | None = None  # the prefill bucket's rows: chunks end at its multiples (scheduler's canonical prefill)
    prefill_invariant: bool = False  # a sequence's state after prefill does not depend on the rows beside it in a step
    # device rounds (spec_width > 0: the backend drafts and verifies on its own, see Work.spec)
    spec_width: int = 0
    spec_prev_token: bool = False  # a round with Work.prev_token takes its token and position from the device
    host_rows: bool = False  # a pair also steps plain rows to host logits, apart from its rounds
    accepts: tuple = ("exact",)  # the acceptance rules a request may pick, its default first
    spec_off: frozenset = frozenset()  # active batch sizes at which decodes run without rounds (spec.rounds_off)
    # device sampling and steps
    device_sample: bool = False  # Work.sample: the device samples or masks
    device_bitmask: bool = False  # Work.bitmask on one wanted row
    device_params: frozenset = frozenset()  # host parameters a token row applies on the device (gc.h 1.5 Work.edits); "logprobs": LogprobsOut
    async_step: bool = False  # implements AsyncStep
    graph_buckets: tuple = ()  # step widths the device captures graphs for: WarmBuckets
    update_weights: bool = False  # UpdateWeights (rl mode)
    numerics: dict | None = None  # {contract, bodies, desc, determinism} of the bucket that runs (manifest.numerics_of); none: tier tolerance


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


@runtime_checkable
class AsyncStep(Protocol):   # caps.async_step
    def step_begin(self, work: list):
        """Queue step(work) on the device; returns a handle (slot, device-tokens flag); a second may be queued behind it."""

    def step_wait(self, handle):
        """step's result of the handle's work, in queue order."""


@runtime_checkable
class Snapshots(Protocol):   # caps.bounded with caps.state_pages
    def save_state(self, sid: int, snap: int) -> None:
        """The sequence's bounded state (ring, recurrent) into snapshot page snap."""

    def restore_state(self, snap: int, sid: int) -> None:
        """Snapshot page snap into the sequence's slot."""


@runtime_checkable
class Verify(Protocol):   # caps.commit
    def commit(self, sid: int, base: int, path: list) -> None:
        """After a verify, rows base + path[j] become rows base + j and the recurrent state is the one after token path[-1] (path[0] = 0;
        called for every item that carried drafts)."""



@runtime_checkable
class WarmBuckets(Protocol):   # caps.graph_buckets: capture the step graphs of those widths up to max_cols, writing only KV block dummy_block
    def warm_buckets(self, max_cols=None, dummy_block=0) -> None: ...


@runtime_checkable
class UpdateWeights(Protocol):   # caps.update_weights: verify, then swap in place (rl.py); the new sha256 hex; a refusal keeps the old weights
    def update_weights(self, weights) -> str: ...


@runtime_checkable
class LogprobsOut(Protocol):   # "logprobs" in caps.device_params
    logprobs_out: dict   # sid -> (log-probability, top [(token, log-probability)]) of each Work.edits row of the last step
