/* gc.h: the C ABI of a kernel pack runtime (runtime kind gc-c).
 *
 * Plain C99, no CUDA headers, stdlib-ctypes friendly. The runtime is the pack's libgck.so; the engine loads it with
 * dlopen and binds these symbols only. Capabilities (verify widths, tree mask, taps, recurrent commit, spec policy,
 * contracts) are in the pack manifest JSON, never in symbols.
 *
 * Versioning: ABI is MAJOR.MINOR (gc_abi_version() = MAJOR << 16 | MINOR). A minor only appends: new struct fields at
 * the end, new flag bits, new functions. A major may change anything. A caller checks that the library's major equals
 * GC_ABI_MAJOR and that its minor is >= the minor it needs.
 *
 * Structs: every in/out struct starts with `size`, its own byte size. The caller sets it to sizeof of the struct it
 * was compiled with; the library reads and writes only fields inside min(size, its own size) and treats absent
 * fields as zero. Output structs are written the same way: a field past the caller's size is not written.
 * All integers are fixed width, little endian, naturally aligned; pointers are 64-bit.
 *
 * Handles: each gc_open returns an independent instance (own CUDA stream, KV, slots, scratch). Any number may live in
 * one process, on one or several devices. One handle is not thread safe; different handles may run on different
 * threads. Only gc_abi_version and gc_open may be called without a handle.
 *
 * Errors: functions return GC_OK (0) or a negative GC_E_* code. gc_last_error(h) returns the text of the last error
 * on that handle; gc_last_error(NULL) the last error of gc_open on the calling thread. The string stays valid until
 * the next call on the same handle (or thread, for NULL). */
#ifndef GC_H
#define GC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GC_ABI_MAJOR 1
#define GC_ABI_MINOR 9
#define GC_ABI_VERSION ((GC_ABI_MAJOR << 16) | GC_ABI_MINOR)

#if defined(__GNUC__)
#define GC_API __attribute__((visibility("default")))
#else
#define GC_API
#endif

typedef struct gc_handle gc_handle;

enum {
  GC_OK = 0,
  GC_E_ARG = -1,         /* bad argument or struct size */
  GC_E_MANIFEST = -2,    /* manifest missing, unreadable, hash mismatch, or no such bucket */
  GC_E_WEIGHTS = -3,     /* weight file missing, unreadable, or its sha256 differs from the manifest's */
  GC_E_DEVICE = -4,      /* no such device, wrong architecture, out of device memory, CUDA failure */
  GC_E_UNSUPPORTED = -5, /* a request the pack or this library version cannot run (see the manifest caps) */
  GC_E_STATE = -6,       /* call order: unknown sequence, position not contiguous, no free slot */
  GC_E_CAPACITY = -7     /* an output buffer is too small; the needed size is in the out struct */
};

/* gc_open_params.flags */
enum {
  GC_OPEN_SPEC = 1u << 0,      /* buckets = {target, drafter}: a speculative pair batched over max_seqs = the target
                                  bucket's manifest lanes sequences, each GC_W_SPEC item of a step one round (lanes 1: one stream) */
  GC_OPEN_NO_CHECK = 1u << 1   /* unused: weights are identified by structure by the loader, never hashed here */
};

typedef struct gc_open_params {
  uint32_t size;
  uint32_t flags;               /* GC_OPEN_* */
  const char *pack_dir;         /* extracted pack: a directory with manifest.json, manifest.sha256, blobs/ */
  const char *const *weights;   /* weight file paths: the target's files (any order, any sharding: tensors are found by name), then for a
                                   speculative pair a NULL entry and the drafter's files; n_weights counts the NULL */
  uint32_t n_weights;
  int32_t device;               /* CUDA ordinal; -1 = the current device */
  const char *const *buckets;   /* manifest bucket ids: a batch ladder in ascending columns, or {target, drafter} */
  uint32_t n_buckets;
  uint32_t pool_blocks;         /* KV blocks to allocate (0 = the pack's maximum) */
  const char *spec_policy;      /* GC_OPEN_SPEC: "ar:K" or "kind:k=v,..." (NULL = the pack's) */
  const char *scratch_dir;      /* writable dir for caches (NULL = none) */
  uint32_t state_pages;         /* 1.1: snapshot pages to add to a page pack (see gc_layout.state_pages); 0 = none */
  const void *mesh;             /* 1.8: this rank's mesh blob ("gcmesh 1" text: algo/proto, then one "AXIS RANK RANKS ID" line per mesh axis: this rank's
                                   rank in its group along that axis, the group's size, the group's communicator id); NULL = not a mesh pack. A
                                   caller whose size stops before this field (the 1.7 struct) has none */
  uint32_t mesh_len;            /* 1.8: blob bytes, 1..4096; a pointer without a length, or the reverse, is GC_E_ARG.
                                   1.9: with a blob the library loads this rank's slice of the weights, never the whole: every rank gets the same
                                   `weights` (the full files), and for each weight the pack's collective plan splits (plan.wsplit: name ->
                                   [axis, [[lo, hi] per rank of that axis]]) the library reads its RANK's [lo, hi) of that axis's line along it (a row range is a contiguous
                                   piece, a K split strided); a weight not in wsplit is replicated. A range outside the tensor, or a plan whose
                                   rank count differs from that axis line's, is GC_E_WEIGHTS at open. The plan ships in the pack dir beside the rank
                                   program (its file name is the pack ABI's). A 1.8 library reads the blob but loads whole weights: the engine
                                   refuses to open a mesh rank on it (gc_abi_version() < 1.9) */
} gc_open_params;

/* Returns the library's ABI version: MAJOR << 16 | MINOR. */
GC_API uint32_t gc_abi_version(void);

/* Verifies the pack, loads and relays out the weights on the device, allocates KV and state. On failure *out is NULL
 * and the text is in gc_last_error(NULL). */
GC_API int gc_open(const gc_open_params *p, gc_handle **out);

/* gc_layout.kv_dtype: an open enum, values appended and never reinterpreted; the engine refuses a value it does not know */
enum { GC_KV_F16 = 0, GC_KV_FP8 = 1, GC_KV_FP4_E4M3_B16 = 2 /* 1.7: fp4 values, an e4m3 scale per 16 (4.5 bits a value) */ };

/* gc_layout.flags */
enum {
  GC_L_PAGED = 1u << 0,        /* KV is paged: block_size rows per block, a sequence's table maps its rows. Clear: a block is a
                                  whole sequence page (block_size = max_ctx): its KV rows, window ring and recurrent state;
                                  a sequence's table is its one page */
  GC_L_DEVICE_ARGMAX = 1u << 1,/* a greedy step can return tokens without logits */
  GC_L_SPEC = 1u << 2,         /* opened as a speculative pair: a step with GC_W_SPEC runs a round */
  GC_L_BOUNDED = 1u << 3,      /* 1.1: with GC_L_PAGED, a sequence also holds bounded state (window ring, recurrent state) in a slot the
                                  library assigns at its first step and frees at gc_release: a prefix of it is not shareable by block */
  GC_L_EMBED = 1u << 4,        /* 1.2: an embedding pack: gc_embed runs whole sequences to pooled rows; no KV; gc_step: GC_E_UNSUPPORTED */
  GC_L_SEQ2SEQ = 1u << 5,      /* 1.2: an encoder-decoder pack: gc_encode writes a sequence's cross-attention KV from float frames once,
                                  gc_step then decodes as usual and reads it; gc_release frees both */
  GC_L_DEVICE_SAMPLE = 1u << 6,/* 1.3: exact device-side splitmix64 temperature/top-k/top-p sampling into out->tokens */
  GC_L_DEVICE_BITMASK = 1u << 7,/* 1.3: packed uint32_t[ceil(vocab/32)] token bitmask applied on device before argmax/sample */
  GC_L_ASYNC = 1u << 8,        /* 1.3: exports gc_step_begin/gc_step_wait (up to 2 queued slots FIFO) and GC_W_PREV_TOKEN */
  GC_L_FLAT = 1u << 9,         /* 1.3: accepts flat contiguous CSR batch input via GC_S_FLAT + gc_step_in.flat */
  /* 1.5: GC_W_EDITS fields a token row applies on device (each absent bit: the caller samples that parameter from logits itself) */
  GC_L_DEVICE_MIN_P = 1u << 10,
  GC_L_DEVICE_PENALTY = 1u << 11, /* repetition, presence and frequency penalties from the item's count table */
  GC_L_DEVICE_BIAS = 1u << 12,
  GC_L_DEVICE_LOGPROBS = 1u << 13, /* GC_W_LOGPROBS */
  GC_L_MEDIA_IMAGE = 1u << 14  /* 1.6: gc_encode_media turns images into rows; a step takes them by GC_W_ROWS, positions by GC_W_POSITIONS */
};

/* gc_layout.embd_pool: how a sequence's rows become its one pooled row */
enum { GC_POOL_NONE = 0, GC_POOL_MEAN = 1, GC_POOL_CLS = 2, GC_POOL_LAST = 3 };

typedef struct gc_layout {
  uint32_t size;
  uint32_t flags;              /* GC_L_* */
  uint32_t vocab;
  uint32_t max_cols;           /* most tokens one gc_step accepts across all work items (spec: verify width) */
  uint32_t max_seqs;           /* live sequences (slots); a speculative pair: its target bucket's manifest lanes, never derived from an id */
  uint32_t max_ctx;            /* longest sequence, tokens */
  uint32_t block_size;         /* KV rows per block (paged); max_ctx for slot-contiguous KV */
  uint32_t num_blocks;         /* blocks in the pool */
  uint32_t layers;             /* attention layers with KV */
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t kv_dtype;           /* GC_KV_* */
  uint32_t spec_width;         /* GC_L_SPEC: columns of one verify */
  uint32_t feat_width;         /* floats per token row of the tap features (0: no taps) */
  uint64_t kv_bytes;           /* device bytes of the KV pool; from pack minor 6 every paged device row of the open buckets'
                                  state_groups (K/V and any other per-token cache, such as an index) */
  uint64_t state_bytes;        /* device bytes of recurrent state per sequence (0: none) */
  uint64_t device_bytes;       /* total device bytes held by the handle */
  uint32_t state_pages;        /* 1.1: pages beyond num_blocks (ids num_blocks .. num_blocks + state_pages - 1) that only
                                  gc_copy_blocks addresses: snapshots of a page pack's pages; 0 for a paged pack */
  uint32_t pad1;
  uint32_t embd_dim;           /* 1.2, GC_L_EMBED: floats per pooled row */
  uint32_t embd_pool;          /* 1.2, GC_L_EMBED: GC_POOL_* */
  uint32_t enc_frames;         /* 1.2, GC_L_SEQ2SEQ: most frames one gc_encode takes */
  uint32_t enc_feat;           /* 1.2, GC_L_SEQ2SEQ: floats per frame */
  uint32_t n_graph_buckets;    /* 1.3: ascending column ladder captured as graphs (0: runtime-internal) */
  uint32_t graph_buckets[16];  /* 1.3: valid entries [0 .. n_graph_buckets - 1] */
  uint32_t pad2;
  uint32_t pos_dims;           /* 1.6: rope position dims a GC_W_POSITIONS item gives per token (1; 3 for t, h, w sections) */
  uint32_t rows_dim;           /* 1.6, GC_L_MEDIA_IMAGE: values per supplied row and per deepstack level */
  uint32_t deepstack;          /* 1.6, GC_L_MEDIA_IMAGE: levels after the input row (level k is added after decoder layer k) */
  uint32_t pad3;
  uint64_t host_bytes;         /* 1.6: host bytes the handle pins or maps (tables kept off the device, e.g. a hashed n-gram embedding);
                                  at most the host rows of its buckets' state_groups; 0: none */
} gc_layout;

GC_API int gc_layout_get(gc_handle *h, gc_layout *out);

/* gc_work.flags */
enum {
  GC_W_GREEDY = 1u << 0,       /* every wanted row is an unmasked argmax: tokens may be returned instead of logits */
  GC_W_SPEC = 1u << 1,         /* a decode the library may advance by a whole speculative round (GC_L_SPEC) */
  GC_W_FEATS = 1u << 2,        /* also return the tap features of every token row */
  GC_W_SAMPLE = 1u << 3,       /* 1.3: sample wanted rows on device via temperature/top_p/top_k/seed/step_idx into out->tokens */
  GC_W_BITMASK = 1u << 4,      /* 1.3: apply packed LSB-first uint32 bitmask before argmax or sampling */
  GC_W_PREV_TOKEN = 1u << 5,   /* 1.3, GC_L_ASYNC: 1-token decode reads tokens[0] from device last_token[sid] of prior step */
  GC_W_REJECT = 1u << 6,       /* 1.4, with GC_W_SPEC and GC_W_SAMPLE: this item's round accepts its drafts by rejection sampling (its
                                  tokens are distributed as the target's); clear: exact (each token is the target's own seeded sample).
                                  Read per item, in a batch of any size up to max_seqs, mixed with exact items; it overrides an accept=
                                  in the open policy. Set only where the target bucket lists the rule in spec_caps.accept */
  GC_W_EDITS = 1u << 7,        /* 1.5, with GC_W_GREEDY or GC_W_SAMPLE, want <= 1, no GC_W_SPEC: the row is edited before its argmax
                                  or sample as the reference host sampler does (min_p .. bias below); a field left zero is no edit */
  GC_W_LOGPROBS = 1u << 8,     /* 1.5, GC_L_DEVICE_LOGPROBS, want <= 1: the row's token's log-probability and the top `logprobs` ones,
                                  of the raw logits (before mask and edits), to gc_step_out.logprobs */
  GC_W_ROWS = 1u << 9,         /* 1.6, GC_L_MEDIA_IMAGE, no GC_W_SPEC: tokens row_at[i] take rows[i] instead of their token embedding */
  GC_W_POSITIONS = 1u << 10    /* 1.6, no parents: token i runs rope at positions[d * n_tokens + i] in each dim d < pos_dims (its KV row
                                  stays pos + i); clear: at pos + i + rope_delta in every dim */
};

/* One sequence's tokens for a step: a decode (1 token), a prefill chunk (n tokens), or a spec verify (anchor and
 * drafts as a chain, or a tree when parents is set). Token i writes KV row pos + i and runs RoPE and attention at
 * position pos + depth(i) (depth: 0 for a parent of -1, else depth(parent) + 1; a chain has depth i); it attends to
 * rows < pos and to its ancestors' rows. gc_commit then moves row base + path[j] to base + j. Rows do not depend on
 * the rest of the batch (batch invariance). */
typedef struct gc_work {
  uint32_t size;
  uint32_t flags;              /* GC_W_* */
  uint64_t sid;                /* sequence id, stable while the sequence lives */
  uint32_t pos;                /* first KV row of tokens[0] */
  uint32_t n_tokens;
  const int32_t *tokens;       /* n_tokens */
  const int32_t *parents;      /* n_tokens, parent index of each token (-1: the cached prefix); NULL: a chain */
  const uint32_t *blocks;      /* block table covering rows 0 .. pos + n_tokens - 1 (paged KV); NULL otherwise */
  uint32_t n_blocks;
  uint32_t want;               /* logits or argmax rows wanted: those of the last `want` tokens */
  /* 1.3: device sampling and packed bitmask fields (read only when size covers them and GC_W_SAMPLE/GC_W_BITMASK set) */
  float temperature;           /* > 0: device top-k/top-p sample; 0 with GC_W_BITMASK: device masked argmax */
  float top_p;                 /* in (0, 1] */
  uint32_t top_k;              /* 0 = no top-k cutoff */
  uint32_t bitmask_words;      /* ceil(vocab / 32) uint32 words per wanted row */
  uint64_t seed;               /* splitmix64 seed */
  uint64_t step_idx;           /* starting token index (wanted row r uses splitmix64(seed, step_idx + r)) */
  const uint32_t *bitmask;     /* [want * bitmask_words], LSB-first bit t = allowed(token t) */
  /* 1.5, GC_W_EDITS (no flat form: a step with them uses work), in this order on float32: bias[i] added to bias_tokens[i]; each
   * count_tokens[i] divided by repetition_penalty if positive, else multiplied; frequency_penalty * counts[i] and presence_penalty
   * (counts[i] > 0) subtracted; at a sample, min_p keeps tokens whose probability is at least min_p times the most likely one's. */
  float min_p;                 /* 0: none */
  float repetition_penalty;    /* 0 or 1: none */
  float presence_penalty;
  float frequency_penalty;
  uint32_t n_counts;
  uint32_t n_bias;
  const int32_t *count_tokens; /* [n_counts] every distinct token of the sequence so far (prompt and output) */
  const uint32_t *counts;      /* [n_counts] its occurrences in the output (0: the prompt only) */
  const int32_t *bias_tokens;  /* [n_bias] distinct */
  const float *bias;           /* [n_bias] */
  uint32_t logprobs;           /* GC_W_LOGPROBS: top n, at most GC_LOGPROBS_MAX */
  uint32_t pad3;
  /* 1.6 (no flat form: a step with them uses work) */
  uint32_t n_rows;             /* GC_W_ROWS */
  int32_t rope_delta;          /* added to every rope position of a token without GC_W_POSITIONS (a decode after media) */
  const uint32_t *row_at;      /* [n_rows] ascending token indices within this item */
  const uint16_t *rows;        /* [n_rows, rows_dim * (1 + deepstack)] float16 on the host: the input row, then each deepstack level */
  const int32_t *positions;    /* GC_W_POSITIONS: [pos_dims, n_tokens] */
} gc_work;

#define GC_LOGPROBS_MAX 20

/* 1.3, GC_L_FLAT: contiguous SoA/CSR representation of a whole batch (avoids per-sequence pointer chasing). */
typedef struct gc_batch_flat {
  uint32_t size;
  uint32_t n_seqs;
  uint32_t total_tokens;
  uint32_t total_blocks;
  uint32_t bitmask_words;      /* ceil(vocab / 32) when bitmasks != NULL, else 0 */
  uint32_t pad0;
  const uint64_t *sids;        /* [n_seqs] */
  const uint32_t *flags;       /* [n_seqs] GC_W_* */
  const uint32_t *pos;         /* [n_seqs] */
  const uint32_t *want;        /* [n_seqs] */
  const uint32_t *tok_offsets; /* [n_seqs + 1] CSR offsets into tokens/parents */
  const int32_t *tokens;       /* [total_tokens] */
  const int32_t *parents;      /* [total_tokens], or NULL if every sequence is a chain */
  const uint32_t *blk_offsets; /* [n_seqs + 1] CSR offsets into blocks, or NULL if unpaged */
  const uint32_t *blocks;      /* [total_blocks], or NULL if unpaged */
  /* Optional SoA sampling arrays (NULL when no sequence sets GC_W_SAMPLE) */
  const float *temperature;    /* [n_seqs] */
  const float *top_p;          /* [n_seqs] */
  const uint32_t *top_k;       /* [n_seqs] */
  const uint64_t *seed;        /* [n_seqs] */
  const uint64_t *step_idx;    /* [n_seqs] */
  /* Optional packed bitmasks for wanted rows with GC_W_BITMASK: [total_want * bitmask_words], or NULL */
  const uint32_t *bitmasks;
} gc_batch_flat;

/* gc_step_in.flags */
enum {
  GC_S_HOST_LOGITS = 1u << 0,  /* copy float32 logits to the caller's host buffer instead of exposing a device ptr */
  GC_S_NORMALIZE = 1u << 1,    /* 1.2, gc_embed: each row L2 normalized (sum of squares in double, as llama.cpp common_embd_normalize) */
  GC_S_FLAT = 1u << 2          /* 1.3, GC_L_FLAT: read batch from `flat` instead of `work`/`n_work` */
};

typedef struct gc_step_in {
  uint32_t size;
  uint32_t flags;              /* GC_S_* */
  const gc_work *const *work;  /* n_work items (ignored when GC_S_FLAT is set) */
  uint32_t n_work;
  uint32_t pad;
  uint32_t pad_cols;           /* 1.3: optional target bucket column count (0: runtime picks ceil_bucket) */
  uint32_t pad1;
  const gc_batch_flat *flat;   /* 1.3, GC_S_FLAT: contiguous SoA/CSR batch */
} gc_step_in;

typedef struct gc_step_out {
  uint32_t size;
  uint32_t n_rows;             /* rows produced: sum of want, or the tokens of every item for a spec round */
  /* Greedy: tokens, concatenated in work order; counts[i] = tokens of item i (want, or 1..spec_width for a round).
   * The caller provides tokens/counts with capacities; if too small GC_E_CAPACITY is returned and n_rows is set. */
  int32_t *tokens;
  uint32_t tokens_cap;
  uint32_t pad0;
  uint32_t *counts;            /* n_work entries */
  /* Not greedy: float32 [n_rows, vocab] in work order, either copied to `logits` (GC_S_HOST_LOGITS, capacity in
   * floats in logits_cap) or left on the device: logits_dev, valid until the next step on this handle. */
  float *logits;
  uint64_t logits_cap;
  uint64_t logits_dev;         /* CUDA device pointer (CUdeviceptr) */
  /* GC_W_FEATS: float32 [token rows of those items, feat_width] to `feats` (host), capacity in floats. */
  float *feats;
  uint64_t feats_cap;
  /* 1.5, GC_W_LOGPROBS: per produced row (work order) 1 + GC_LOGPROBS_MAX floats to logprobs (its token's log-probability, then the
   * top n descending, ties by ascending id) and GC_LOGPROBS_MAX ids to logprob_tokens; capacity in rows. Other rows are not written. */
  float *logprobs;
  int32_t *logprob_tokens;
  uint64_t logprobs_cap;
} gc_step_out;

/* Runs the items as one step: decode, chunked prefill, spec verify or a spec round, by the items' shapes. */
GC_API int gc_step(gc_handle *h, const gc_step_in *in, gc_step_out *out);

/* 1.3, GC_L_ASYNC only: enqueue a step into the handle's FIFO queue (depth <= 2) and synchronize the oldest in-flight
 * step. The caller must keep out's buffers alive until the matching gc_step_wait returns; input pointers in `in` need
 * only stay valid until gc_step_begin returns. Exported only by a library that can report GC_L_ASYNC. */
GC_API int gc_step_begin(gc_handle *h, const gc_step_in *in, gc_step_out *out);
GC_API int gc_step_wait(gc_handle *h, gc_step_out *out);

/* 1.3, GC_L_DEVICE_SAMPLE RNG contract: matches sampling.py mix(seed, idx) and uniform(seed, idx) bit-for-bit. */
static inline uint64_t gc_splitmix64(uint64_t seed, uint64_t idx) {
  uint64_t z = seed + (idx + 1ull) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static inline double gc_uniform(uint64_t seed, uint64_t idx) {
  return (double)(gc_splitmix64(seed, idx) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct gc_embed_out {
  uint32_t size;
  uint32_t n_rows;             /* rows written: one per work item */
  float *rows;                 /* host float32 [n_work, embd_dim] in work order */
  uint64_t rows_cap;           /* capacity in floats; too small: GC_E_CAPACITY with n_rows set */
} gc_embed_out;

/* 1.2, GC_L_EMBED only: each item is one whole sequence (pos 0, n_tokens <= max_ctx, want 1, no blocks); its pooled row does not
 * depend on the other items (batch invariance) and nothing is kept between calls. Exported only by a library that can report GC_L_EMBED. */
GC_API int gc_embed(gc_handle *h, const gc_step_in *in, gc_embed_out *out);

/* 1.2, GC_L_SEQ2SEQ only: runs the encoder once over frames (float32 [n_frames, n_feat], n_frames <= enc_frames, n_feat = enc_feat)
 * and writes the cross-attention KV of sid; its decoder steps then read it. Again for a live sid: GC_E_STATE. Exported only by a library
 * that can report GC_L_SEQ2SEQ. */
GC_API int gc_encode(gc_handle *h, uint64_t sid, const float *frames, uint32_t n_frames, uint32_t n_feat);

/* 1.6, GC_L_MEDIA_IMAGE: images (or other media items) of patches -> rows */
typedef struct gc_media_in {
  uint32_t size;
  uint32_t n_items;
  uint32_t patch_dim;          /* floats per patch: 3 * temporal_patch * patch^2 of the encode bucket's io.in (else GC_E_ARG) */
  uint32_t pad;
  const uint32_t *grid;        /* [n_items, 3] t, h, w patches of each item (h and w multiples of io.in merge, else GC_E_ARG) */
  const float *patches;        /* [sum of t * h * w, patch_dim] in item order; at most the bucket's max_patches */
} gc_media_in;

typedef struct gc_media_out {
  uint32_t size;
  uint32_t n_rows;             /* rows written: sum of t * h * w / merge^2 (the rows needed on GC_E_CAPACITY) */
  uint16_t *rows;              /* host float16 [n_rows, rows_dim * (1 + deepstack)] in item order, as gc_work.rows takes them */
  uint64_t rows_cap;           /* capacity in rows */
} gc_media_out;

/* An item's rows depend only on its own patches (batch invariance); nothing is kept between calls. */
GC_API int gc_encode_media(gc_handle *h, const gc_media_in *in, gc_media_out *out);

/* Tree verify commit: keeps the rows of `path` (indices into the last verify's tokens) as the sequence's rows
 * base .. base + n - 1. A chain backend accepts only the identity path. */
GC_API int gc_commit(gc_handle *h, uint64_t sid, uint32_t base, const uint32_t *path, uint32_t n);

/* Copies block src into block dst for each pair (src[i] -> dst[i]): KV rows of a paged pack, the whole page (KV rows, window
 * ring, recurrent state) of a page pack. */
GC_API int gc_copy_blocks(gc_handle *h, const uint32_t *src, const uint32_t *dst, uint32_t n);

/* 1.1, GC_L_BOUNDED only: copy a sequence's bounded state (window rings, recurrent state; not its KV blocks) into snapshot page
 * snap (0 .. gc_layout.state_pages - 1), or back into a sequence's slot (assigned on first contact; the next step then runs at the
 * snapshot's position). Exact only at the position the snapshot was taken. GC_E_ARG on a library without GC_L_BOUNDED. */
GC_API int gc_state_save(gc_handle *h, uint64_t sid, uint32_t snap);
GC_API int gc_state_restore(gc_handle *h, uint32_t snap, uint64_t sid);

/* PROPOSED (after 1.8; not in GC_ABI_MINOR, no runtime exports it yet): in-place weight update for RL rollouts that follow a trainer.
 * A runtime that implements it exports gc_update_weights and sets the proposed gc_layout.flags bit 15, GC_L_WEIGHT_UPDATE; the engine's gc-c
 * backend refuses an update, typed (Refused), until then.
 *   gc_update_weights(h, weights, n_weights, out_sha256): replaces the weights of the open handle with the tensors of these files
 *     (paths as gc_open_params.weights takes them, the target's files only; a pair's drafter keeps its own).
 *   Caller: no step in flight and no live sequence (every sid gc_release'd), else GC_E_STATE; it drops its prefix cache, since every KV
 *     row, snapshot page and device-side state was computed with the old weights and is meaningless after the call.
 *   Library: every tensor is matched by name against the layout the handle opened with, same shape and same dtype or quant format
 *     (the manifest's); a missing, extra or differing tensor is GC_E_WEIGHTS naming it, and the old weights stay in use (stage the new
 *     ones, then swap: all or nothing). Kernels, scratch, KV pool and graphs are kept: no reopen of the pack.
 *   *out_sha256 (32 bytes): sha256 over the loaded tensors in sorted name order, each as name, shape, format label, bytes; the engine
 *     records it as the policy's hash. Numerics are those of the opened bucket: a step after the call is as if opened with these weights. */
GC_API int gc_update_weights(gc_handle *h, const char *const *weights, uint32_t n_weights, uint8_t out_sha256[32]);

/* Releases a sequence's slot, recurrent state and spec state. Unknown sid is not an error. */
GC_API int gc_release(gc_handle *h, uint64_t sid);

GC_API const char *gc_last_error(gc_handle *h);

/* Frees everything the handle holds. NULL is accepted. */
GC_API void gc_close(gc_handle *h);

/* Pricing (optional symbols; a library without them is ranked by the loader's fallback). gc_probe measures the cost constants of a
 * device once (an opaque blob the library's own cost model reads; it may launch bounded probe kernels, never touches a handle's KV
 * or weights); GC_E_CAPACITY sets *size. gc_price is host math only: the predicted step of one bucket of this pack on the device the
 * constants describe. The loader caches the blob by device uuid, driver and manifest sha. Neither needs a handle. */
GC_API int gc_probe(int device, void *constants, uint64_t cap, uint64_t *size);
GC_API int gc_price(const void *constants, uint64_t size, const char *bucket_id, double *step_us);

#ifdef __cplusplus
}
#endif
#endif
