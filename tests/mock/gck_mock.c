/* Mock libgck: the whole gc.h ABI 1.8 (or 1.2 with -DGC_MOCK_ABI_12) on the CPU, deterministic, no model. Logits are a
 * hash of the KV rows a sequence sees (same function as tests/conftest.py), so a wrong block table, stale row, wrong
 * tree path, or broken GC_W_PREV_TOKEN changes tokens. A step with prefill items costs PREFILL_US once (a runtime that batches
 * prefill), or once per prefill item with GCK_MOCK_SERIAL_PREFILL (one that serializes it), so pack check's TTFT cell can time it;
 * with GCK_MOCK_DECODE_US a step with decode items costs that once, or once per decode item with GCK_MOCK_SERIAL_DECODE (a serial
 * loop), so its decode cell can time it. The device is a timeline: gc_step_begin queues a step's cost behind the one in flight and
 * returns, gc_step_wait sleeps until it is done, and gck_mock_idle_s counts the seconds the device had nothing queued. A pair serves
 * GCK_MOCK_SPEC_LANES streams (default 1), each in its own slot, and reads GC_W_PREV_TOKEN at the slot's own position. With
 * GCK_MOCK_SEQ2SEQ a handle is an encoder-decoder (gc.h 1.2): gc_encode hashes a sequence's frames into every row it reads;
 * GCK_MOCK_SAMPLE_SKEW draws a device sample one step late (a device sampler off the host's contract); GCK_MOCK_EDIT_SKEW drops a row's logit bias
 * (1.5 device edits off the host's); GCK_MOCK_ROW0 has every row of a step after the first read its state, GCK_MOCK_BATCH_NOISE moves a
 * batch's logits by under a step of their grid (tolerance numerics). 1.6 images: gc_encode_media hashes each item's patches into its rows; a KV row also folds a
 * supplied row's hash and its rope positions when they differ from its row position. */
#define _POSIX_C_SOURCE 200112L
#include <stddef.h>
#include "../../abi/gc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB 53
#define FEAT 4
#define BSZ 4
#define NBLK (getenv("GCK_MOCK_NBLK") ? atoi(getenv("GCK_MOCK_NBLK")) : 64)   /* the pool in blocks; a larger one holds a long prompt */
#define MAXSEQ 64
#define SPECW 4
#define SPECCTX 200
#define MAX_Q 2
#define PREFILL_US 5000
#define POS_DIMS 3
#define ROWS_DIM 2
#define DEEPSTACK 1
#define MEDIA_PATCH 6
#define MEDIA_MERGE 2
#define MEDIA_MAX_PATCHES 1024

typedef unsigned __int128 u128;

typedef struct {
  uint64_t sid;
  uint32_t nb;
  uint32_t *blocks;
  int32_t last_tok;
  int has_last;
  int used;
  int after_chunk;   /* its last item was a prompt chunk that wanted no row */
  int hit;           /* its first item started on rows it did not write: a prefix cache hit */
  uint64_t enc;      /* GCK_MOCK_SEQ2SEQ: a hash of the frames gc_encode took for it, folded into its rows */
} seqent;

typedef struct {
  int used;
  int dev_tok;
  uint32_t n_work;
  uint32_t n_rows;
  uint32_t n_frows;
  uint32_t counts[MAXSEQ];
  int32_t *tokens;
  uint32_t tokens_cap;
  float *logits;
  uint64_t logits_cap;
  float *feats;
  uint64_t feats_cap;
  float *lp;     /* 1.5 logprobs rows, as gc_step_out's */
  int32_t *lpt;
  uint64_t lp_cap;
  double done;   /* when the device finishes it */
} async_slot;

struct gc_handle {
  int spec;
  uint32_t nblk;
  int32_t *tok;
  int64_t *rpos;
  uint64_t *emb;   /* 1.6: a supplied row's hash (0: the token's embedding) */
  int64_t *rope;   /* 1.6: a hash of the row's rope positions (-1: its row position in every dim) */
  seqent seqs[MAXSEQ];
  int policy_reject;                        /* the open policy said accept=rejection */
  int bad;                                  /* it opened bucket GCK_MOCK_BAD_BUCKET: its pair's rows are wrong */
  int32_t buf[MAXSEQ][SPECCTX], sbuf[4][SPECCTX];   /* a pair's stream per slot (rows kept past release); sbuf: snapshot pages (GCK_MOCK_SPEC_STATE) */
  uint32_t nbuf[MAXSEQ], rounds, snb[4];
  double busy, idle, cost;   /* device timeline: busy until, seconds idle between steps, the cost of the step just run */
  async_slot q[MAX_Q];
  int q_head, q_tail, q_len;
  char err[256];
};

static char open_err[256];

static uint64_t fold(uint64_t h, int64_t t, int64_t p) {
  return (uint64_t)(((u128)h * 1000003u + (u128)t * 31 + (u128)p) % ((u128)1 << 61));
}

/* One KV row into a hash: its token at its position, then a supplied row and rope positions that differ from the position. */
static uint64_t fold_row(const gc_handle *h, uint64_t hh, uint32_t s, int64_t p) {
  hh = fold(hh, h->tok[s], p);
  if (h->emb[s]) hh = fold(hh, (int64_t)h->emb[s], -1);
  return h->rope[s] >= 0 ? fold(hh, h->rope[s], -2) : hh;
}

/* The rope key of a token at positions q[0..POS_DIMS) whose row position is p: -1 when every dim is p. */
static int64_t rope_key(const int64_t *q, int64_t p) {
  uint64_t x = 5;
  int same = 1;
  for (int d = 0; d < POS_DIMS; d++) { x = fold(x, q[d], d); same &= q[d] == p; }
  return same ? -1 : (int64_t)x;
}

static float rowv(uint64_t h, int v) {
  return (float)(((uint64_t)v * 2654435761ull + (h % 1000003u) * 40503u) % 1009u) / 90.0f;
}

static int argmax_masked(const float *lg, const uint32_t *mask, uint32_t mwords) {
  for (int v = 0; v < VOCAB; v++) if (isnan(lg[v])) return -1;
  int best = -1;
  float bv = -INFINITY;
  for (int v = 0; v < VOCAB; v++) {
    if (mask && ((uint32_t)(v >> 5) >= mwords || !((mask[v >> 5] >> (v & 31)) & 1u))) continue;
    float x = lg[v];
    if (best < 0 || x > bv) { bv = x; best = v; }
  }
  if (best < 0 || bv == -INFINITY) return -1;
  if (bv == INFINITY) {
    int any_fin = 0;
    for (int v = 0; v < VOCAB; v++) {
      if (mask && ((uint32_t)(v >> 5) >= mwords || !((mask[v >> 5] >> (v & 31)) & 1u))) continue;
      if (isfinite(lg[v])) { any_fin = 1; break; }
    }
    if (!any_fin) return -1;
  }
  return best;
}

static int sample_row(const float *lg, const uint32_t *mask, uint32_t mwords,
                      float temp, float top_p, uint32_t top_k, float min_p, uint64_t seed, uint64_t step_idx) {
  for (int v = 0; v < VOCAB; v++) if (isnan(lg[v])) return -1;
  float x[VOCAB];
  float xmax = -INFINITY;
  int any_fin = 0;
  for (int v = 0; v < VOCAB; v++) {
    if (mask && ((uint32_t)(v >> 5) >= mwords || !((mask[v >> 5] >> (v & 31)) & 1u))) {
      x[v] = -INFINITY;
    } else {
      x[v] = lg[v];
      if (x[v] > xmax) xmax = x[v];
      if (isfinite(x[v])) any_fin = 1;
    }
  }
  if (xmax == -INFINITY || (xmax == INFINITY && !any_fin)) return -1;
  if (temp <= 0.0f) return argmax_masked(lg, mask, mwords);
  float z[VOCAB];
  int ord[VOCAB];
  for (int v = 0; v < VOCAB; v++) { z[v] = x[v] / temp; ord[v] = v; }
  /* Stable descending insertion sort by z[v], ties broken by ascending token id */
  for (int i = 1; i < VOCAB; i++) {
    int id = ord[i];
    float zv = z[id];
    int j = i - 1;
    while (j >= 0 && z[ord[j]] < zv) { ord[j + 1] = ord[j]; j--; }
    ord[j + 1] = id;
  }
  double e[VOCAB], s = 0.0, z0 = (double)z[ord[0]];
  for (int i = 0; i < VOCAB; i++) {
    e[i] = isinf(z[ord[i]]) && z[ord[i]] < 0 ? 0.0 : exp((double)z[ord[i]] - z0);
    s += e[i];
  }
  double c[VOCAB], acc = 0.0;
  int k = VOCAB;
  for (int i = 0; i < VOCAB; i++) {
    double q = e[i] / s;
    if (k == VOCAB && acc >= (double)top_p) k = i;
    acc += q;
    c[i] = acc;
  }
  if (top_k > 0 && (int)top_k < k) k = (int)top_k;
  while (k > 1 && e[k - 1] < (double)min_p) k--;   /* e descends from 1: min_p keeps a prefix */
  if (k < 1) k = 1;
  double u = gc_uniform(seed, step_idx);
  double target = u * c[k - 1];
  int j = k - 1;
  for (int i = 0; i < k; i++) {
    if (c[i] >= target) { j = i; break; }
  }
  return ord[j];
}

/* One rejection-sampled row: a drafter proposes d from q (the target's p flattened, q ~ p^1/5), kept with probability min(1, p/q),
 * else redrawn from max(0, p - q) normalized, so the token is distributed as p; broken redraws from p instead (the residual bug). */
static int reject_row(const float *lg, float temp, uint64_t seed, uint64_t idx, int broken) {
  double p[VOCAB], q[VOCAB], r[VOCAB], sp = 0, sq = 0, sr = 0, m = lg[0];
  for (int v = 1; v < VOCAB; v++) if (lg[v] > m) m = lg[v];
  for (int v = 0; v < VOCAB; v++) { p[v] = exp((lg[v] - m) / temp); q[v] = exp((lg[v] - m) / (5 * temp)); sp += p[v]; sq += q[v]; }
  int d = VOCAB - 1;
  double u = gc_uniform(seed ^ 0xd2af7, idx) * sq;
  for (int v = 0; v < VOCAB; v++) if ((u -= q[v]) <= 0) { d = v; break; }
  if (gc_uniform(seed ^ 0xacce97, idx) * (q[d] / sq) < p[d] / sp) return d;
  for (int v = 0; v < VOCAB; v++) { r[v] = broken ? p[v] / sp : fmax(0, p[v] / sp - q[v] / sq); sr += r[v]; }
  u = gc_uniform(seed, idx) * sr;
  for (int v = 0; v < VOCAB; v++) if ((u -= r[v]) <= 0) return v;
  return VOCAB - 1;
}

static int fail(gc_handle *h, int code, const char *m) {
  snprintf(h ? h->err : open_err, 256, "%s", m);
  return code;
}

GC_API uint32_t gc_abi_version(void) {
#ifdef GC_MOCK_ABI_12
  return (1u << 16) | 2u;
#else
  return GC_ABI_VERSION;
#endif
}

static uint32_t last_state_pages;   /* the snapshot pages the last gc_open was asked for (a test reads it) */
GC_API uint32_t gck_mock_last_state_pages(void) { return last_state_pages; }

/* 1.8: each open's mesh blob is recorded (a test reads them back; opens may run on several threads) */
#define MESH_LOG 16
static char mesh_log[MESH_LOG][4097];
static int mesh_n;
GC_API int gck_mock_mesh_count(void) { return mesh_n; }
GC_API const char *gck_mock_mesh_blob(int i) { return i >= 0 && i < mesh_n && i < MESH_LOG ? mesh_log[i] : NULL; }
GC_API void gck_mock_mesh_reset(void) { mesh_n = 0; }

GC_API int gc_open(const gc_open_params *p, gc_handle **out) {
  *out = NULL;
  if (!p || p->size < sizeof(uint32_t) * 2 || !p->pack_dir || !out) return fail(NULL, GC_E_ARG, "bad params");
  if (p->size >= offsetof(gc_open_params, mesh_len) + sizeof p->mesh_len && (p->mesh || p->mesh_len)) {   /* the tail is read only when size covers it */
    if (!p->mesh || p->mesh_len < 1 || p->mesh_len > 4096) return fail(NULL, GC_E_ARG, "mesh pointer and mesh_len (1..4096) go together");
    int i = __atomic_fetch_add(&mesh_n, 1, __ATOMIC_SEQ_CST);
    if (i < MESH_LOG) memcpy(mesh_log[i], p->mesh, p->mesh_len), mesh_log[i][p->mesh_len] = 0;
  }
  char path[4096];
  snprintf(path, sizeof path, "%s/manifest.json", p->pack_dir);
  FILE *f = fopen(path, "rb");
  if (!f) return fail(NULL, GC_E_MANIFEST, "no manifest.json");
  fclose(f);
  if (p->n_weights < 1 || !p->weights) return fail(NULL, GC_E_WEIGHTS, "no weights");
  for (uint32_t i = 0; i < p->n_weights; i++)
    if (!p->weights[i]) continue;
    else if (!(f = fopen(p->weights[i], "rb"))) return fail(NULL, GC_E_WEIGHTS, "weights unreadable");
    else fclose(f);
  int spec = (p->flags & GC_OPEN_SPEC) != 0;
  last_state_pages = p->state_pages;
  if (p->n_buckets < 1 || (spec && p->n_buckets != 2)) return fail(NULL, GC_E_ARG, "buckets");
  if (p->pool_blocks > NBLK) return fail(NULL, GC_E_ARG, "pool_blocks above the pack's maximum");
  gc_handle *h = calloc(1, sizeof *h);
  h->spec = spec;
  h->policy_reject = p->spec_policy && strstr(p->spec_policy, "accept=rejection");
  for (uint32_t i = 0; i < p->n_buckets && getenv("GCK_MOCK_BAD_BUCKET"); i++) h->bad |= p->buckets[i] && !strcmp(p->buckets[i], getenv("GCK_MOCK_BAD_BUCKET"));
  h->nblk = p->pool_blocks ? p->pool_blocks : NBLK;
  h->tok = calloc(NBLK * BSZ, sizeof(int32_t));
  h->rpos = malloc(NBLK * BSZ * sizeof(int64_t));
  h->emb = calloc(NBLK * BSZ, sizeof(uint64_t));
  h->rope = malloc(NBLK * BSZ * sizeof(int64_t));
  for (int i = 0; i < NBLK * BSZ; i++) h->rpos[i] = h->rope[i] = -1;
  *out = h;
  return GC_OK;
}

/* The most tokens one step runs (rt.cu: tokens > maxcols is ARG); GCK_MOCK_MAX_COLS narrows it. */
static uint32_t max_cols(void) {
  const char *e = getenv("GCK_MOCK_MAX_COLS");
  return e ? (uint32_t)atoi(e) : 4096;
}

static uint32_t spec_lanes(void) {
  const char *e = getenv("GCK_MOCK_SPEC_LANES");
  int n = e ? atoi(e) : 1;
  return n < 1 ? 1 : n > MAXSEQ ? MAXSEQ : (uint32_t)n;
}

GC_API int gc_layout_get(gc_handle *h, gc_layout *o) {
  if (!h || !o || o->size < 8) return GC_E_ARG;
  gc_layout l;
  memset(&l, 0, sizeof l);
  l.size = sizeof l;
  l.flags = GC_L_DEVICE_ARGMAX | (h->spec ? GC_L_SPEC : GC_L_PAGED) |
            ((!h->spec && getenv("GCK_MOCK_BOUNDED")) || (h->spec && getenv("GCK_MOCK_SPEC_STATE")) ? GC_L_BOUNDED : 0);
#ifndef GC_MOCK_ABI_12
  if (h->spec && getenv("GCK_MOCK_SPEC")) l.flags |= GC_L_DEVICE_SAMPLE;
  l.flags |= GC_L_ASYNC;
  if (h->spec) l.flags |= GC_L_DEVICE_BITMASK;   /* rt.cu: a pair's plain rows take a bitmask */
  if (!h->spec) {
    l.flags |= GC_L_DEVICE_SAMPLE | GC_L_DEVICE_BITMASK | GC_L_FLAT | GC_L_DEVICE_MIN_P | GC_L_DEVICE_PENALTY | GC_L_DEVICE_BIAS |
               GC_L_DEVICE_LOGPROBS | GC_L_MEDIA_IMAGE;
    l.pos_dims = POS_DIMS;
    l.rows_dim = ROWS_DIM;
    l.deepstack = DEEPSTACK;
    l.n_graph_buckets = 4;
    l.graph_buckets[0] = 1;
    l.graph_buckets[1] = 2;
    l.graph_buckets[2] = 4;
    l.graph_buckets[3] = 8;
  }
#endif
  l.vocab = VOCAB;
  l.max_cols = max_cols();
  l.layers = 1;
  l.kv_heads = 1;
  l.head_dim = 1;
  l.kv_dtype = getenv("GCK_MOCK_KV_DTYPE") ? (uint32_t)atoi(getenv("GCK_MOCK_KV_DTYPE")) : getenv("GCK_MOCK_KV_FP8") ? GC_KV_FP8 : GC_KV_F16;   /* a value past the enum: a format only the pack names */
  l.feat_width = FEAT;
  if (h->spec) {
    l.max_seqs = spec_lanes();
    l.max_ctx = SPECCTX;
    l.block_size = SPECCTX;
    l.num_blocks = (getenv("GCK_MOCK_SPEC_STATE") ? 6 : 1) + l.max_seqs - 1;   /* room for a live turn beside two conversations' snapshots */
    l.state_pages = getenv("GCK_MOCK_SPEC_STATE") ? (strcmp(getenv("GCK_MOCK_SPEC_STATE"), "2") ? 4 : 2) : 0;   /* "2": too few to keep a turn past another */
    l.spec_width = SPECW;
  } else {
    l.max_seqs = MAXSEQ;
    l.block_size = BSZ;
    l.num_blocks = h->nblk;
    l.max_ctx = h->nblk * BSZ;
  }
  if (!h->spec && getenv("GCK_MOCK_SEQ2SEQ")) {
    l.flags |= GC_L_SEQ2SEQ;
    l.enc_frames = 8;
    l.enc_feat = 3;
  }
  /* the toy kv group's K + V (4 B a token), plus an index cache of 1 B per GCK_MOCK_INDEX tokens when it is set */
  uint64_t tok = (uint64_t)l.num_blocks * l.block_size;
  l.kv_bytes = tok * 4 + (getenv("GCK_MOCK_INDEX") ? tok / strtoull(getenv("GCK_MOCK_INDEX"), NULL, 10) : 0);
  if (h->spec && getenv("GCK_MOCK_DRAFT_KV")) l.kv_bytes += tok * strtoull(getenv("GCK_MOCK_DRAFT_KV"), NULL, 10);   /* a pair: its drafter's paged K/V */
  l.host_bytes = getenv("GCK_MOCK_HOST_BYTES") ? strtoull(getenv("GCK_MOCK_HOST_BYTES"), NULL, 10) : 0;
  if (getenv("GCK_MOCK_STATE_BYTES")) l.state_bytes = strtoull(getenv("GCK_MOCK_STATE_BYTES"), NULL, 10);
  uint32_t n = o->size < sizeof l ? o->size : sizeof l;
  memcpy(o, &l, n);
  o->size = n;
  return GC_OK;
}

static seqent *seq_of(gc_handle *h, uint64_t sid, int make) {
  seqent *free_ = NULL;
  for (int i = 0; i < MAXSEQ; i++) {
    if (h->seqs[i].used && h->seqs[i].sid == sid) return &h->seqs[i];
    if (!h->seqs[i].used && !free_) free_ = &h->seqs[i];
  }
  if (make && free_) {
    memset(free_, 0, sizeof *free_);
    free_->used = 1;
    free_->sid = sid;
  }
  return make ? free_ : NULL;
}

#define SLOT(e, p) ((e)->blocks[(p) / BSZ] * BSZ + (p) % BSZ)

/* A decode step costs GCK_MOCK_DECODE_US once, or once per item with GCK_MOCK_SERIAL_DECODE. */
static double decode_cost(uint32_t items) {
  const char *e = getenv("GCK_MOCK_DECODE_US");
  return items && e ? atol(e) * 1e-6 * (getenv("GCK_MOCK_SERIAL_DECODE") ? items : 1) : 0;
}

typedef struct {
  uint32_t flags;
  uint64_t sid;
  uint32_t pos;
  uint32_t n_tokens;
  const int32_t *tokens;
  const int32_t *parents;
  const uint32_t *blocks;
  uint32_t n_blocks;
  uint32_t want;
  float temperature;
  float top_p;
  uint32_t top_k;
  uint32_t bitmask_words;
  uint64_t seed;
  uint64_t step_idx;
  const uint32_t *bitmask;
  const gc_work *ext;   /* 1.5 fields: the caller's work when its size covers them */
  const gc_work *media; /* 1.6 fields: likewise */
} item_view;

#ifndef GC_MOCK_ABI_12
/* GC_W_EDITS on a row, in gc.h's order (sampling.py processed() bit for bit on float32). */
static int edit_row(float *x, const gc_work *w) {
  for (uint32_t i = 0; i < w->n_bias; i++) {
    if (w->bias_tokens[i] < 0 || w->bias_tokens[i] >= VOCAB) return 0;
    if (!getenv("GCK_MOCK_EDIT_SKEW")) x[w->bias_tokens[i]] += w->bias[i];
  }
  float r = w->repetition_penalty;
  for (uint32_t i = 0; i < w->n_counts; i++) {
    int t = w->count_tokens[i];
    if (t < 0 || t >= VOCAB) return 0;
    if (r != 0.0f && r != 1.0f) x[t] = x[t] > 0 ? x[t] / r : x[t] * r;
  }
  for (uint32_t i = 0; i < w->n_counts; i++) {
    int t = w->count_tokens[i];
    x[t] -= w->frequency_penalty * (float)w->counts[i];
    if (w->counts[i]) x[t] -= w->presence_penalty;
  }
  return 1;
}

/* GC_W_LOGPROBS: the token's log-probability and the top n of the raw row (log-softmax in double), ties by ascending id. O(n V). */
static void logprob_row(const float *lg, int tok, uint32_t n, float *lp, int32_t *ids) {
  double m = -INFINITY, s = 0.0;
  for (int v = 0; v < VOCAB; v++) if (lg[v] > m) m = lg[v];
  for (int v = 0; v < VOCAB; v++) s += exp((double)lg[v] - m);
  double lse = m + log(s);
  lp[0] = tok >= 0 ? (float)((double)lg[tok] - lse) : NAN;
  int used[VOCAB] = {0};
  for (uint32_t i = 0; i < n && i < VOCAB; i++) {
    int b = -1;
    for (int v = 0; v < VOCAB; v++) if (!used[v] && (b < 0 || lg[v] > lg[b])) b = v;
    used[b] = 1;
    ids[i] = b;
    lp[1 + i] = (float)((double)lg[b] - lse);
  }
}
#endif

static int unpack_items(gc_handle *h, const gc_step_in *in, item_view *iv, uint32_t *out_n) {
#ifndef GC_MOCK_ABI_12
  if ((in->flags & GC_S_FLAT) && in->size >= sizeof(gc_step_in) && in->flat) {
    const gc_batch_flat *f = in->flat;
    if (!f->n_seqs || f->n_seqs > MAXSEQ) return fail(h, GC_E_ARG, "bad flat n_seqs");
    uint32_t r0 = 0;
    for (uint32_t i = 0; i < f->n_seqs; i++) {
      uint32_t ts = f->tok_offsets[i], te = f->tok_offsets[i + 1];
      uint32_t bs = f->blk_offsets ? f->blk_offsets[i] : 0;
      uint32_t be = f->blk_offsets ? f->blk_offsets[i + 1] : 0;
      iv[i].flags = f->flags[i];
      iv[i].sid = f->sids[i];
      iv[i].pos = f->pos[i];
      iv[i].n_tokens = te - ts;
      iv[i].tokens = f->tokens + ts;
      iv[i].parents = f->parents ? f->parents + ts : NULL;
      iv[i].blocks = f->blocks ? f->blocks + bs : NULL;
      iv[i].n_blocks = be - bs;
      iv[i].want = f->want[i];
      iv[i].ext = iv[i].media = NULL;   /* no 1.5 or 1.6 fields in the flat form */
      iv[i].temperature = f->temperature ? f->temperature[i] : 0.0f;
      iv[i].top_p = f->top_p ? f->top_p[i] : 1.0f;
      iv[i].top_k = f->top_k ? f->top_k[i] : 0;
      iv[i].seed = f->seed ? f->seed[i] : 0;
      iv[i].step_idx = f->step_idx ? f->step_idx[i] : 0;
      iv[i].bitmask_words = (iv[i].flags & GC_W_BITMASK) ? f->bitmask_words : 0;
      iv[i].bitmask = ((iv[i].flags & GC_W_BITMASK) && f->bitmasks) ? f->bitmasks + (uint64_t)r0 * f->bitmask_words : NULL;
      r0 += iv[i].want;
    }
    *out_n = f->n_seqs;
    return GC_OK;
  }
#endif
  if (!in->n_work || in->n_work > MAXSEQ || !in->work) return fail(h, GC_E_ARG, "bad n_work");
  for (uint32_t i = 0; i < in->n_work; i++) {
    const gc_work *w = in->work[i];
    iv[i].flags = w->flags;
    iv[i].sid = w->sid;
    iv[i].pos = w->pos;
    iv[i].n_tokens = w->n_tokens;
    iv[i].tokens = w->tokens;
    iv[i].parents = w->parents;
    iv[i].blocks = w->blocks;
    iv[i].n_blocks = w->n_blocks;
    iv[i].want = w->want;
#ifndef GC_MOCK_ABI_12
    iv[i].ext = w->size >= offsetof(gc_work, n_rows) ? w : NULL;
    iv[i].media = w->size >= sizeof(gc_work) ? w : NULL;
#endif
    if (w->size >= offsetof(gc_work, min_p)) {   /* the 1.3 fields */
      iv[i].temperature = w->temperature;
      iv[i].top_p = w->top_p;
      iv[i].top_k = w->top_k;
      iv[i].bitmask_words = w->bitmask_words;
      iv[i].seed = w->seed;
      iv[i].step_idx = w->step_idx;
      iv[i].bitmask = w->bitmask;
    } else {
      iv[i].temperature = 0.0f;
      iv[i].top_p = 1.0f;
      iv[i].top_k = 0;
      iv[i].bitmask_words = 0;
      iv[i].seed = 0;
      iv[i].step_idx = 0;
      iv[i].bitmask = NULL;
    }
  }
  *out_n = in->n_work;
  return GC_OK;
}

/* The refusals of rt.cu step_ (brazer gc/rt/rt.cu, "validate before any launch"), in its order and codes: a flat input; items past the lanes;
 * feats or prev-token items; a round that is not one anchor, one wanted token, device picks and no bitmask; a non-chain verify; a bad
 * block table; tokens out for an item neither greedy nor sampled; a bitmask item without its words; a sequence in a round and another item. */
static int spec_check(gc_handle *h, const gc_step_in *in, const item_view *iv, uint32_t n, int host) {
  if ((in->size >= offsetof(gc_step_in, flat) + sizeof(void *)) && (in->flags & GC_S_FLAT)) return fail(h, GC_E_UNSUPPORTED, "flat batch input");
  if (n > spec_lanes()) return fail(h, GC_E_ARG, "items past the handle's sequences");
  uint64_t toks = 0;
  for (uint32_t i = 0; i < n; i++) toks += iv[i].n_tokens;
  if (toks > max_cols()) return fail(h, GC_E_ARG, "more tokens than max_cols");
  for (uint32_t i = 0; i < n; i++) {
    const item_view *w = &iv[i];
    int sp = (w->flags & GC_W_SPEC) != 0;
    if (!w->n_tokens || !w->tokens || w->want > w->n_tokens) return fail(h, GC_E_ARG, "work item");
    if (w->flags & (GC_W_FEATS | GC_W_PREV_TOKEN)) return fail(h, GC_E_UNSUPPORTED, "feats, prev-token items, or a round on a handle opened without its drafter");
    if (sp && (w->n_tokens != 1 || w->want != 1 || host || (w->flags & GC_W_BITMASK)))
      return fail(h, GC_E_UNSUPPORTED, "a round is one anchor, one wanted token, device picks, no bitmask");
    if (w->parents)
      for (uint32_t j = 0; j < w->n_tokens; j++)
        if (w->parents[j] != (int32_t)j - 1) return fail(h, GC_E_UNSUPPORTED, "a tree verify: this pack verifies chains only");
    if ((uint64_t)w->pos + w->n_tokens > SPECCTX) return fail(h, GC_E_STATE, "rows past max_ctx");
    if (!host && !(w->flags & (GC_W_GREEDY | GC_W_SAMPLE)) && w->want) return fail(h, GC_E_ARG, "tokens out for an item neither greedy nor sampled");
    if ((w->flags & GC_W_BITMASK) && w->want && (!w->bitmask || w->bitmask_words < (VOCAB + 31) / 32)) return fail(h, GC_E_ARG, "a bitmask item without its words");
    for (uint32_t j = 0; j < i; j++)
      if (iv[j].sid == w->sid && ((w->flags | iv[j].flags) & GC_W_SPEC)) return fail(h, GC_E_ARG, "a round's sequence in another item of the step");
  }
  return GC_OK;
}

static int spec_step(gc_handle *h, const gc_step_in *in, gc_step_out *o) {
  const char *mode = getenv("GCK_MOCK_SPEC");   /* sample or reject: a seeded draw per row, a GC_W_REJECT round rejection samples from a
                                                  drafter (reject_p: broken residual); argmax: ignores GC_W_SAMPLE; unset: refuses it */
  if (!in->n_work || !in->work) return fail(h, GC_E_ARG, "bad n_work");
  item_view iv[MAXSEQ];
  uint32_t n_items = 0;
  int host = (in->flags & GC_S_HOST_LOGITS) != 0;
  if (in->n_work > MAXSEQ) return fail(h, GC_E_ARG, "bad n_work");
  int rc = unpack_items(h, in, iv, &n_items);
  if (rc != GC_OK || (rc = spec_check(h, in, iv, n_items, host)) != GC_OK) return rc;
  uint32_t r = 0, rounds = 0;
  for (uint32_t i = 0; i < n_items; i++) {
    const item_view *w = &iv[i];
    int sp = (w->flags & GC_W_SPEC) != 0;
    int samp = (w->flags & GC_W_SAMPLE) && mode && (!strcmp(mode, "sample") || !strncmp(mode, "reject", 6));
    int rej = samp && sp && (getenv("GCK_MOCK_ACCEPT_POLICY") ? h->policy_reject : (w->flags & GC_W_REJECT) != 0);
    if (!host && w->want && !((w->flags & GC_W_GREEDY) || ((w->flags & GC_W_SAMPLE) && mode))) return fail(h, GC_E_UNSUPPORTED, "spec pack runs greedy sequences");
    seqent *e = seq_of(h, w->sid, 1);
    if (!e) return fail(h, GC_E_STATE, "no free slot");
    int at = (int)(e - h->seqs);
    int32_t *buf = h->buf[at];
    uint32_t pos = w->pos;
    if (pos > h->nbuf[at] || pos + w->n_tokens > SPECCTX) return fail(h, GC_E_STATE, "position not contiguous");
    memmove(buf + pos, w->tokens, w->n_tokens * 4);
    h->nbuf[at] = pos + w->n_tokens;
    o->counts[i] = 0;
    if (!w->want) continue;
    uint64_t step = w->step_idx;
    uint32_t n = h->nbuf[at], bad = (uint32_t)h->bad | (!sp && w->n_tokens == 1 && getenv("GCK_MOCK_PLAIN_BAD"));
    uint32_t k = sp ? 1 + (++h->rounds) % SPECW : w->want;   /* a round's kept rows; a plain item's wanted rows */
    rounds += sp;
    if (host ? o->logits_cap < (uint64_t)(r + k) * VOCAB : o->tokens_cap < r + k) { o->n_rows = r + k; return fail(h, GC_E_CAPACITY, "the output holds fewer rows"); }
    uint64_t hh = 7;
    uint32_t p = 0;
    if (!sp) {   /* a plain item: row j of its wanted tail reads the prefix through its own token */
      for (uint32_t j = 0; j < k; j++) {
        uint32_t upto = pos + w->n_tokens - k + j + 1;
        for (; p < upto; p++) hh = fold(hh, buf[p], p);
        float lg[VOCAB];
        for (int v = 0; v < VOCAB; v++) lg[v] = rowv(hh ^ bad, v);
        if (host) { memcpy(o->logits + (uint64_t)(r + j) * VOCAB, lg, sizeof lg); continue; }
        const uint32_t *bm = (w->flags & GC_W_BITMASK) ? w->bitmask : NULL;
        int t = samp ? sample_row(lg, bm, w->bitmask_words, w->temperature, w->top_p, w->top_k, 0.0f, w->seed, step + j) : argmax_masked(lg, bm, w->bitmask_words);
        o->tokens[r + j] = t;
        e->last_tok = t;
        e->has_last = t >= 0;
      }
      o->counts[i] = k;
      r += k;
      continue;
    }
    for (; p < n; p++) hh = fold(hh, buf[p], p);
    hh ^= bad;
    for (uint32_t j = 0; j < k; j++) {
      float lg[VOCAB];
      for (int v = 0; v < VOCAB; v++) lg[v] = rowv(hh, v);
      int t = rej ? reject_row(lg, w->temperature, w->seed, step + j, !strcmp(mode, "reject_p"))
            : samp ? sample_row(lg, NULL, 0, w->temperature, w->top_p, w->top_k, 0.0f, w->seed, step + j) : argmax_masked(lg, NULL, 0);
      o->tokens[r + j] = t;
      hh = fold(hh, t, n + j);
    }
    for (uint32_t j = 0; j + 1 < k; j++) buf[h->nbuf[at]++] = o->tokens[r + j];
    e->last_tok = o->tokens[r + k - 1];
    e->has_last = e->last_tok >= 0;
    o->counts[i] = k;
    r += k;
  }
  o->n_rows = r;
  h->cost = decode_cost(rounds);
  return GC_OK;
}

static int exec_step(gc_handle *h, const gc_step_in *in, gc_step_out *o) {
  if (!h || !in || !o) return GC_E_ARG;
  h->cost = 0;
  if (getenv("GCK_MOCK_DEVICE_FAULT")) return fail(h, GC_E_DEVICE, "an illegal memory access was encountered");   /* a sticky CUDA fault */
  if (h->spec) return spec_step(h, in, o);
#ifndef GC_MOCK_ABI_12
  if (in->size >= sizeof(gc_step_in) && in->pad_cols > 4096) return fail(h, GC_E_ARG, "pad_cols above max_cols");
#endif
  item_view iv[MAXSEQ];
  uint32_t n = 0;
  int rc = unpack_items(h, in, iv, &n);
  if (rc != GC_OK) return rc;
  uint64_t toks = 0;
  for (uint32_t i = 0; i < n; i++) toks += iv[i].n_tokens;
  if (toks > max_cols()) return fail(h, GC_E_ARG, "more tokens than max_cols");
  const char *lm = getenv("GCK_MOCK_LAUNCH_MAX");   /* a launch of more columns cannot get its device memory */
  if (lm && n > (uint32_t)atoi(lm)) return fail(h, GC_E_DEVICE, "launch: out of memory");
  int dev_tok = 1;
  uint32_t rows = 0, frows = 0;
  for (uint32_t i = 0; i < n; i++) {
    const item_view *w = &iv[i];
#ifdef GC_MOCK_ABI_12
    dev_tok &= (w->flags & GC_W_GREEDY) != 0;
#else
    dev_tok &= ((w->flags & (GC_W_GREEDY | GC_W_SAMPLE)) != 0);
#endif
    rows += w->want;
    if (w->flags & GC_W_FEATS) frows += w->n_tokens;
    if (!w->n_tokens || w->want > w->n_tokens || !w->blocks || (uint64_t)w->n_blocks * BSZ < (uint64_t)w->pos + w->n_tokens)
      return fail(h, GC_E_ARG, "bad work item");
    for (uint32_t b = 0; b < w->n_blocks; b++) if (w->blocks[b] >= h->nblk) return fail(h, GC_E_ARG, "block out of pool");
  }
  uint32_t prefills = 0;
  for (uint32_t i = 0; i < n; i++) prefills += iv[i].n_tokens > 1 && iv[i].want <= 1;   /* a prompt chunk, not a verify */
  h->cost = (prefills ? PREFILL_US * 1e-6 * (getenv("GCK_MOCK_SERIAL_PREFILL") ? prefills : 1) : 0) + decode_cost(n - prefills);
  o->n_rows = rows;
  if (dev_tok ? o->tokens_cap < rows : (!(in->flags & GC_S_HOST_LOGITS) || o->logits_cap < (uint64_t)rows * VOCAB))
    return fail(h, GC_E_CAPACITY, "output buffer too small");
  if (frows && o->feats_cap < (uint64_t)frows * FEAT) return fail(h, GC_E_CAPACITY, "feats buffer too small");
#ifndef GC_MOCK_ABI_12
  for (uint32_t i = 0; i < n; i++) {
    const item_view *w = &iv[i];
    if (!(w->flags & (GC_W_EDITS | GC_W_LOGPROBS))) continue;
    if (!w->ext || !dev_tok || w->want > 1 || (w->flags & GC_W_SPEC)) return fail(h, GC_E_ARG, "edits or logprobs: a token row of work 1.5");
    if ((w->flags & GC_W_LOGPROBS) && (o->size < sizeof(gc_step_out) || o->logprobs_cap < rows || w->ext->logprobs > GC_LOGPROBS_MAX))
      return fail(h, GC_E_CAPACITY, "logprobs buffer too small");
  }
  for (uint32_t i = 0; i < n; i++) {
    const item_view *w = &iv[i];
    const gc_work *m = w->media;
    if (!(w->flags & (GC_W_ROWS | GC_W_POSITIONS))) continue;
    if (!m || (w->flags & GC_W_SPEC) || w->parents) return fail(h, GC_E_ARG, "rows or positions: an item of work 1.6, no spec, no parents");
    if ((w->flags & GC_W_POSITIONS) && !m->positions) return fail(h, GC_E_ARG, "GC_W_POSITIONS without positions");
    if (!(w->flags & GC_W_ROWS)) continue;
    if (!m->rows || !m->row_at || !m->n_rows || m->n_rows > w->n_tokens) return fail(h, GC_E_ARG, "GC_W_ROWS: rows and row_at");
    for (uint32_t k = 0; k < m->n_rows; k++)
      if (m->row_at[k] >= w->n_tokens || (k && m->row_at[k] <= m->row_at[k - 1])) return fail(h, GC_E_ARG, "row_at: ascending token indices");
  }
#endif
  int force_nan = getenv("GCK_MOCK_FORCE_NAN") != NULL;
  int break_prev = getenv("GCK_MOCK_BREAK_PREV_TOKEN") != NULL;
  uint32_t r = 0, fr = 0;
  uint64_t h0 = 0;   /* the first item's state: GCK_MOCK_ROW0 */
  for (uint32_t i = 0; i < n; i++) {
    const item_view *w = &iv[i];
    seqent *e = seq_of(h, w->sid, 1);
    if (!e) return fail(h, GC_E_STATE, "no free slot");
    if (!e->nb) e->hit = w->pos > 0;
    free(e->blocks);
    e->nb = w->n_blocks;
    e->blocks = malloc(w->n_blocks * 4);
    memcpy(e->blocks, w->blocks, w->n_blocks * 4);
    int tail = w->n_tokens == 1 && w->pos > 0 && e->after_chunk;   /* a prompt's 1-token last chunk */
    e->after_chunk = w->want == 0;
    int dep[4096];
    if (w->n_tokens > 4096) return fail(h, GC_E_ARG, "too many tokens");
    for (uint32_t j = 0; j < w->n_tokens; j++) {
      int par = w->parents ? w->parents[j] : (int)j - 1;
      dep[j] = w->parents ? (par < 0 ? 0 : dep[par] + 1) : (int)j;
      uint32_t s = SLOT(e, w->pos + j);
      int32_t tok_val = w->tokens[j];
      if ((w->flags & GC_W_PREV_TOKEN) && j == 0) {
        if (w->n_tokens != 1 || !e->has_last) return fail(h, GC_E_STATE, "prev_token requires prior device token");
        tok_val = break_prev ? 0 : e->last_tok;
      }
      h->tok[s] = tok_val;
      h->rpos[s] = w->pos + dep[j];
      h->emb[s] = 0;
      int64_t q[POS_DIMS];
#ifndef GC_MOCK_ABI_12
      const gc_work *m = w->media;
      for (int d = 0; d < POS_DIMS; d++)
        q[d] = m && (w->flags & GC_W_POSITIONS) ? m->positions[(uint64_t)d * w->n_tokens + j] : h->rpos[s] + (m ? m->rope_delta : 0);
      if (w->flags & GC_W_ROWS) {
        uint32_t k = 0;
        while (k < m->n_rows && m->row_at[k] < j) k++;
        if (k < m->n_rows && m->row_at[k] == j) {   /* a supplied row: a hash of its input row and deepstack levels */
          uint64_t x = 13;
          for (uint32_t d = 0; d < ROWS_DIM * (1 + DEEPSTACK); d++) x = fold(x, m->rows[(uint64_t)k * ROWS_DIM * (1 + DEEPSTACK) + d], d);
          h->emb[s] = x | 1;
        }
      }
#else
      for (int d = 0; d < POS_DIMS; d++) q[d] = h->rpos[s];
#endif
      h->rope[s] = rope_key(q, h->rpos[s]);
    }
    uint32_t local_r = 0;
    for (uint32_t j = 0; j < w->n_tokens; j++) {
      uint64_t hh = 7;
      for (uint32_t p = 0; p < w->pos; p++) {
        uint32_t s = SLOT(e, p);
        if (h->rpos[s] != (int64_t)p) return fail(h, GC_E_STATE, "stale or foreign KV row");
        hh = fold_row(h, hh, s, p);
      }
      int anc[4096], na = 0;
      for (int a = (int)j; a >= 0; a = w->parents ? w->parents[a] : a - 1) anc[na++] = a;
      for (int k = na - 1; k >= 0; k--) {
        uint32_t s = SLOT(e, w->pos + (uint32_t)anc[k]);
        if (h->rpos[s] != (int64_t)w->pos + dep[anc[k]]) return fail(h, GC_E_STATE, "tree row at the wrong position");
        hh = fold_row(h, hh, s, h->rpos[s]);
      }
      if (w->flags & GC_W_FEATS) {
        for (int v = 0; v < FEAT; v++) o->feats[(uint64_t)fr * FEAT + v] = rowv(hh, v);
        fr++;
      }
      if (j + w->want >= w->n_tokens) {
        float lg[VOCAB];
        if (getenv("GCK_MOCK_CHUNK_SKEW") && w->n_tokens > 1) hh ^= w->n_tokens;   /* a prefill whose result depends on its chunk */
        if (getenv("GCK_MOCK_BATCH_SKEW") && n > 1) hh ^= n;   /* a step whose result depends on its batch */
        if (getenv("GCK_MOCK_TAIL_SKEW") && tail) hh ^= 1;   /* a 1-token last chunk read wrong */
        if (getenv("GCK_MOCK_EDGE_SKEW") && w->n_tokens > 1 && w->n_tokens <= BSZ && w->pos && w->pos % BSZ == 0)
          hh ^= 2;   /* a last chunk of at most one block that starts on a block boundary read wrong */
        if (getenv("GCK_MOCK_HIT_SKEW") && e->hit) hh ^= 4;   /* a sequence that starts on cached rows reads them wrong */
        hh ^= e->enc;
        if (!i) h0 = hh;
        else if (getenv("GCK_MOCK_ROW0")) hh ^= h0;   /* every later row of a step also reads the first row's state */
        for (int v = 0; v < VOCAB; v++) lg[v] = rowv(hh, v) + (getenv("GCK_MOCK_BATCH_NOISE") && n > 1 ? (v + n) % 5 * 1e-3f : 0);   /* a batch's rounding */
        if (force_nan) lg[0] = NAN;
        if (dev_tok) {
          const uint32_t *bm = ((w->flags & GC_W_BITMASK) && w->bitmask) ? w->bitmask + (uint64_t)local_r * w->bitmask_words : NULL;
          int picked;
          float x[VOCAB], min_p = 0.0f;
          memcpy(x, lg, sizeof x);
#ifndef GC_MOCK_ABI_12
          if (w->flags & GC_W_EDITS) {
            if (!edit_row(x, w->ext)) return fail(h, GC_E_ARG, "an edit names a token outside the vocabulary");
            min_p = w->ext->min_p;
          }
#endif
          if (w->flags & GC_W_SAMPLE) {
            picked = sample_row(x, bm, w->bitmask_words, w->temperature, w->top_p, w->top_k, min_p, w->seed,
                                w->step_idx + local_r + (getenv("GCK_MOCK_SAMPLE_SKEW") != NULL));
          } else {
            picked = argmax_masked(x, bm, w->bitmask_words);
          }
#ifndef GC_MOCK_ABI_12
          if (w->flags & GC_W_LOGPROBS)
            logprob_row(lg, picked, w->ext->logprobs, o->logprobs + (uint64_t)r * (1 + GC_LOGPROBS_MAX),
                        o->logprob_tokens + (uint64_t)r * GC_LOGPROBS_MAX);
#endif
          o->tokens[r] = picked;
          e->last_tok = picked;
          e->has_last = picked >= 0;
        } else {
          memcpy(o->logits + (uint64_t)r * VOCAB, lg, VOCAB * sizeof(float));
        }
        local_r++;
        r++;
      }
    }
    if (dev_tok) o->counts[i] = w->want;
  }
  return GC_OK;
}

static double now_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static void sleep_until(double t) {
  double d = t - now_s();
  if (d <= 0) return;
  struct timespec ts = {(time_t)d, (long)((d - (time_t)d) * 1e9)};
  nanosleep(&ts, NULL);
}

/* The step just run, on the device timeline: it starts when the device is free and the call is made; returns when it is done. */
static double device_run(gc_handle *h) {
  double t = now_s();
  if (h->busy > 0 && t > h->busy) h->idle += t - h->busy;
  h->busy = (t > h->busy ? t : h->busy) + h->cost;
  return h->busy;
}

GC_API double gck_mock_idle_s(gc_handle *h) { return h->idle; }

GC_API int gc_step(gc_handle *h, const gc_step_in *in, gc_step_out *o) {
  int rc = exec_step(h, in, o);
  if (rc == GC_OK) sleep_until(device_run(h));
  return rc;
}

#ifndef GC_MOCK_ABI_12
GC_API int gc_step_begin(gc_handle *h, const gc_step_in *in, gc_step_out *o) {
  if (!h || !in || !o) return GC_E_ARG;
  if (h->q_len >= MAX_Q) return fail(h, GC_E_STATE, "async step queue full");
  async_slot *sl = &h->q[h->q_tail];
  memset(sl->counts, 0, sizeof sl->counts);
  uint32_t n = (in->flags & GC_S_FLAT) && in->flat ? in->flat->n_seqs : in->n_work;
  if (n > MAXSEQ) return fail(h, GC_E_ARG, "too many seqs");
  int dev_tok = !(in->flags & GC_S_HOST_LOGITS);
  if (dev_tok && o->tokens_cap > sl->tokens_cap) {
    free(sl->tokens);
    sl->tokens_cap = o->tokens_cap ? o->tokens_cap : 16;
    sl->tokens = malloc(sl->tokens_cap * sizeof(int32_t));
  }
  if (!dev_tok && o->logits_cap > sl->logits_cap) {
    free(sl->logits);
    sl->logits_cap = o->logits_cap ? o->logits_cap : VOCAB;
    sl->logits = malloc(sl->logits_cap * sizeof(float));
  }
  if (o->feats_cap > sl->feats_cap) {
    free(sl->feats);
    sl->feats_cap = o->feats_cap;
    sl->feats = malloc(sl->feats_cap * sizeof(float));
  }
  uint64_t lp_cap = o->size >= sizeof(gc_step_out) && o->logprobs ? o->logprobs_cap : 0;
  if (lp_cap > sl->lp_cap) {
    free(sl->lp);
    free(sl->lpt);
    sl->lp_cap = lp_cap;
    sl->lp = malloc(lp_cap * (1 + GC_LOGPROBS_MAX) * sizeof(float));
    sl->lpt = malloc(lp_cap * GC_LOGPROBS_MAX * sizeof(int32_t));
  }
  gc_step_out tmp;
  memset(&tmp, 0, sizeof tmp);
  tmp.logprobs = sl->lp;
  tmp.logprob_tokens = sl->lpt;
  tmp.logprobs_cap = lp_cap;
  tmp.size = sizeof tmp;
  tmp.tokens = sl->tokens;
  tmp.tokens_cap = o->tokens_cap;
  tmp.counts = sl->counts;
  tmp.logits = sl->logits;
  tmp.logits_cap = o->logits_cap;
  tmp.feats = sl->feats;
  tmp.feats_cap = o->feats_cap;
  int rc = exec_step(h, in, &tmp);
  if (rc != GC_OK) { o->n_rows = tmp.n_rows; return rc; }
  sl->used = 1;
  sl->done = device_run(h);
  sl->dev_tok = dev_tok;
  sl->n_work = n;
  sl->n_rows = tmp.n_rows;
  sl->n_frows = (uint32_t)(o->feats_cap / FEAT);
  h->q_tail = (h->q_tail + 1) % MAX_Q;
  h->q_len++;
  return GC_OK;
}

GC_API int gc_step_wait(gc_handle *h, gc_step_out *o) {
  if (!h || !o) return GC_E_ARG;
  if (h->q_len <= 0) return fail(h, GC_E_STATE, "no in-flight step");
  async_slot *sl = &h->q[h->q_head];
  sleep_until(sl->done);
  o->n_rows = sl->n_rows;
  if (sl->dev_tok) {
    if (o->tokens_cap < sl->n_rows) return fail(h, GC_E_CAPACITY, "tokens_cap");
    if (sl->n_rows) memcpy(o->tokens, sl->tokens, sl->n_rows * sizeof(int32_t));
    if (sl->n_work) memcpy(o->counts, sl->counts, sl->n_work * sizeof(uint32_t));
  } else {
    if (o->logits_cap < (uint64_t)sl->n_rows * VOCAB) return fail(h, GC_E_CAPACITY, "logits_cap");
    if (sl->n_rows) memcpy(o->logits, sl->logits, (uint64_t)sl->n_rows * VOCAB * sizeof(float));
  }
  if (o->feats && o->feats_cap && sl->feats) {
    memcpy(o->feats, sl->feats, o->feats_cap * sizeof(float));
  }
  if (sl->dev_tok && o->size >= sizeof(gc_step_out) && o->logprobs && o->logprobs_cap >= sl->n_rows && sl->lp) {
    memcpy(o->logprobs, sl->lp, (uint64_t)sl->n_rows * (1 + GC_LOGPROBS_MAX) * sizeof(float));
    memcpy(o->logprob_tokens, sl->lpt, (uint64_t)sl->n_rows * GC_LOGPROBS_MAX * sizeof(int32_t));
  }
  sl->used = 0;
  h->q_head = (h->q_head + 1) % MAX_Q;
  h->q_len--;
  return GC_OK;
}
#endif

GC_API int gc_commit(gc_handle *h, uint64_t sid, uint32_t base, const uint32_t *path, uint32_t n) {
  seqent *e = h ? seq_of(h, sid, 0) : NULL;
  if (!e || !path) return GC_E_STATE;
  for (uint32_t j = 0; j < n; j++) if (path[j] != j) {
    uint32_t a = SLOT(e, base + path[j]), b = SLOT(e, base + j);
    h->tok[b] = h->tok[a];
    h->emb[b] = h->emb[a];
    h->rope[b] = h->rope[a];
    h->rpos[b] = base + j;
  }
  return GC_OK;
}

GC_API int gc_copy_blocks(gc_handle *h, const uint32_t *src, const uint32_t *dst, uint32_t n) {
  if (h && h->spec && getenv("GCK_MOCK_SPEC_STATE")) return GC_OK;   /* a stream holds its rows per slot: block copies are no-ops */
  if (!h || h->spec) return GC_E_UNSUPPORTED;
  for (uint32_t i = 0; i < n; i++) {
    if (src[i] >= h->nblk || dst[i] >= h->nblk) return fail(h, GC_E_ARG, "block out of pool");
    memcpy(h->tok + dst[i] * BSZ, h->tok + src[i] * BSZ, BSZ * 4);
    memcpy(h->rpos + dst[i] * BSZ, h->rpos + src[i] * BSZ, BSZ * 8);
    memcpy(h->emb + dst[i] * BSZ, h->emb + src[i] * BSZ, BSZ * 8);
    memcpy(h->rope + dst[i] * BSZ, h->rope + src[i] * BSZ, BSZ * 8);
  }
  return GC_OK;
}

GC_API int gc_state_save(gc_handle *h, uint64_t sid, uint32_t snap) {
  seqent *e = h && h->spec ? seq_of(h, sid, 0) : NULL;
  if (e && getenv("GCK_MOCK_SPEC_STATE") && snap < 4) {
    int at = (int)(e - h->seqs);
    memcpy(h->sbuf[snap], h->buf[at], h->nbuf[at] * 4);
    h->snb[snap] = h->nbuf[at];
    return GC_OK;
  }
  return h && getenv("GCK_MOCK_BOUNDED") ? GC_OK : GC_E_ARG;
}

GC_API int gc_state_restore(gc_handle *h, uint32_t snap, uint64_t sid) {
  seqent *e = h && h->spec ? seq_of(h, sid, 1) : NULL;
  if (e && getenv("GCK_MOCK_SPEC_STATE") && snap < 4) {
    int at = (int)(e - h->seqs);
    if (!getenv("GCK_MOCK_LAZY_RESTORE")) memcpy(h->buf[at], h->sbuf[snap], h->snb[snap] * 4);   /* lazy: trusts the slot's leftover rows */
    h->nbuf[at] = h->snb[snap];
    if (getenv("GCK_MOCK_RESTORE_SKEW") && h->nbuf[at]) h->buf[at][h->nbuf[at] - 1] ^= 1;   /* a restore that silently corrupts a row */
    return GC_OK;
  }
  return h && getenv("GCK_MOCK_BOUNDED") ? GC_OK : GC_E_ARG;
}

GC_API int gc_encode(gc_handle *h, uint64_t sid, const float *frames, uint32_t n_frames, uint32_t n_feat) {
  if (!h || h->spec || !getenv("GCK_MOCK_SEQ2SEQ")) return GC_E_UNSUPPORTED;
  if (!frames || !n_frames || n_frames > 8 || n_feat != 3) return fail(h, GC_E_ARG, "frames");
  seqent *e = seq_of(h, sid, 1);
  if (!e) return fail(h, GC_E_STATE, "no free slot");
  uint64_t x = 11;
  for (uint32_t i = 0; i < n_frames * n_feat; i++) {
    uint32_t b;
    memcpy(&b, frames + i, 4);
    x = fold(x, (int32_t)b, i);
  }
  e->enc = x;
  return GC_OK;
}

#ifndef GC_MOCK_ABI_12
/* Each item's rows are float16 [1, 2) values hashed from its own grid and patches only (batch invariant). O(patches * patch dim). */
GC_API int gc_encode_media(gc_handle *h, const gc_media_in *in, gc_media_out *out) {
  if (!h || h->spec) return GC_E_UNSUPPORTED;
  if (!in || !out || in->size < sizeof *in || out->size < sizeof *out || !in->n_items || !in->grid || !in->patches || in->patch_dim != MEDIA_PATCH)
    return fail(h, GC_E_ARG, "gc_media_in: items, grid, patches of the runtime's patch_dim");
  uint64_t np = 0, nr = 0;
  for (uint32_t i = 0; i < in->n_items; i++) {
    const uint32_t *g = in->grid + 3 * i;
    if (!g[0] || !g[1] || !g[2] || g[1] % MEDIA_MERGE || g[2] % MEDIA_MERGE) return fail(h, GC_E_ARG, "grid: t, h, w >= 1, h and w multiples of merge");
    np += (uint64_t)g[0] * g[1] * g[2];
    nr += (uint64_t)g[0] * g[1] * g[2] / (MEDIA_MERGE * MEDIA_MERGE);
  }
  if (np > MEDIA_MAX_PATCHES) return fail(h, GC_E_ARG, "more patches than max_patches");
  out->n_rows = (uint32_t)nr;
  if (!out->rows || out->rows_cap < nr) return fail(h, GC_E_CAPACITY, "rows buffer too small");
  const float *p = in->patches;
  uint16_t *r = out->rows;
  for (uint32_t i = 0; i < in->n_items; i++) {
    const uint32_t *g = in->grid + 3 * i;
    uint64_t n = (uint64_t)g[0] * g[1] * g[2], x = fold(fold(fold(17, g[0], 0), g[1], 1), g[2], 2);
    for (uint64_t k = 0; k < n * MEDIA_PATCH; k++) {
      uint32_t b;
      memcpy(&b, p + k, 4);
      x = fold(x, (int32_t)b, (int64_t)k);
    }
    p += n * MEDIA_PATCH;
    for (uint64_t k = 0; k < n / (MEDIA_MERGE * MEDIA_MERGE) * ROWS_DIM * (1 + DEEPSTACK); k++) *r++ = (uint16_t)(0x3C00 | fold(x, (int64_t)k, 0) % 1024);
  }
  return GC_OK;
}
#endif

GC_API int gc_release(gc_handle *h, uint64_t sid) {
  if (!h) return GC_E_ARG;
  seqent *e = seq_of(h, sid, 0);
  if (e && h->spec) h->nbuf[e - h->seqs] = 0;
  if (e) { free(e->blocks); memset(e, 0, sizeof *e); }
  return GC_OK;
}

GC_API const char *gc_last_error(gc_handle *h) { return h ? h->err : open_err; }

GC_API void gc_close(gc_handle *h) {
  if (!h) return;
  for (int i = 0; i < MAXSEQ; i++) free(h->seqs[i].blocks);
  for (int i = 0; i < MAX_Q; i++) {
    free(h->q[i].tokens);
    free(h->q[i].logits);
    free(h->q[i].feats);
    free(h->q[i].lp);
    free(h->q[i].lpt);
  }
  free(h->tok);
  free(h->rpos);
  free(h->emb);
  free(h->rope);
  free(h);
}

GC_API int gc_probe(int device, void *constants, uint64_t cap, uint64_t *size) {
  (void)device;
  const char *e = getenv("GCK_MOCK_PROBE");
  double v[2];
  if (!e || sscanf(e, "%lf,%lf", &v[0], &v[1]) != 2) return GC_E_UNSUPPORTED;
  *size = sizeof v;
  if (cap < sizeof v) return GC_E_CAPACITY;
  memcpy(constants, v, sizeof v);
  return GC_OK;
}

GC_API int gc_price(const void *constants, uint64_t size, const char *bucket_id, double *step_us) {
  if (size != 2 * sizeof(double)) return GC_E_ARG;
  const double *v = constants;
  *step_us = strstr(bucket_id, ".mock.") ? v[0] : v[1];
  return GC_OK;
}
