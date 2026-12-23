"""pack.fit: weights + slots + pool of a ladder against the device's free bytes."""
import pytest
from goethe_engine.pack import fit as PF, manifest as PM

G = 10 ** 9
def bucket(ncol, wset="a", w=15 * G, slot=G // 10, block=2 * 10 ** 6, fixed=10 ** 8, rows=32):
    return dict(ncol=ncol, maxctx=4096, resident=dict(weights=w, wset=wset, fixed=fixed, slot=slot, block=block, slots=ncol, block_rows=rows))

def test_default_pool_shrinks_to_the_device():
    lad = [bucket(2), bucket(64)]
    # base 15 + 0.2 + 0.1 * (64 + 4) = 22.0 GB; a block is 2 MB, a full pool 64 * 128 blocks = 16.4 GB
    pb, need = PF.fit(lad, 4, 32 * G, margin=G)
    assert pb is not None and 0 < pb < 64 * 128 and need <= 31 * G
    pb2, _ = PF.fit(lad, 4, 80 * G, margin=G)
    assert pb2 is None                                    # the full pool fits: the library default

def test_refuses_what_cannot_fit_with_numbers():
    with pytest.raises(PM.PackError, match=r"needs .* GB .*weights 15.00 GB.*free"):
        PF.fit([bucket(64, slot=G)], 0, 40 * G, margin=G)   # 15 + 64 GB of slots

def test_explicit_pool_blocks_is_checked():
    with pytest.raises(PM.PackError, match="pool_blocks 8000"):
        PF.fit([bucket(8)], 0, 20 * G, pool_blocks=8000, margin=G)
    assert PF.fit([bucket(8)], 0, 20 * G, pool_blocks=100, margin=G)[0] == 100

def test_shared_weight_set_counted_once_distinct_sets_added():
    same = PF.fit([bucket(8), bucket(32)], 0, 200 * G, margin=G)[1]
    diff = PF.fit([bucket(8, wset="a"), bucket(32, wset="b")], 0, 200 * G, margin=G)[1]
    assert diff - same == 15 * G

def test_old_pack_or_unknown_device_is_not_checked():
    b = bucket(8); del b["resident"]
    assert PF.fit([b], 0, 1, pool_blocks=7) == (7, None)
    assert PF.fit([bucket(8)], 0, None) == (None, None)


def test_a_prefill_bucket_after_the_ladder_does_not_hide_the_pool():
    pf = bucket(128, block=0, rows=0, slot=0)
    pf["resident"]["slots"] = 1
    pb, need = PF.fit([bucket(2), bucket(64), pf], 4, 32 * G, margin=G)
    assert pb is not None and 0 < pb < 64 * 128 and need <= 31 * G   # sized from the paged top, not "unpaged: the library default"


def test_open_steps_down_to_the_widest_ladder_that_fits(tmp_path, key, mocklib, monkeypatch):
    """Fit is decided before any launch: a device whose free memory holds the 2 column ladder but not the 8 column one opens the 2
    column one (max_seqs 2); one that holds neither is refused (code oom) with each width's numbers."""
    from goethe_engine.core.errors import OutOfMemory
    from goethe_engine.backends.gc.backend import GcBackend
    from toypack import toy_pack
    G = 1 << 30

    def mut(m):
        for b in m["buckets"]:
            b["resident"] = dict(weights=G, wset="w", fixed=0, scratch=G // 10, slot=G // 10, slots=b["ncol"], block=G // 100, block_rows=16)
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, mutate=mut)
    monkeypatch.setattr(PF, "device_free", lambda i=None: int(3.0 * G))
    be = GcBackend(pack, w, B=8, sku="mock", trusted=(key.kid,))
    assert be.bucket["ncol"] == 2 and be.resident < 3.0 * G - (1 << 30)
    be.close()
    monkeypatch.setattr(PF, "device_free", lambda i=None: int(2.5 * G))
    with pytest.raises(OutOfMemory) as e:
        GcBackend(pack, w, B=8, sku="mock", trusted=(key.kid,))
    assert e.value.code == "oom" and "B 8:" in str(e.value) and "B 2:" in str(e.value)


def test_weights_are_the_union_of_parts_and_the_margin_is_the_measured_overhead():
    """A handle relays each weight part once: two buckets sharing part a count it once (resident.wparts); without wparts each weight set
    counts once. The kept margin is the manifest's runtime.overhead for the SKU, else 1 GiB."""
    G = 1 << 30
    r = lambda parts, w, ws: dict(ncol=2, maxctx=4096, resident=dict(weights=w, wset=ws, wparts=parts, fixed=0, slot=0, block=0,
                                                                      slots=2, block_rows=0))
    lad = [r(dict(a=2 * G, b=G), 3 * G, "x"), r(dict(a=2 * G, c=G), 3 * G, "y")]
    assert PF.fit(lad, 0, 10 * G, margin=0)[1] == 4 * G                     # union a + b + c, not 3 + 3
    lad2 = [dict(b, resident={k: v for k, v in b["resident"].items() if k != "wparts"}) for b in lad]
    assert PF.fit(lad2, 0, 10 * G, margin=0)[1] == 6 * G                    # two weight sets without parts
    m = dict(runtime=dict(kind="gc-c", version=1, overhead=dict(s1=2 * G)))
    assert PF.overhead(m, "s1") == 2 * G and PF.overhead(m, "s2") == G and PF.overhead({"runtime": {}}, "s1") == G
    with pytest.raises(PM.PackError):
        PF.fit(lad, 0, 5 * G, margin=PF.overhead(m, "s1"))                   # 4 GiB parts + 2 GiB overhead > 5 GiB free
    assert PF.fit(lad, 0, 6 * G, margin=PF.overhead(m, "s1"))[1] == 4 * G


def test_a_pool_pinned_in_tokens_is_the_blocks_that_hold_them_checked_by_itself():
    """serve --kv-pool-tokens: ceil(tokens / block rows) blocks, sized without a device too; refused with the numbers in tokens where
    they do not fit, and where the ladder keeps no paged KV or declares no block size. A pinned pool smaller than one full context
    opens where the largest pool would need that context."""
    base = 15 * G + 10 ** 8 + 8 * G // 10                                  # weights + fixed + 8 slots; a block 2 MB of 32 rows
    assert PF.fit([bucket(8)], 0, 20 * G, margin=G, tokens=3201) == (101, base + 101 * 2 * 10 ** 6)
    assert PF.fit([bucket(8)], 0, None, tokens=3201) == (101, None)
    with pytest.raises(PM.PackError, match=r"a pool of 10000000 tokens needs .*at most 49600 tokens fit"):
        PF.fit([bucket(8)], 0, 20 * G, margin=G, tokens=10 ** 7)
    with pytest.raises(PM.PackError, match="keeps no paged KV pool"):
        PF.fit([bucket(8, block=0, rows=0)], 0, 20 * G, margin=G, tokens=64)
    b = bucket(8); del b["resident"]
    with pytest.raises(PM.PackError, match="declares no KV block size"):
        PF.fit([b], 0, 20 * G, margin=G, tokens=64)
    with pytest.raises(PM.PackError, match="one full context of KV"):
        PF.fit([bucket(8, block=G)], 0, 20 * G, margin=G)                    # one full context: 128 blocks of 1 GB
    assert PF.fit([bucket(8, block=G)], 0, 20 * G, margin=G, tokens=64) == (2, base + 2 * G)


def test_open_sizes_the_pool_to_pinned_tokens_or_refuses(tmp_path, key, mocklib, monkeypatch):
    """A decoder handle opens a pool of the pinned tokens (the library's num_blocks), and refuses a pool the free memory cannot hold
    (code oom); a model type without a KV pool refuses the pin before anything opens."""
    from goethe_engine import api, plugins as registry
    from goethe_engine.core.errors import OutOfMemory
    from goethe_engine.backends.gc.backend import GcBackend
    from toypack import toy_pack
    G = 1 << 30

    def mut(m):
        for b in m["buckets"]:
            b["resident"] = dict(weights=G, wset="w", fixed=0, slot=G // 100, slots=b["ncol"], block=G // 100, block_rows=4)
    pack, w, _ = toy_pack(str(tmp_path), key, mocklib, mutate=mut)
    monkeypatch.setattr(PF, "device_free", lambda i=None: 3 * G)
    be = GcBackend(pack, w, B=2, sku="mock", trusted=(key.kid,), pool_tokens=101)
    assert be.geometry.num_blocks == 26
    be.close()
    with pytest.raises(OutOfMemory, match="a pool of 1000 tokens needs") as e:
        GcBackend(pack, w, B=2, sku="mock", trusted=(key.kid,), pool_tokens=1000)
    assert e.value.code == "oom"
    monkeypatch.setattr(registry, "pack_type", lambda p: "embedding")
    with pytest.raises(PM.PackError, match="keeps no KV pool"):
        api.Model(pack, w, pool_tokens=101)
