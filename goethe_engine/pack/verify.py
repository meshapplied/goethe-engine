"""The pack container: read, write, stage and verify a .gcpack (its signature, its blobs, the blob store)."""
import atexit, hashlib, json, lzma, os, shutil, stat, tempfile

from . import sign
from . import manifest as PM


def read_capped(path, cap=None):
    """The bytes of a regular file, never through a symlink, refused above cap bytes."""
    cap = cap or PM.MAX_JSON
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise PM.PackError(f"{path}: {e.strerror} (symlinks are refused)")
    with os.fdopen(fd, "rb") as f:
        PM.need(stat.S_ISREG(os.fstat(fd).st_mode), f"{path}: not a regular file")
        data = f.read(cap + 1)
    PM.need(len(data) <= cap, f"{path}: larger than {cap} bytes (refused)")
    return data


def check_manifest(raw, loader_abi=PM.ABI, arch=None):
    """The manifest dict of these bytes: schema, ABI major, runtime, arch."""
    try:
        m = json.loads(raw)
    except ValueError as e:
        raise PM.PackError(f"manifest.json: {e}")
    PM.validate(m, loader_abi)
    rt = m["runtime"]
    PM.need(rt.get("kind") in PM.RUNTIMES and rt.get("version") in PM.RUNTIMES[rt["kind"]],
         f"runtime {rt.get('kind')} {rt.get('version')} is not one this engine runs {PM.RUNTIMES}")
    PM.need(arch is None or arch in PM.arches(m), f"pack arches {sorted(PM.arches(m))} lack {arch}")
    return m


def blob_hashes(buckets):
    return sorted({x for b in buckets for x in b["files"].values()})


class Staged:
    """A verified pack file: manifest (verified by the signature), the signer's key id and a private directory dir (mode 0700, ours
    alone; manifest.json, manifest.sha256, blobs/). Blobs are extracted on demand by ensure(), each hash-checked against the manifest
    as it is read, so a pack with holes serves every branch whose blobs are present. close() removes dir."""

    def __init__(self):
        self.dir, self.manifest, self.keyid, self.manifest_sha256 = tempfile.mkdtemp(prefix="goethe-engine-"), None, None, None
        self.f = self.blobs = self.base = self.total = None
        self.src, self.files, self.overlays = {}, [], []    # blob hash -> (file, base, total, entry); open containers; overlay digests
        atexit.register(self.close)

    store = None                     # a Store blobs missing from the containers are read from (pack 4)

    def add(self, f, blobs, base, total):
        """A container whose blobs this stage reads (the base pack first, then each overlay); a hash already present keeps its source."""
        self.files.append(f)
        for bh, e in blobs.items():
            self.src.setdefault(bh, (f, base, total, e))

    def close(self):
        for f in self.files:
            f.close()
        self.files, self.f = [], None
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir = None

    def ensure(self, buckets):
        """Extract the blobs of buckets (default: all) into dir/blobs; refuses a missing, truncated or altered blob."""
        for bh in blob_hashes(self.manifest["buckets"] if buckets is None else buckets):
            dst = os.path.join(self.dir, "blobs", bh)
            if os.path.exists(dst):
                continue
            if bh not in self.src and self.store is not None:
                got = self.store.open(bh)
                if got:
                    self.files.append(got[0])
                    self.src[bh] = (got[0], 0, got[1][1], got[1])
            PM.need(bh in self.src, f"blob {bh} missing from the pack" + (" and the store" if self.store is not None else ""))
            f, base, total, e = self.src[bh]
            off, ln, codec = blob_entry(e, bh)
            _section(off, ln, total - base, f"blob {bh}")
            f.seek(base + off)
            hh, left = hashlib.sha256(), ln
            dec = lzma.LZMADecompressor(lzma.FORMAT_XZ, memlimit=PM.XZ_MEM) if codec else None
            pin = self.manifest.get("blob_raw", {}).get(bh)       # the signed raw size of the blob (absent: only MAX_RAW bounds it)
            PM.need(pin is not None or not codec, f"blob {bh}: xz without a raw size pinned in the signed manifest (refused)")
            cap = PM.MAX_RAW if pin is None else min(pin, PM.MAX_RAW)
            out = 0

            def put(o, b):
                nonlocal out
                out += len(b)
                PM.need(out <= cap, f"blob {bh}: inflates past {cap} bytes (refused)")
                hh.update(b)
                o.write(b)
            try:
                with _create(dst) as o:
                    while left:
                        chunk = f.read(min(left, 4 << 20))
                        PM.need(chunk, f"blob {bh}: pack truncated or a hole")
                        left -= len(chunk)
                        if not dec:
                            put(o, chunk)
                            continue
                        try:
                            b = dec.decompress(chunk, min(1 << 20, cap + 1 - out))
                            while True:
                                put(o, b)
                                if dec.needs_input or dec.eof:
                                    break
                                b = dec.decompress(b"", min(1 << 20, cap + 1 - out))
                        except (lzma.LZMAError, EOFError) as e:
                            raise PM.PackError(f"blob {bh}: xz: {e}")
                    PM.need(not dec or (dec.eof and not dec.unused_data and not left), f"blob {bh}: xz stream truncated or followed by data")
                PM.need(pin is None or out == pin, f"blob {bh}: {out} raw bytes, the manifest pins {pin}")
            except PM.PackError:
                if os.path.exists(dst):
                    os.unlink(dst)
                raise
            if hh.hexdigest() != bh:
                os.unlink(dst)
                raise PM.PackError(f"blob {bh} does not hash to its name")


def blob_entry(e, what):
    """(offset, stored length, codec) of a header blob entry [off, len] or [off, len, \"xz\"]; any other codec is refused."""
    PM.need(isinstance(e, list) and len(e) in (2, 3) and (len(e) == 2 or e[2] == "xz"), f"blob {what}: container entry {e!r} (codecs: stored, xz)")
    return e[0], e[1], e[2] if len(e) == 3 else None


def _create(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb")


def _section(off, ln, total, what):
    PM.need(isinstance(off, int) and isinstance(ln, int) and 0 <= off and 0 <= ln and off + ln <= total, f"{what}: section out of range")


class DirStore:
    """A content-addressed blob store in a directory: <sha256>.xz (xz stream) or <sha256> (raw bytes), regular files, no symlinks."""

    def __init__(self, path):
        self.path = path

    def open(self, h):
        """(open file, container entry [0, stored length] or [0, stored length, "xz"]) of blob h, or None when the store lacks it."""
        PM.need(PM.HEX.match(h), f"blob name {h!r}")
        for name, codec in ((h + ".xz", ["xz"]), (h, [])):
            try:
                fd = os.open(os.path.join(self.path, name), os.O_RDONLY | os.O_NOFOLLOW)
            except FileNotFoundError:
                continue
            except OSError as e:
                raise PM.PackError(f"store blob {name}: {e.strerror} (symlinks are refused)")
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                raise PM.PackError(f"store blob {name}: not a regular file")
            return os.fdopen(fd, "rb"), [0, os.fstat(fd).st_size, *codec]
        return None


def open_store(store):
    """A Store from an object with open(), a directory path, or None ($GOETHE_BLOB_STORE, else no store)."""
    store = store if store is not None else os.environ.get("GOETHE_BLOB_STORE")
    return store if store is None or hasattr(store, "open") else DirStore(store)


def read_container(f, total):
    """(header blobs, base offset, manifest bytes, offset just past the manifest) of an open pack file (or of a prefix holding its header and
    manifest); pack 3 or 4 framing (read_container_v also returns the major its magic fixes)."""
    return read_container_v(f, total)[1:]


def read_container_v(f, total):
    """(3 or 4, header blobs, base offset, manifest bytes, end of manifest) of an open pack file or prefix."""
    mg = f.read(len(PM.MAGIC))
    PM.need(mg in (PM.MAGIC, PM.MAGIC4), "not a gcpack file (bad magic)")
    n = int.from_bytes(f.read(8), "little")
    PM.need(0 < n <= PM.MAX_HEADER, "container header size")
    try:
        hdr = json.loads(f.read(n))
        base = len(PM.MAGIC) + 8 + n
        mo, ml = hdr["manifest"]
        blobs = hdr["blobs"]
        PM.need(isinstance(blobs, dict), "container header blobs")
    except (ValueError, KeyError, TypeError) as e:
        raise PM.PackError(f"container header: {e}")
    _section(mo, ml, total - base, "manifest")
    PM.need(ml <= PM.MAX_JSON, "manifest.json larger than the cap (refused)")
    f.seek(base + mo)
    raw = f.read(ml)
    PM.need(len(raw) == ml, "manifest truncated")
    return (4 if mg == PM.MAGIC4 else 3), blobs, base, raw, base + mo + ml


def frame(path, raw, blobs, major=3):
    """Write a container whole or not at all: the magic of major, header {manifest, blobs}, manifest bytes raw, then the stored blobs
    ({sha256: stored bytes, or (stored bytes, "xz")}; {} for pack 4, whose blobs live in a store). Checks nothing: write() is the checked
    path, tests use this for packs write() refuses. O(total bytes) time, O(1) extra space."""
    hdr, off, parts = {"manifest": [0, len(raw)], "blobs": {}}, len(raw), [raw]
    for h, b in blobs.items():
        b, *codec = b if isinstance(b, tuple) else (b,)
        hdr["blobs"][h] = [off, len(b), *codec]
        off += len(b)
        parts.append(b)
    hb = json.dumps(hdr).encode()
    _atomic(path, [(PM.MAGIC4 if major == 4 else PM.MAGIC) + len(hb).to_bytes(8, "little") + hb, *parts])


def _atomic(path, chunks):
    """path holds chunks, whole or not at all (a temp file beside it, then rename)."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix=".gcpack.")
    try:
        with os.fdopen(fd, "wb") as f:
            for c in chunks:
                f.write(c)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def write(path, manifest, blobs, store=None):
    """Make a pack: manifest (a dict) validated for its own abi major (3 or 4); blobs (bytes, named here by sha256) exactly the ones its
    buckets name; each stored xz-compressed when that is smaller, every raw size pinned (blob_raw). Pack 3 embeds the blobs; pack 4 puts
    them in the store directory as <sha256>[.xz]. Returns the manifest bytes (what sign_pack signs). O(total blob bytes) time."""
    by = {hashlib.sha256(b).hexdigest(): b for b in blobs}
    major = PM.semver(manifest.get("abi"))[0]
    PM.need(major in (3, 4), f"pack abi {manifest.get('abi')}: write makes pack 3 and 4")
    m = PM.validate(dict(manifest), manifest["abi"])
    named = set(blob_hashes(m["buckets"]))
    PM.need(named <= set(by), f"blobs missing: {sorted(named - set(by))}")
    PM.need(set(by) <= named, f"blobs no bucket names: {sorted(set(by) - named)}")
    PM.need(major == 3 or store, "pack 4 puts its blobs in a store: pass store")
    m = PM.validate(dict(m, blob_raw={h: len(by[h]) for h in sorted(named)}), m["abi"])   # the reader checks xz and store blobs against these
    raw = (json.dumps(m, indent=1, sort_keys=True) + "\n").encode()
    stored = {}
    for h in sorted(named):
        z = lzma.compress(by[h])
        stored[h] = (z, "xz") if len(z) < len(by[h]) else by[h]
    if major == 3:
        frame(path, raw, stored)
        return raw
    os.makedirs(store, exist_ok=True)
    for h, b in stored.items():
        name = os.path.join(store, h + (".xz" if isinstance(b, tuple) else ""))
        if not os.path.exists(name):                   # content-addressed: the same name is the same bytes, hash-checked on read
            _atomic(name, [b[0] if isinstance(b, tuple) else b])
    frame(path, raw, {}, major=4)
    return raw


def _open_signed(path, sig, domain, trusted):
    """(open file, header blobs, base offset, total size, manifest bytes, signer key id, major) of a container whose manifest is signed over
    sha256(domain + manifest bytes) by the detached signature sig (default PATH.sig); domain None: the pack domain its magic fixes."""
    sp = sig or path + ".sig"
    sigb = read_capped(sp, sign.MAX_SIG) if os.path.lexists(sp) else None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise PM.PackError(f"{path}: {e.strerror} (symlinks are refused)")
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise PM.PackError(f"{path}: not a regular file")
    f = os.fdopen(fd, "rb")
    try:
        total = os.fstat(fd).st_size
        v, blobs, base, raw, _ = read_container_v(f, total)
        try:
            kid = sign.verify(None, sigb, trusted, digest=hashlib.sha256((domain or (PM.DOMAIN4 if v == 4 else PM.DOMAIN)) + raw).hexdigest())
        except sign.SignatureError as e:
            raise PM.PackError(str(e))
        return f, blobs, base, total, raw, kid, v
    except BaseException:
        f.close()
        raise


def checks(path, manifest_sha256):
    """{arch: {pairs, targets, failures, ...}} of PATH.check.json (pack check) for this manifest; {} when absent or of another manifest."""
    try:
        r = json.loads(read_capped(path + ".check.json")) if os.path.lexists(path + ".check.json") else {}
    except ValueError:
        return {}
    return r.get("arches", {}) if isinstance(r, dict) and r.get("manifest_sha256") == manifest_sha256 else {}


def sign_pack(path, priv_path, out=None):
    """Write out (default PATH.sig): the signature over sha256(domain + manifest bytes) of the pack at path (its magic fixes the domain);
    returns the signer's key id."""
    with open(path, "rb") as f:
        v, _, _, raw, _ = read_container_v(f, os.path.getsize(path))
    sig = sign.sign_digest(hashlib.sha256((PM.DOMAIN4 if v == 4 else PM.DOMAIN) + raw).hexdigest(), priv_path)
    _atomic(out or path + ".sig", [sig])   # a stopped write leaves the old signature, never half of one
    return json.loads(sig)["keyid"]


def stage(pack, sig=None, loader_abi=PM.ABI, trusted=None, arch=None, defer=False, overlays=(), store=None):
    """Verify a .gcpack: the signature (sig: path of the detached signature, default PACK.sig) over sha256(DOMAIN + manifest bytes), then
    the manifest. Blobs are extracted (hash-checked) all at once, or with defer=True only when Staged.ensure asks. overlays: overlay files
    (each signed, OVERLAY_DOMAIN, signature at FILE.sig), merged into the manifest (merge); pack may also be [base, overlay, ...]. The
    staged manifest.json is the base's bytes, or with overlays the merged manifest (manifest_sha256 stays the base's: the index entry's).
    store: the Store (or directory) of pack 4 blobs (open_store; default $GOETHE_BLOB_STORE); a blob embedded in a container is used first."""
    if isinstance(pack, (list, tuple)):
        pack, overlays = pack[0], list(pack[1:]) + list(overlays)
    st = Staged()
    try:
        st.f, st.blobs, st.base, st.total, raw, st.keyid, v = _open_signed(pack, sig, None, trusted)
        st.add(st.f, st.blobs, st.base, st.total)
        st.store = open_store(store)
        st.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        st.manifest = check_manifest(raw, PM.ABI4 if v == 4 else loader_abi, None)     # the magic fixes the major
        ovs = []
        for op in overlays:
            f, blobs, base, total, oraw, _, ov = _open_signed(op, None, PM.OVERLAY_DOMAIN, trusted)
            PM.need(ov == v, f"{op}: a pack {ov} overlay of a pack {v} file (refused)")
            st.add(f, blobs, base, total)
            st.overlays.append(hashlib.sha256(oraw).hexdigest())
            try:
                ovs.append(json.loads(oraw))
            except ValueError as e:
                raise PM.PackError(f"{op}: overlay manifest: {e}")
        if ovs:
            st.manifest = PM.merge(st.manifest, raw, ovs)
            raw = (json.dumps(st.manifest, indent=1, sort_keys=True) + "\n").encode()
        if v == 4:
            pins = st.manifest.get("blob_raw", {})
            PM.need(all(h in pins for h in blob_hashes(st.manifest["buckets"])), "pack 4: a blob's raw size is not pinned in the signed manifest")
        PM.need(arch is None or arch in PM.arches(st.manifest), f"pack arches {sorted(PM.arches(st.manifest))} lack {arch}")
        with _create(os.path.join(st.dir, "manifest.json")) as o:
            o.write(raw)
        with _create(os.path.join(st.dir, "manifest.sha256")) as o:
            o.write((hashlib.sha256(raw).hexdigest() + "\n").encode())
        os.mkdir(os.path.join(st.dir, "blobs"), 0o700)
        if not defer:
            st.ensure(None)
        return st
    except BaseException as e:
        st.close()
        raise PM.PackError(f"{pack}: {e}") if isinstance(e, PM.PackError) else e


def verify(pack, sig=None, loader_abi=PM.ABI, trusted=None, arch=None, store=None):
    """Stage everything, check it, discard the copy; returns the manifest."""
    st = stage(pack, sig, loader_abi, trusted, arch, store=store)
    st.close()
    return st.manifest
