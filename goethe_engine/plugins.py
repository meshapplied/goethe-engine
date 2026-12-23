"""Plugins: the platform backends a pack runs on, the model types the engine serves, the modes and host drafters of the decoder engine,
and the device mesh a backend opens on.

platform  a device family and its runtime (Platform: backend factory, device query with its arch rule, free memory, availability,
          the parallel axes it runs as rank handles in lockstep): cuda (gc-c, abi/gc.h) now; metal is a spike (mlx executor, reference models only)
mode      a way to run the decoder engine, a composition of its own primitives (an engine.Mode: rl, rollouts a trainer's logprobs match)
drafter   a host drafter factory (spec.Drafter): ngram, tree (drafters.py)
model type  how a model is served: decoder (Engine: prefill, decode, speculative rounds), embedding (EmbedRunner: one pooled encoder
          pass per sequence, no decode loop), encoder-decoder (Seq2SeqRunner: the encoder once per sequence into a cross KV pool, then
          the Engine loop; whisper-style ASR, nemotron speech), media (MediaRunner: prompt chunks, media items encoded into rows by the
          pack's media library, then the decode)
mesh      devices and parallel axes (dp tp pp ep sp); the API takes a mesh everywhere; dp is N backends (open_replicas); any other axes, at
          any sizes, are prod(sizes) rank handles behind one MeshBackend (mesh.py) where the platform runs every one of them and the pack
          declares that mesh; Mesh.groups is the one collective plan (each rank's group and rank along each axis); the rest refuse typed

Each table is the core's entries plus the entry points installed packages declare in its group (goethe_engine.platforms, .modes,
.model_types, .drafters; importlib.metadata), each loaded when first named: a plugin needs no edit here. A parallel axis is an entry
of pack.MESH_AXES."""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import entry_points
import json
import math
import os
from dataclasses import dataclass, field

from .pack import fit as PF, manifest as PM, select as PS, verify as PV
from .backends.mesh import unique_id
from .core.errors import InvalidParameter


def _gc_c(pack, weights, *, mesh, model_type="decoder", **kw):
    if model_type == "embedding":
        from .models.embed import GcEmbed
        return GcEmbed(pack, weights, device=mesh.devices[0], **kw)
    if model_type == "media":
        from .models.media import GcMedia
        return GcMedia(pack, weights, device=mesh.devices[0], **kw)
    if model_type == "encoder-decoder":
        from .models.seq2seq import GcSeq2Seq
        return GcSeq2Seq(pack, weights, device=mesh.devices[0], **kw)
    from .backends.gc.backend import GcBackend
    return GcBackend(pack, weights, device=mesh.devices[kw.get("rank", 0)], **kw)   # a rank handle: its own device of the group


def _metal(pack, weights, *, mesh, model_type="decoder", **kw):
    """Spike: serves a ref.RefModel passed as weights (pack None) through the mlx executor; pack files are not served on metal yet."""
    from .backends.ref import RefModel
    if model_type != "decoder" or not isinstance(weights, RefModel):
        raise NotImplementedError("platform metal: serves only decoder reference models (weights=RefModel, pack=None) so far")
    from .backends.mlx_exec import MlxBackend
    return MlxBackend(weights, **kw)


def _metal_device(i=None):
    from .backends.mlx_exec import device
    return device(i)


def _metal_available():
    try:
        from .backends.mlx_exec import available
        return available()
    except ImportError:
        return False


def _cuda_available():
    try:
        cu, n = ctypes.CDLL("libcuda.so.1"), ctypes.c_int()
        return cu.cuInit(0) == 0 and cu.cuDeviceGetCount(ctypes.byref(n)) == 0 and n.value > 0
    except OSError:
        return False


@dataclass(frozen=True)
class Platform:
    backend: object         # (pack, weights, *, mesh, model_type, **kw) -> a backend of that model type
    device: object          # ordinal (None: the default) -> device record {platform, name, sms, ..., arch_ok(dev, requires, m) -> reason}
    free: object            # ordinal -> free device bytes, or None
    available: object       # () -> True when a device of this platform is visible
    axes: frozenset = frozenset()  # the mesh axes (not dp) it runs: one handle per rank (backend(..., rank=, mesh_blob=)) in lockstep under a MeshBackend
    mesh_id: object = None  # (pack, mesh) -> the id every rank of one group opens with (NCCL unique id), made once per group


def _decoder(backend, cfg, mode=None, **kw):
    from .core.engine import Engine
    return Engine(backend, cfg, mode=None if mode is None else open_mode(mode), **kw)


def _embedding(backend, cfg):
    from .models.embed import EmbedRunner
    return EmbedRunner(backend, cfg)


def _seq2seq(backend, cfg, **kw):
    from .models.seq2seq import Seq2SeqRunner
    return Seq2SeqRunner(backend, cfg, **kw)


def _media(backend, cfg):
    from .models.media import MediaRunner
    return MediaRunner(backend, cfg)


def _rl():
    from .modes.rl import RL
    return RL()


def _ngram(**kw):
    from .models.drafters import NgramDrafter
    return NgramDrafter(**kw)


def _tree(m, **kw):
    from .models.drafters import TreeDrafter
    return TreeDrafter(m, **kw)


class Table(dict):
    """A registry: the core's entries, then the entry points of group that installed packages declare, each loaded the first time its
    name is used and checked to be a kind (else a callable); a core entry wins over a plugin's of the same name. One metadata scan per
    table, on the first name the core lacks."""

    def __init__(self, group, core, kind=None):
        super().__init__(core)
        self.group, self.kind, self._eps = group, kind, None

    def _plugins(self):
        if self._eps is None:
            self._eps = {ep.name: ep for ep in entry_points(group=self.group)}
        return self._eps

    def __missing__(self, name):
        ep = self._plugins().get(name)
        if ep is None:
            raise KeyError(name)
        v = ep.load()
        if not (isinstance(v, self.kind) if self.kind else callable(v)):
            raise TypeError(f"{self.group} plugin {name!r}: {type(v).__name__}, not a {self.kind.__name__ if self.kind else 'callable'}")
        self[name] = v
        return v

    def __contains__(self, name):
        return dict.__contains__(self, name) or name in self._plugins()

    def __iter__(self):
        return iter(list(dict.keys(self)) + sorted(n for n in self._plugins() if not dict.__contains__(self, n)))

    def get(self, name, default=None):
        return self[name] if name in self else default

    def keys(self):
        return list(self)

    def items(self):
        return [(k, self[k]) for k in self]

    def values(self):
        return [self[k] for k in self]


PLATFORMS = Table("goethe_engine.platforms", {"cuda": Platform(_gc_c, PS.device, PF.device_free, _cuda_available, axes=frozenset({"tp", "ep"}),
                                                               mesh_id=lambda pack, mesh: unique_id()),
                                              "metal": Platform(_metal, _metal_device, lambda i: None, _metal_available)}, Platform)
MODES = Table("goethe_engine.modes", {"rl": _rl})   # name -> () -> its engine.Mode hooks (open_mode, rl.py)


def open_mode(name):
    """The Mode hooks of mode name (MODES), built for one engine (Engine(mode=)); an unknown name refused typed."""
    from .core.engine import Mode
    if name not in MODES:
        raise InvalidParameter(f"mode {name!r}: one of {', '.join(MODES)}", "mode")
    hooks = MODES[name]()
    if not isinstance(hooks, Mode):
        raise TypeError(f"mode {name!r}: plugins.MODES builds an engine.Mode, not {type(hooks).__name__}")
    hooks.name = name
    return hooks


MODEL_TYPES = Table("goethe_engine.model_types", {"decoder": _decoder, "encoder-decoder": _seq2seq, "embedding": _embedding,
                                                  "media": _media})   # model.type -> runner factory
DRAFTERS = Table("goethe_engine.drafters", {"ngram": _ngram, "tree": _tree})   # name -> host drafter factory (spec.Drafter)


@dataclass(frozen=True)
class Mesh:
    """Devices (ordinals; -1 = the current device) and the parallel axes {dp|tp|pp|ep|sp: size} laid over them (product = devices)."""
    devices: tuple = (-1,)
    axes: dict = field(default_factory=dict)

    def __post_init__(self):
        PM.mesh_key(self.axes)
        if math.prod(self.axes.values()) != len(self.devices):
            raise ValueError(f"mesh axes {self.axes} span {math.prod(self.axes.values())} devices, {len(self.devices)} given")

    @classmethod
    def single(cls, device=-1):
        return cls((device,), {})

    @property
    def size(self):
        return len(self.devices)

    @property
    def key(self):
        """The manifest form (bucket "mesh"): {axis: size} of the axes above 1."""
        return dict(PM.mesh_key(self.axes))

    def groups(self, rank):
        """The collective plan of rank (an index into devices): ranks lie row-major over the key's sorted axes (dp outermost, tp fastest),
        and along each axis the ranks that share every other coordinate are one group. {axis: (group, rank in it, its size)}, groups
        numbered 0 .. size / axis size - 1 per axis."""
        key, coord = list(self.key.items()), {}
        for a, n in reversed(key):
            rank, coord[a] = divmod(rank, n)
        out = {}
        for a, n in key:
            g = 0
            for b, m in key:
                g = g * m + coord[b] if b != a else g
            out[a] = (g, coord[a], n)
        return out


def pack_type(pack):
    """model.type of a pack file's manifest (unverified: it only picks the backend class, which verifies the pack and refuses
    what is not one; an unreadable file reads as the default type so that refusal is the backend's)."""
    m = _manifest(pack)
    return model_type(m) if isinstance(m, dict) else PM.MODEL_TYPE


def _manifest(pack):
    path = pack[0] if isinstance(pack, (list, tuple)) else pack
    try:
        with open(path, "rb") as f:
            return json.loads(PV.read_container(f, os.path.getsize(path))[2])
    except (OSError, ValueError, PM.PackError):
        return None


def platform_of(pack):
    """The platform to open pack on: the one registered platform its buckets name; among several, the one whose devices are visible;
    several visible (or an unreadable pack with several visible platforms) fail closed: pass platform= explicitly."""
    m = _manifest(pack)
    named = sorted({PM.axes(b)[0] for b in m["buckets"]}) if m and isinstance(m.get("buckets"), list) else []
    have = [p for p in named if p in PLATFORMS]
    if len(have) == 1:
        return have[0]
    seen = [p for p in (have or [k for k in PLATFORMS if k != "metal"]) if PLATFORMS[p].available()]  # metal serves no pack: never a fallback guess
    if len(seen) == 1:
        return seen[0]
    raise PM.PackError(f"platform: the pack names {named or 'none readable'}, visible plugins {seen or 'none'}; pass platform= explicitly")


def open_backend(pack, weights, *, mesh=None, platform=None, model_type=None, **kw):
    """The backend of pack on mesh (default one device) for platform (default: platform_of the pack) and model type (default: the
    manifest's): the one entry serve and callers use."""
    mesh = mesh or Mesh.single()
    platform = platform or platform_of(pack)
    if platform not in PLATFORMS:
        raise ValueError(f"platform {platform!r}: one of {sorted(PLATFORMS)} (a plugin registers more: entry point group {PLATFORMS.group})")
    plat, ranked = PLATFORMS[platform], set(mesh.key) - {"dp"}
    if ranked - plat.axes:
        raise NotImplementedError(f"mesh {mesh.axes}: platform {platform} runs {' '.join(sorted(plat.axes)) or 'no'} parallel axes in lockstep, "
                                  f"not {' '.join(sorted(ranked - plat.axes))}")
    if "dp" in mesh.key:
        raise ValueError(f"mesh {mesh.axes}: a dp mesh is N backends (each its other axes' group): use open_replicas")
    if ranked:
        return _open_mesh(pack, weights, mesh, plat, platform, model_type, **kw)
    t = model_type or pack_type(pack)
    if t not in MODEL_TYPES:
        raise ValueError(f"model type {t!r}: one of {sorted(MODEL_TYPES)} (a plugin registers more: entry point group {MODEL_TYPES.group})")
    return PLATFORMS[platform].backend(pack, weights, mesh=mesh, model_type=t, **kw)


def _open_mesh(pack, weights, mesh, plat, platform, model_type, *, mesh_blob=None, consensus=False, mesh_algo=None, mesh_proto=None, **kw):
    """A lockstep group: one rank handle per device (rank = index in mesh.devices), opened together (the ranks' communicator init
    rendezvous), under a MeshBackend. Refused unless the pack declares a bucket of this mesh. Each group of Mesh.groups gets its own
    communicator id, 256 hex digits, from plat.mesh_id (mesh_blob: the id of a mesh of one group); each rank opens with its own gcmesh
    blob, one line per axis. mesh_algo / mesh_proto: NCCL_ALGO / NCCL_PROTO the blob pins (the runtime needs them when the pack's all_reduce is nccl)."""
    from .backends.mesh import MeshBackend, rank_blob
    m = _manifest(pack)
    if m is None:
        raise PM.PackError(f"mesh {mesh.axes}: the pack's manifest is unreadable")
    PM.restrict(m, platform=platform, mesh=mesh.key)   # PackError unless the manifest declares this mesh
    t = model_type or pack_type(pack)
    if t != "decoder":
        raise NotImplementedError(f"mesh {mesh.axes}: only decoder packs run in lockstep, not {t}")
    plan = [mesh.groups(r) for r in range(mesh.size)]
    names = sorted({(a, g) for p in plan for a, (g, _, _) in p.items()})
    if mesh_blob is not None and len(names) > 1:
        raise ValueError(f"mesh {mesh.axes}: {len(names)} groups need one communicator id each; mesh_blob names one (leave it unset)")
    if mesh_blob is None and plat.mesh_id is None:
        raise NotImplementedError(f"mesh {mesh.axes}: platform {platform} has no mesh_id; pass mesh_blob=")
    ids = {k: mesh_blob if mesh_blob is not None else plat.mesh_id(pack, mesh) for k in names}
    ids = {k: v if isinstance(v, str) else v.decode() for k, v in ids.items()}
    with ThreadPoolExecutor(mesh.size) as ex:   # all ranks at once: opening one blocks until its peers join
        fs = [ex.submit(plat.backend, pack, weights, mesh=mesh, model_type=t, rank=r, mesh_blob=rank_blob(
                  {a: (i, n, ids[a, g]) for a, (g, i, n) in p.items()}, mesh_algo, mesh_proto), **kw) for r, p in enumerate(plan)]
        done, err = [], None
        for f in fs:
            try:
                done.append(f.result())
            except BaseException as e:
                err = err or e
    if err is not None:
        for b in done:
            b.close()
        raise err
    return MeshBackend(done, consensus)


def open_replicas(pack, weights, mesh, **kw):
    """One backend per dp replica, each the next devices with the mesh's other axes (open_backend: one device alone, or a lockstep group)."""
    rest = {k: v for k, v in mesh.axes.items() if k != "dp"}
    r = mesh.size // mesh.axes.get("dp", 1)
    return [open_backend(pack, weights, mesh=Mesh(mesh.devices[i:i + r], rest), **kw)
            for i in range(0, mesh.size, r)]


def model_type(m):
    """The model type of a manifest (model.type, default decoder)."""
    t = ((m or {}).get("model") or {}).get("type", PM.MODEL_TYPE)
    if t not in MODEL_TYPES:
        raise PM.PackError(f"model type {t!r}: this engine knows {sorted(MODEL_TYPES)}")
    return t


def runner(backend, cfg, **kw):
    """The serving loop of the backend's model type (a backend without a manifest, the reference model, is a decoder)."""
    m = getattr(backend, "m", None)          # GcBackend: its manifest; the reference backend: a model object
    t = "embedding" if hasattr(backend, "embed") else "media" if hasattr(backend, "encode_audio") else \
        "encoder-decoder" if hasattr(backend, "encode") else \
        model_type(m if isinstance(m, dict) else None)
    return MODEL_TYPES[t](backend, cfg, **kw)
