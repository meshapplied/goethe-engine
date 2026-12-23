"""goethe-engine: serve | rl check | turn | index verify|build | pack match|verify|show|need|runs|plan|build|sign|check."""
import sys

USAGE = """usage: goethe-engine serve [--host H --port P --context-length N --max-running-requests N --max-waiting-requests N
                            --request-timeout S --max-num-batched-tokens N --long-prefill-token-threshold N
                            --served-model-name S --api-key K --pack FILE.gcpack [--overlay O]... --weights PATH... [--tokenizer DIR] [--device N]]
       goethe-engine rl check [serve flags] [--requests N --tokens N --tol X]   (is a rollout's logprob what prefill scores: exit 0 yes, 1 no)
       goethe-engine turn DIR                                   (what a model's turn holds: {"reasoning", "tools"})
       goethe-engine index verify --index F --sig F [--last-serial N]
       goethe-engine index build --pack F [--pack F]... --serial N --expires T --key PEM --out DIR [--index F --sig F] [--tier T] [--min-engine V]
       goethe-engine pack match --index F --sig F --model-dir DIR --arch sm_XX [--last-serial N] [--tier T]
       goethe-engine pack need PREFIX --model-dir DIR [--arch sm_XX --sku S --numerics ..]
       goethe-engine pack verify FILE [--sig F] [--overlay O]... [--arch sm_XX] [--partial --model-dir DIR] | pack show FILE [--sig F]
       goethe-engine pack runs FILE [--sig F]     (does the visible device run this pack: one JSON line; exit 0 yes, 3 no, 1 error)
       goethe-engine --version | --help"""


def turn_parser():
    import argparse
    ap = argparse.ArgumentParser(prog="goethe-engine turn")
    ap.add_argument("dir", help="a Hugging Face tokenizer directory")
    return ap


def turn(d):
    """{"reasoning", "tools"}: the parts of the turn format the engine reads this tokenizer's output by (tokenizer.TURNS); false without one."""
    from .text.tokenizer import HFTokenizer, kinds
    k = kinds(HFTokenizer(d).turn)
    return dict(reasoning="reasoning" in k, tools="tool" in k)


def rl_parser():
    import argparse
    from .core import numerics
    ap = argparse.ArgumentParser(prog="goethe-engine rl check")
    ap.add_argument("--ref", action="store_true", help="the CPU reference model")
    ap.add_argument("--pack", metavar="FILE")
    ap.add_argument("--weights", nargs="+", metavar="PATH")
    ap.add_argument("--numerics", choices=numerics.KEYWORDS, default=numerics.DEFAULT)
    ap.add_argument("--device", type=int, default=-1)
    ap.add_argument("--requests", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--tol", type=float, default=0.0, help="largest |logprob difference| that passes (default 0: bit for bit)")
    return ap


def rl_check(argv):
    """goethe-engine rl check: `check` on the engine these flags open as serve --mode rl opens it. One JSON line; exit 0 ok, 1 a logprob differs or
    the open is refused."""
    import json
    from .core.errors import EngineError
    from .modes.rl import check
    from .serve import cli as SC
    a = rl_parser().parse_args(argv)
    sa = SC.parser().parse_args([])
    sa.mode = "rl"
    for k in ("ref", "pack", "weights", "numerics", "device"):
        setattr(sa, k, getattr(a, k))
    try:
        r = check(SC.build(sa)[0], requests=a.requests, tokens=a.tokens, tol=a.tol)
    except (EngineError, RuntimeError, SystemExit) as x:
        print(f"goethe-engine: rl check: {x}", file=sys.stderr)
        return 1
    print(json.dumps(r))
    return 0 if r["ok"] else 1


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if a[:1] in (["-h"], ["--help"]):
        print(USAGE)
        return 0
    if a[:1] == ["--version"]:
        from . import __version__
        print(__version__)
        return 0
    if a[:1] == ["serve"]:
        from .serve import cli as SC
        return SC.main(a[1:]) or 0
    if a[:2] == ["rl", "check"]:
        return rl_check(a[2:])
    if a[:1] == ["turn"]:
        import json
        try:
            print(json.dumps(turn(turn_parser().parse_args(a[1:]).dir)))
        except (OSError, ValueError) as e:
            print(f"goethe-engine: turn: {e}", file=sys.stderr)
            return 1
        return 0
    if a[:2] in (["index", "verify"], ["index", "build"]) or a[:2] == ["pack", "match"]:
        from .pack import index
        return index.main(a[1:])
    if a[:1] == ["pack"] and a[1:2] in (["verify"], ["show"], ["need"], ["runs"], ["plan"], ["build"], ["sign"], ["check"], ["-h"], ["--help"]):
        from .pack import cli as PC
        PC.main(a[1:])
        return 0
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
