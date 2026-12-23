"""Numerics keywords of every command line: the least a request accepts of a bucket.

tolerance     KL-bounded; any bucket that meets it serves (an invariant or reference bucket does), the fastest one runs  [default]
invariant     batch-invariant (BI): the same output whatever else is batched, opt-in
invariant-hp  batch-invariant with 16-bit activations (BIH), opt-in
reference     bitwise llama.cpp validation tier (E0), opt-in
The receipt's tier names the bucket that ran, which may be stricter than the request."""

KEYWORDS = ("tolerance", "invariant", "invariant-hp", "reference")
DEFAULT = "tolerance"


def resolve(numerics, act="auto"):
    """(keyword, act) -> (tier: tolerance | invariant | reference, act); invariant-hp is invariant with a16 unless an act is asked."""
    n = numerics.strip().lower()
    if n not in KEYWORDS:
        raise ValueError(f"numerics {numerics!r}: one of {' '.join(KEYWORDS)}")
    return ("invariant" if n == "invariant-hp" else n), ("a16" if n == "invariant-hp" and act == "auto" else act)


CHOICES = KEYWORDS


TIERS = {"exact": "reference", "batch_invariant": "invariant", "tolerance": "tolerance"}   # buckets[].determinism -> tier
ORDER = ("tolerance", "invariant", "reference")                                            # weakest to strictest contract


def tier(backend):
    """The tier of the bucket that runs on backend (the receipt's `tier`); a backend without a pack (the reference model, a mock) is reference."""
    b = getattr(backend, "bucket", None)
    return TIERS.get(b.get("determinism"), b.get("determinism")) if getattr(backend, "stage", None) is not None and b is not None else "reference"
