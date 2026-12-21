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
