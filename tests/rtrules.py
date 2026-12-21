"""What the runtime refuses in a step (brazer gc/rt/rt.cu step_, UNSUPPORTED or ARG before any launch), for the fake backends: a fake that
serves more than rt.cu hides an engine that sends work the runtime would fail. The C mock (gck_mock.c spec_check) refuses the same."""


def refuse(work, host=False, pair=True):
    """Raise RuntimeError for the first item rt.cu would refuse; host: the step asks for logits (GC_S_HOST_LOGITS)."""
    for i, w in enumerate(work):
        if w.feats or (w.spec and not pair):
            raise RuntimeError("UNSUPPORTED: feats, prev-token items, or a round on a handle opened without its drafter")
        if w.spec and (len(w.tokens) != 1 or w.want != 1 or host or w.bitmask is not None):
            raise RuntimeError("UNSUPPORTED: a round is one anchor, one wanted token, device picks, no bitmask")
        if w.parents is not None and any(p != j - 1 for j, p in enumerate(w.parents)):
            raise RuntimeError("UNSUPPORTED: a tree verify: this pack verifies chains only")
        if not host and w.want and not (w.greedy or w.sample):
            raise RuntimeError("ARG: tokens out for an item neither greedy nor sampled")
        if any(v.sid == w.sid and (v.spec or w.spec) for v in work[:i]):
            raise RuntimeError("ARG: a round's sequence in another item of the step")
