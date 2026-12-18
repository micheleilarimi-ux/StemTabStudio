"""Conservative notation-only release grouping for repeated guitar chords.
Never add, delete or move attacks. Do not infer strum techniques or tremolo.
"""
from bisect import bisect_left
from collections import defaultdict
from statistics import median


def align_repeated_releases(events, grid, subdivisions):
    """Events: (step, length, pitch, velocity, raw_start, raw_end).

    Only repeated, identical pitch sets at neighboring attacks qualify. Merge
    one- or two-grid-step discrepancies when raw release times are within 35 ms.
    Require a shared sustain and at least two fine units of chord duration.
    A later attack of any constituent pitch bounds the common release.
    Remove only a single artificial fine-grid rest between consecutive identical
    chords when the MIDI releases and next attacks are effectively contiguous.
    """
    out=list(events)
    if subdivisions != 8 or not out:
        return out
    groups=defaultdict(list)
    for i,e in enumerate(out):
        groups[e[0]].append(i)
    steps=sorted(groups)
    signatures={s:frozenset(out[i][2] for i in groups[s]) for s in steps}
    for k,s in enumerate(steps):
        ids=groups[s]; sig=signatures[s]
        if len(sig)<2 or len(sig)!=len(ids) or len(sig)>6:
            continue
        nearby=steps[max(0,k-1):k]+steps[k+1:k+2]
        if not any(signatures[t]==sig and abs(t-s)<=2*subdivisions for t in nearby):
            continue
        notes=[out[i] for i in ids]
        releases=[e[5] for e in notes]; ends=[s+e[1] for e in notes]
        if max(releases)-min(releases)>.035 or min(ends)<s+2 or not 1<=max(ends)-min(ends)<=2:
            continue
        if max(e[4] for e in notes)-min(e[4] for e in notes)>.020:
            continue
        # Pick an existing lattice release closest to the raw median; ties
        # prefer the shorter duration, avoiding manufactured sustain.
        target=min(set(ends),key=lambda t:(abs(grid[t]-median(releases)),t))
        if any(signatures[t]&sig for t in steps[k+1:bisect_left(steps,target)]):
            continue
        # Each edit must remain small in physical time as well as score units.
        if any(abs(grid[target]-e[5])>.065 for e in notes):
            continue
        for i in ids:
            e=out[i];out[i]=(e[0],target-s,*e[2:])
    for s,t in zip(steps,steps[1:]):
        ids=groups[s]; sig=signatures[s]
        if not 2<=len(sig)<=6 or len(sig)!=len(ids) or signatures[t]!=sig or len(groups[t])!=len(sig) or t-s>2*subdivisions:
            continue
        notes=[out[i] for i in ids]; next_notes=[out[i] for i in groups[t]]
        if any(s+e[1]!=t-1 for e in notes):
            continue
        nxt={e[2]:e[4] for e in next_notes}
        # Raw MIDI contiguous, not a deliberate staccato gap. Extend only
        # one fine step and never beyond the next notated attack.
        if any(abs(nxt[e[2]]-e[5])>.012 or abs(grid[t]-e[5])>.065 for e in notes):
            continue
        for i in ids:
            e=out[i];out[i]=(e[0],t-s,*e[2:])
    return out
