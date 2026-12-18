"""Conservative, non-destructive helpers for notation and alignment."""
from collections import defaultdict
import math


def distinct_notes(instruments, enabled=True):
    """Keep one representative of near-identical cross-track note events.

    Never merge events within one track. Match one-to-one against representatives,
    requiring matching pitch, start/end and substantial duration overlap.
    Objects are returned by reference but never modified.
    """
    rows=[(float(n.start), int(n.pitch), i, j, n)
                for i,inst in enumerate(instruments) if not getattr(inst,'is_drum',False)
                for j,n in enumerate(inst.notes) if math.isfinite(n.start) and math.isfinite(n.end) and n.end>n.start]
    if not enabled:
        return [r[-1] for r in rows],0
    rows.sort(key=lambda r:r[:4])
    families={i:int(getattr(inst,"program",0))//8 for i,inst in enumerate(instruments)}
    kept=[]; recent=defaultdict(list); removed=0
    for start,pitch,track,_,note in rows:
        group=(families[track],pitch)
        near=[g for g in recent[group] if start-g[0]<=.0200001]
        recent[group]=near
        match=None
        for g in near:
            a,other,tracks=g
            if track in tracks: continue
            d1=other.end-other.start; d2=note.end-note.start
            overlap=min(other.end,note.end)-max(other.start,note.start)
            if abs(note.end-other.end)<=.025 and overlap>=.8*max(d1,d2):
                match=g; break
        if match is not None:
            match[2].add(track); removed+=1
        else:
            near.append((start,note,{track})); kept.append(note)
    return kept,removed


def slide_pairs_from_pitch(notes, pitch, periodic, active, flux, step_sec, offset_ms):
    """Suggest only clear, continuous monophonic pitch transitions.

    Return original note-start identities; no inferred slide is asserted when
    signal is weak, discontinuous, ambiguous or followed by a strong attack.
    """
    import numpy as np
    seq=sorted(notes,key=lambda x:(x[0],x[2],x[1]))
    output=[]; shift=offset_ms/1000
    for (a,b,p),(c,d,q) in zip(seq,seq[1:]):
        delta=q-p
        if not 1<=abs(delta)<=9 or c-a<.08 or d-c<.06 or not -.09<=c-b<=.07: continue
        center=c+shift
        lo=max(0,int(round((center-.125)/step_sec)))
        hi=min(len(pitch),int(round((center+.10)/step_sec))+1)
        if hi-lo<15: continue
        values=pitch[lo:hi]; valid=active[lo:hi]&(periodic[lo:hi]>=.58)&np.isfinite(values)
        progress=(values-p)/delta
        # consecutive frames near the originating and target pitches
        pre=np.flatnonzero(valid & (abs(values-p)<=.35) & (np.arange(lo,hi)*step_sec <= center+.025))
        if not len(pre): continue
        target=valid & (abs(values-q)<=.35)
        # Only the first frame of a target-pitch run is a transition end;
        # later frames of a stationary pitch must not inflate ramp duration.
        first_target=target & ~np.r_[False,target[:-1]]
        post=np.flatnonzero(first_target & (np.arange(lo,hi)*step_sec>=center-.07))
        best=None
        for j in post:
            before=pre[pre<j]
            if not len(before): continue
            i=int(before[-1]); j=int(j)
            # 80-ms pitch windows can smooth an abrupt note change. Reject
            # short ramps, especially a single semitone; false positives are
            # worse than missed articulations in an automatic tablature.
            min_transition=.080 if abs(delta)==1 else .065
            if not min_transition-1e-9<= (j-i)*step_sec <=.15: continue
            v=progress[i:j+1]; ok=valid[i:j+1]
            if not ok.all(): continue
            inner=v[1:-1]
            if np.sum((inner>.15)&(inner<.85))<4: continue
            dv=np.diff(v)
            if np.max(abs(dv))>.40 or np.sum(np.maximum(-dv,0))>.20: continue
            if j+3>=len(values) or not np.all(valid[j:j+4] & (abs(values[j:j+4]-q)<=.5)): continue
            if i<2 or not np.all(valid[i-2:i+1] & (abs(values[i-2:i+1]-p)<=.5)): continue
            # A strong separate transient argues against a continuous legato slide.
            if float(np.max(flux[lo+i:lo+j+1]))>.82: continue
            best=(i,j); break
        if best:
            output.append({'start1':round(float(a),6),'pitch1':int(p),'start2':round(float(c),6),'pitch2':int(q),
                           'transition_ms':round((best[1]-best[0])*step_sec*1000), 'offset_ms':int(offset_ms)})
    return output
