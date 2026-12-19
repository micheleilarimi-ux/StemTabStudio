"""Conservative acoustic refinements for already sync-verified paired RoFormer MIDI.
Only propose edits keyed to original shifted note identities. No new attacks,
no pitch edits, no articulation inference, no source changes.
"""
import math
import numpy as np


def _groups(notes, window=.025):
    groups=[]
    for n in sorted(notes):
        if not groups or n[0]-groups[-1][0][0]>window:
            groups.append([n])
        else: groups[-1].append(n)
    return groups


def _identity(n):
    return dict(start_sec=round(n[0],6),end_sec=round(n[1],6),pitch=n[2])


def _portion(env,step,s,e):
    return env[max(0,int(math.ceil(s/step))):min(len(env),int(math.floor(e/step)))]


def _power(env):
    return float(10*np.log10(max(1e-20,np.mean(10**(env/10))))) if len(env) else None


def phrase_bleed(notes, blocked, own, peer, sr, a, b, step, harmonic):
    """Minimum three adjacent mono/dyad attacks with independent acoustic
    support in the opposite stem. Flag weaker evidence but never delete an
    entire phrase wholesale. Note-span RMS and overlapping spectral samples
    veto strong target notes.
    """
    out=[]; review=[]; chain=[]
    groups=_groups(notes)
    def finish():
        if len(chain)<3:return
        # A phrase is bounded by nearby MIDI attacks, not fixed song sections.
        good=[]
        for group in chain:
            hits=[]
            for n in group:
                s,e,p=n
                if n in blocked or e-s<.10:continue
                x=_portion(a,step,s,e);y=_portion(b,step,s,e)
                l,r=_power(x),_power(y)
                if l is None or r is None or r-l<15 or r < -39:continue
                margin=min(.06,(e-s)*.30)
                # The harmonic callback uses 100 ms FFT windows. At 100 ms
                # note duration the three centers span only 40 ms: retain all
                # veto checks, but do not treat them as independent pitch evidence.
                times=np.linspace(s+margin,e-margin,min(10,max(3,int((e-s)/.1))))
                u=[harmonic(own,sr,t,p) for t in times];v=[harmonic(peer,sr,t,p) for t in times]
                if any(z is None for z in u+v):continue
                gap=np.asarray(v)-np.asarray(u)
                if np.median(gap)>=12 and np.min(gap)>=8 and max(u)<=-34 and np.median(v)>=-42:
                    hits.append(dict(_identity(n),reason='phrase_peer_dominant',peer_rms_gap_db=round(r-l,2),harmonic_gap_db=round(float(np.median(gap)),2)))
            good.append(hits)
        # Three successive supported attack groups; ambiguous pitches within
        # a group and adjacent independently sounding notes are kept.
        run=[]
        for hits in good+[[]]:
            if hits:run.append(hits)
            else:
                if len(run)>=3:out.extend(row for hits in run for row in hits)
                run=[]
        start=chain[0][0][0];end=max(n[1] for g in chain for n in g)
        l,r=_power(_portion(a,step,start,end)),_power(_portion(b,step,start,end))
        if l is not None and r is not None and r-l>=6:
            review.append(dict(start_sec=round(start,3),end_sec=round(end,3),attacks=len(chain),peer_rms_gap_db=round(r-l,1)))
    for group in groups:
        if len(group)>2 or len({n[2] for n in group})!=len(group):
            finish();chain=[];continue
        if chain and group[0][0]-max(n[1] for n in chain[-1])>.18:
            finish();chain=[]
        chain.append(group)
    finish()
    return out,review


def short_releases(notes, blocked, env, step):
    """Recover real short gaps inside regularly repeated 2–6-note chords.
    Require at least 3 locally regular attacks and a deep, sustained
    post-attack gap before the next expected pulse. Do not invent missing
    attacks, remove notes or require a fixed tempo. No mono-note edits.
    """
    groups=_groups(notes);candidates={}
    starts=[g[0][0] for g in groups]
    def chord(g):
        return 2<=len(g)<=6 and len({n[2] for n in g})==len(g)
    for i,group in enumerate(groups):
        if not chord(group) or any(n in blocked for n in group):continue
        s=starts[i]
        # Context must contain a periodic series of chord attacks, including
        # this one. Adjacent double periods are permitted as missing attacks.
        local=[starts[j+1]-starts[j] for j in range(max(0,i-3),min(len(groups)-1,i+3)) if chord(groups[j]) and chord(groups[j+1])]
        valid=[d for d in local if .28<=d<=.65]
        if len(valid)<2:continue
        period=float(np.median(valid))
        if sum(abs(d-period)<=.15*period for d in valid)<2:continue
        # A consecutive chord triple must include this attack. Allow triples
        # on either side at phrase boundaries, and double periods as before.
        def regular(d):
            return abs(d-period)<=.15*period or abs(d-2*period)<=.18*period
        if not any(
            all(chord(groups[j]) for j in range(k,k+3))
            and all(regular(starts[j+1]-starts[j]) for j in range(k,k+2))
            for k in range(max(0,i-2),min(i,len(groups)-3)+1)
        ):continue
        if not any(chord(groups[j]) and len({n[2] for n in group}&{n[2] for n in groups[j]})>=2 for j in range(max(0,i-2),min(len(groups),i+3)) if i!=j):continue
        ends=[n[1] for n in group]
        if max(ends)-min(ends)>.065 or min(ends)-s<.70*period:continue
        peak=_portion(env,step,s+.025,s+min(.18,.48*period))
        if len(peak)<3 or np.max(peak)<-42:continue
        threshold=min(-48.,float(np.max(peak))-22)
        # Only the actual silence immediately before the next expected beat
        # can shorten the chord. Require at least 55ms and a 45ms saving.
        end_limit=min(s+period-.025,min(ends))
        end_idx=min(len(env),int(math.floor(end_limit/step)))
        first=max(0,int(math.ceil((s+max(.10,.30*period))/step)))
        nquiet=max(3,math.ceil(.055/step))
        j=end_idx
        while j>first and env[j-1]<=threshold:j-=1
        if end_idx-j<nquiet:continue
        release=j*step+.015
        if min(ends)-release<.045 or release-s<.10:continue
        for n in group:
            if n[0]+.075<release<n[1]-.035:
                candidates.setdefault(i,[]).append(dict(_identity(n),new_end_sec=round(release,6),reason='short_chord_release'))
    # A single isolated deep dip may be an effect, not a rhythmic release.
    # Require another acoustically confirmed release in the nearby chord run.
    return [row for i,rows in candidates.items() if any(j in candidates for j in range(max(0,i-3),i+4) if j!=i) for row in rows]
