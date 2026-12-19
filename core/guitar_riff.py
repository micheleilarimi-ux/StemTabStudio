"""Experimental, conservative MuScriptor-Large distorted-guitar refinement.

No source writes, no model inference, no automatic copying of pitches between
different chords. A proof is bound to the exact input notes and audio offset.
The beat repair works solely on supported four-beat anchors; ambiguous riffs
and timbres are reported rather than forced into a repeated pattern.
"""
from bisect import bisect_left
from collections import Counter
import hashlib
import json
import math
from statistics import median

import numpy as np
import soundfile as sf

REVISION = 1
TAB = "guitar_distorted"


def eligible(tab, options):
    return (tab == TAB and options.get("muscriptor_riff_engine") is True
            and options.get("guitar_riff_refinement", False)
            and options.get("filter_ghost_notes", True)
            and not options.get("guitar_treated_audio"))


def _nearest(times, t):
    k = min(len(times)-1, bisect_left(times, t))
    return k-1 if k and abs(times[k-1]-t) <= abs(times[k]-t) else k


def repair_beats(beats, downbeats, bpm):
    """Repair only a short span bracketed by reliable downbeats.

    Every interior measure must have a detected downbeat close to its
    predicted phase. A preceding and following regular measure corroborate
    4/4; an orphan half-beat/downbeat or real meter change is not enough.
    """
    from tab_engine import _valid_times, _repair_beats
    bt, db = _valid_times(beats), _valid_times(downbeats)
    if len(bt) < 20 or len(db) < 6:
        return bt, db, []
    repaired, ibi = _repair_beats(bt, db, bpm)
    bar = 4*ibi
    normal = lambda a, b: abs(b-a-bar) <= .12*bar
    if sum(normal(a,b) for a,b in zip(db,db[1:])) < max(4, .55*(len(db)-1)):
        return bt, db, []
    proposals = []
    for i in range(1,len(db)-2):
        if not normal(db[i-1],db[i]):
            continue
        a = db[i]
        for j in range(i+2,min(len(db)-1,i+12)):
            b = db[j]
            n = round((b-a)/bar)
            if n < 2 or n > 4 or abs((b-a)/(4*n)-ibi) > .07*ibi:
                continue
            if not normal(b,db[j+1]):
                continue
            step=(b-a)/(4*n)
            # Every barline has an actual observation, near the predicted phase.
            anchors=[a]+[min(db[i+1:j],key=lambda t:abs(t-(a+k*4*step))) for k in range(1,n)]+[b]
            if any(abs(t-(a+k*4*step))>.15*ibi for k,t in enumerate(anchors)):
                continue
            # A tracker glitch must be visible both in barline duplication and
            # in the repaired quarter-note sequence (missing/extra beat or large gap).
            if j-i == n:
                continue
            observed=[t for t in repaired if a-.001<=t<=b+.001]
            anomalous=len(observed)!=4*n+1 or any(not .70*ibi<=v-u<=1.30*ibi for u,v in zip(observed,observed[1:]))
            if not anomalous:
                continue
            new=[a]
            for u,v in zip(anchors,anchors[1:]):
                for k in range(1,4):
                    expected=u+(v-u)*k/4
                    near=bt[_nearest(bt,expected)]
                    new.append(near if abs(near-expected)<=.13*ibi else expected)
                new.append(v)
            if any(not .80*ibi<=v-u<=1.20*ibi for u,v in zip(new,new[1:])):
                continue
            proposals.append((b-a,a,b,new,anchors,len(observed)))
    changes=[]
    for _,a,b,new,anchors,old_count in sorted(proposals):
        if any(a<c['end_sec']-.001 and b>c['start_sec']+.001 for c in changes):
            continue
        bt=sorted(set([t for t in bt if not a<t<b]+new))
        db=sorted(set([t for t in db if not a<t<b]+anchors))
        changes.append(dict(start_sec=a,end_sec=b,before=old_count,after=len(new)))
    return bt,db,changes


def _raw(midi, offset_ms, instruments=None, smart=False):
    from smart_music import distinct_notes
    inst=midi.instruments if instruments is None else instruments
    ns,_=distinct_notes(inst,enabled=smart)
    delta=max(-2000,min(2000,int(offset_ms or 0)))/1000
    return sorted((max(0.,float(n.start)+delta),float(n.end)+delta-max(0.,float(n.start)+delta),int(n.pitch),int(n.velocity))
        for n in ns if math.isfinite(n.start) and math.isfinite(n.end) and n.end+delta>max(0.,n.start+delta))


def _key(n):
    s,d,p,v=n
    return (round(float(s),6),round(float(s+d),6),int(p),int(v))


def _fingerprint(notes):
    return hashlib.sha256(json.dumps(sorted(_key(n) for n in notes),separators=(",",":")).encode()).hexdigest()


def _groups(notes, tol=.025):
    groups=[]
    for n in sorted(notes):
        if not groups or n[0]-groups[-1][0][0]>tol:
            groups.append([])
        groups[-1].append(n)
    return groups


def _pitches(g):
    return frozenset(n[2] for n in g)


def _kind(i):
    n=(i.name or '').lower(); p=int(i.program)
    if 'acoustic' in n or 'nylon' in n or 'steel' in n or p in (24,25):return 'acoustic'
    if 'distort' in n or 'overdrive' in n or 'drive' in n or p in (29,30,31):return 'distorted'
    if 'clean' in n or 'electric' in n or p in (26,27,28):return 'clean'
    return 'other'


def matched_parent(midi, instruments, combined_path, offset):
    """A split must match its parent in *all* notes, not just a local excerpt."""
    grouped={}
    original=midi
    try:
        if len({_kind(i) for i in midi.instruments if not i.is_drum})<2:
            import pretty_midi
            original=pretty_midi.PrettyMIDI(str(combined_path))
        for i in original.instruments:
            if not i.is_drum: grouped.setdefault(_kind(i),[]).append(i)
        if 'distorted' not in grouped or 'clean' not in grouped:
            return None
        a=sorted(_raw(midi,0,instruments),key=lambda n:(n[2],n[0],n[1]))
        b=sorted(_raw(original,0,grouped['distorted']),key=lambda n:(n[2],n[0],n[1]))
        if len(a)!=len(b) or any(p!=q or abs(s-t)>.008 or abs(s+d-t-e)>.008 or v!=w
                for (s,d,p,v),(t,e,q,w) in zip(a,b)):
            return None
        return {k:_raw(original,offset,ii) for k,ii in grouped.items()}
    except (OSError,ValueError,TypeError,AttributeError,IndexError):
        return None


class Evidence:
    """Small cached stereo spectra and onset evidence. No phase cancellation."""
    def __init__(self,path):
        self.f=sf.SoundFile(str(path))
        self.sr=self.f.samplerate
        self.cache={}; self.onsets={}
        if not 8000<=self.sr<=192000:
            self.f.close()
            raise ValueError("Sample rate non supportato")
    def close(self): self.f.close()
    def read(self,t,d):
        a=round(t*self.sr); n=round(d*self.sr)
        if a<0 or a+n>self.f.frames: return None
        self.f.seek(a); x=np.asarray(self.f.read(n,dtype='float32',always_2d=True))
        if len(x)!=n or not np.isfinite(x).all():return None
        return x
    def feature(self,t):
        key=round(t,4)
        if key in self.cache:return self.cache[key]
        x=self.read(t+.025,.10); result=None
        if x is not None:
            e=float(np.mean(x*x))
            if e>1e-8:
                nfft=2**math.ceil(math.log2(max(self.sr,len(x))))
                spec=(np.abs(np.fft.rfft(x*np.hanning(len(x))[:,None],nfft,axis=0))**2).mean(axis=1)
                f=np.fft.rfftfreq(nfft,1/self.sr)
                bins=[65,125,250,500,1000,2000,4000,8000]
                bands=np.asarray([spec[(f>=a)&(f<b)].sum() for a,b in zip(bins,bins[1:])])
                bands=10*np.log10(np.maximum(1e-12,bands/max(1e-20,bands.sum())))
                side=None if x.shape[1]!=2 else 10*np.log10(max(1e-12,float(np.mean((x[:,0]-x[:,1])**2))/(4*e)))
                result=(side,bands,spec,f)
        if len(self.cache)>=96:self.cache.pop(next(iter(self.cache)))
        self.cache[key]=result
        return result
    def pitch(self,t,p,db=-15):
        v=self.feature(t)
        if v is None:return False
        _,_,spec,f=v
        hz=440*2**((p-69)/12)
        mask=np.abs(f-hz)<=max(2.5,hz*.017)
        # Fundamental peak, not just an arbitrary harmonic of a low note.
        if not np.any(mask):return False
        ref=spec[(f>=65)&(f<=2500)].max()
        return bool(spec[mask].max()>=ref*10**(db/10))
    def attack(self,t):
        """A local spectral-flux peak near the proposed onset, above nearby
        background. Smooth continuous tones/quiet sections cannot validate a
        new attack. This is intentionally a weak detector only in conjunction
        with a repeated MIDI rhythm and a supported pitch."""
        key=round(t,4)
        if key in self.onsets:return self.onsets[key]
        x=self.read(t-.085,.17)
        if x is None:
            self.onsets[key]=False;return False
        h=max(1,round(.005*self.sr)); w=round(.022*self.sr)
        frames=np.stack([x[i:i+w] for i in range(0,len(x)-w+1,h)])
        fft=2**math.ceil(math.log2(w)); f=np.fft.rfftfreq(fft,1/self.sr)
        sp=np.log1p(100*np.abs(np.fft.rfft(frames*np.hanning(w)[None,:,None],fft,axis=1))/w)
        fl=np.maximum(0,np.diff(sp,axis=0))[:,(f>=400)&(f<=8000),:].mean(axis=(1,2))
        ts=np.arange(len(fl))*h/self.sr+w/(2*self.sr)+h/self.sr-.085
        near=fl[np.abs(ts)<=.025]; far=fl[np.abs(ts)>.035]
        yes=bool(len(near) and len(far) and near.max()>=max(.0015,1.35*np.median(far)))
        self.onsets[key]=yes
        return yes


def _texture(evidence, groups):
    fs=[evidence.feature(g[0][0]) for g in groups]
    if not fs or any(f is None or f[0] is None for f in fs):return None
    return np.median([f[0] for f in fs]),np.median([f[1] for f in fs],axis=0)


def _timbre(notes,parent,evidence):
    """Two independent rules: a short identical clean lead-in, and extra
    chord tones from the same raw inference at repeated distorted attacks."""
    own=_groups(notes); clean=_groups(parent.get('clean',[]))
    others=parent.get('acoustic',[])+parent.get('other',[])
    remove=[]; add=[]; review=[]
    time=lambda g:g[0][0]
    # Two short isolated stabs, immediately adjoining an identical clean-only
    # phrase of at least 3 chords; strong local stereo and band contrast.
    for i in range(1,len(own)-2):
        a,b=own[i:i+2]; p=_pitches(a)
        if len(p)<2 or _pitches(b)!=p or p==_pitches(own[i-1]) or p==_pitches(own[i+2]):continue
        interval=time(b)-time(a)
        if not .25<=interval<=.75 or any(not .10<=n[1]<=.35 for n in a+b):continue
        for direction in (1,-1):
            edge=time(b) if direction==1 else time(a)
            refs=sorted((g for g in clean if .7*interval<=direction*(time(g)-edge)<=5.3*interval),key=lambda g:direction*time(g))
            run=[]; last=edge
            for g in refs:
                if _pitches(g)!=p or abs(direction*(time(g)-last)-interval)>.18*interval:break
                run.append(g);last=time(g)
            if len(run)<3:continue
            lo,hi=sorted((time(a) if direction==1 else time(b),last))
            if any(lo-.035<=n[0]<=hi+.035 for n in others):continue
            if any(lo-.035<=time(g)<=hi+.035 for g in own if g is not a and g is not b):continue
            if any(lo-.035<=time(g)<=hi+.035 for g in clean if not any(g is x for x in run)):continue
            x=_texture(evidence,[a,b]); y=_texture(evidence,run); z=_texture(evidence,[own[i-1],own[i+2]])
            if x is None or y is None or z is None:continue
            if abs(x[0]-y[0])<=2.0 and abs(x[0]-z[0])>=2.7 and abs(x[1][5]-y[1][5])<=3.0 and abs(x[1][5]-z[1][5])>=2.5:
                # The clean and target share the actual low chord fundamental.
                if all(evidence.pitch(time(g),min(p),-19) for g in [a,b]+run[:3]):
                    remove.extend(a+b);break
            review.append(dict(type='timbre',start_sec=round(time(a),3)))
    # Candidate additions need a duplicate root in clean and previous distorted
    # examples of exactly those additional pitches, with similar stereo texture.
    clean_times=[time(g) for g in clean]
    candidates=[]
    for i,g in enumerate(own):
        if len(_pitches(g))!=1 or not clean_times:continue
        root=min(_pitches(g)); c=clean[_nearest(clean_times,time(g))]
        if abs(time(c)-time(g))>.012 or root not in _pitches(c):continue
        extra=[n for n in c if n[2]!=root and 0<n[2]-root<=19 and abs(n[0]-time(g))<=.012 and abs(n[0]+n[1]-g[0][0]-g[0][1])<=.025]
        if not extra:continue
        candidates.append((i,g,root,extra))
    for j in range(len(candidates)):
        if j and candidates[j][0]==candidates[j-1][0]+1 and candidates[j][2]==candidates[j-1][2]:continue
        run=[candidates[j]]
        for x in candidates[j+1:]:
            if x[0]!=run[-1][0]+1 or x[2]!=run[0][2] or not .09<=time(x[1])-time(run[-1][1])<=.36:break
            run.append(x)
        if len(run)<4:continue
        root=run[0][2]; start=time(run[0][1])
        previous=[g for g in own[:run[0][0]] if start-12<=time(g)<start and min(_pitches(g))==root and len(_pitches(g))>1]
        if len(previous)<3:continue
        counts=Counter(p for g in previous for p in _pitches(g) if p!=root)
        stable={p for p,n in counts.items() if n>=3}
        x=_texture(evidence,[g for _,g,_,_ in run]); y=_texture(evidence,previous)
        if x is None or y is None or abs(x[0]-y[0])>2.5:continue
        for _,g,_,extra in run:
            for n in extra:
                # Matching source MIDI plus audio evidence. Never create a pitch
                # from a repeated chord alone.
                if n[2] in stable and evidence.pitch(time(g),n[2],-13):
                    add.append((g[0][0],g[0][1],n[2],n[3]))
    return list(set(remove)),list(set(add)),review


def _bar_patterns(notes, times):
    """Grid candidates with a small local phase correction, voted by the
    existing MIDI; no assumed riff template or song-specific bar numbers."""
    gs=_groups(notes)
    bars={}
    # Determine phase from local groups, optimizing eighth-backbone fit,
    # then proximity to the sixteenth grid. Restrict lag to +/-60ms.
    for k in range(0,len(times)-16,16):
        lo,hi=times[k],times[k+16]
        if not 1.0<=hi-lo<=3.0:continue
        near=[g for g in gs if lo-.08<=g[0][0]<hi+.08]
        if len(near)<7 or len(near)>16:continue
        variants=[]
        for lag in (-.06,-.04,-.02,0.,.02,.04,.06):
            cells={}; residual=[]
            for g in near:
                t=g[0][0]+lag
                ix=_nearest(times,t)-k
                if not 0<=ix<16:continue
                err=abs(t-times[k+ix])
                if err>.034 or ix in cells:continue
                cells[ix]=g;residual.append(err)
            if not cells:continue
            evens=len(set(cells)&set(range(0,16,2)))
            variants.append((evens,len(cells),-sum(residual)/len(residual),-abs(lag),lag,cells))
        if not variants:continue
        _,_,_,_,lag,cells=max(variants,key=lambda x:x[:4])
        roots=[min(_pitches(g)) for g in cells.values()]
        if len(set(cells)&set(range(0,16,2)))<7 or Counter(roots).most_common(1)[0][1]<.80*len(roots):continue
        bars[k//16]=dict(cells=cells,lag=lag,root=Counter(roots).most_common(1)[0][0])
    return bars


def _riff(notes,times,evidence):
    """Require >=2 exact reference bars and >=4 neighboring rhythmic bars.
    Only supplement attacks inside an existing sustained note with local audio
    evidence. Extra attacks, rests, different pitch sets and variations stay."""
    by=_bar_patterns(notes,times); changed=[]; review=[]; edits=[]
    runs=[]
    for b in sorted(by):
        if not runs or b!=runs[-1][-1]+1:runs.append([])
        runs[-1].append(b)
    backbone=set(range(0,16,2))
    for run in runs:
        if len(run)<4:continue
        # A long run may contain different riffs. Local windows cap grouping.
        for start in range(0,len(run),8):
            zone=run[start:start+8]
            if len(zone)<4:continue
            votes=Counter(tuple(sorted(by[b]['cells'])) for b in zone if backbone<=set(by[b]['cells']) and 2<=len(by[b]['cells'])-8<=4)
            if not votes:continue
            pat,count=votes.most_common(1)[0]
            if count<2 or (len(votes)>1 and votes.most_common(2)[1][1]==count):continue
            target=set(pat)
            suitable=[b for b in zone if set(by[b]['cells'])<=target and len(target-set(by[b]['cells']))<=3]
            if len(suitable)<4:continue
            for b in zone:
                if b not in suitable:
                    review.append(dict(type='riff_variation',bar=b+1,extra=sorted(set(by[b]['cells'])-target)))
            for b in suitable:
                cells=by[b]['cells']; lag=by[b]['lag']; missing=sorted(target-set(cells))
                if not missing:continue
                k=b*16; root=by[b]['root']
                if not all(evidence.pitch(times[k+j],root,-17) for j in (0,4,8,12)):continue
                # Refuse to retime a group if nearby non-template events or
                # conflicting notes are present; all notes in a bar must be accounted for.
                src=[n for g in cells.values() for n in g]
                actual=[n for n in notes if k<=_nearest(times,n[0]+lag)<k+16]
                if Counter(map(_key,actual))!=Counter(map(_key,src)):continue
                proposed=[]; accepted=[]
                for j,g in sorted(cells.items()):
                    s=times[k+j]
                    # Require each pitch to have compatible duration on the lattice,
                    # and don't bridge a real rest.
                    for n in g:
                        end_index=_nearest(times,n[0]+n[1]+lag)
                        if end_index<=k+j or end_index>k+16:break
                        cuts=[q for q in missing if k+j<k+q<end_index and n[0]+n[1]+lag>=times[k+q]+.025 and evidence.attack(times[k+q]) and evidence.pitch(times[k+q],root,-17)]
                        boundaries=[k+j]+[k+q for q in cuts]+[end_index]
                        proposed.extend((times[a],times[z]-times[a],n[2],n[3]) for a,z in zip(boundaries,boundaries[1:]))
                        accepted.extend(cuts)
                    else:continue
                    break
                else:
                    # At least one real reattack confirmed; leave any unconfirmed
                    # candidate unchanged instead of inventing a complete copy.
                    if accepted:
                        # A lag choice near a barline must not consume the same
                        # input note twice or introduce an overlapping same-pitch
                        # note at the edge of this bar.
                        used=Counter(_key(n) for before,_ in edits for n in before)
                        remaining=_apply(notes,[n for before,_ in edits for n in before],[n for _,after in edits for n in after])
                        outside=_apply(remaining,src,[]) if not any(used[_key(n)] for n in src) else None
                        if outside is None or any(p==q and min(s+d,t+e)-max(s,t)>.012
                            for s,d,p,v in proposed for t,e,q,w in outside):
                            review.append(dict(type='riff_overlap',bar=b+1));continue
                        edits.append((src,proposed));changed.append(dict(bar=b+1,added_attacks=sorted(set(accepted)),template=list(pat)))
                    if set(accepted)!=set(missing):
                        review.append(dict(type='riff',bar=b+1,unconfirmed=sorted(set(missing)-set(accepted))))
    return edits,changed,review


def _apply(notes, remove, add):
    # Work on an exact multiset, preserving any duplicate notes not selected.
    remaining=Counter(_key(n) for n in remove)
    out=[]
    for n in notes:
        k=_key(n)
        if remaining[k]:remaining[k]-=1
        else:out.append(n)
    if any(remaining.values()):raise ValueError("Identità MIDI non corrispondente")
    return sorted(out+add)


def inspect(source,midi,instruments,combined_path,offset,beats,downbeats,bpm,options,profile):
    """Return a guarded read-only plan and optionally repaired beat anchors."""
    from guitar_cleanup import cutoff
    from guitar_validation import filter_validated
    from guitar_debleed import filter_debleed
    result=dict(revision=REVISION,status='unavailable',offset_ms=int(offset or 0),grid_repairs=[],timbre_removed=0,chord_recovered=0,riff_bars=[],review=[])
    if not eligible(TAB,options):
        result['status']='disabled';return result,beats,downbeats
    if not options.get('guitar_riff_authorized'):
        result['status']='sync_review';return result,beats,downbeats
    if source is None or not options.get('guitar_audio_duration'):
        return result,beats,downbeats
    parent=matched_parent(midi,instruments,combined_path,offset)
    if parent is None:
        result['status']='no_matching_source';return result,beats,downbeats
    raw=_raw(midi,offset,instruments,options.get('smart_cleanup',False))
    raw=filter_validated(filter_debleed(raw,profile,offset),profile,offset)
    if not raw:return result,beats,downbeats
    evidence=None
    try:
        evidence=Evidence(source)
        duration=float(options['guitar_audio_duration'])
        if abs(evidence.f.frames/evidence.sr-duration)>.30:
            result['status']='audio_duration_mismatch';return result,beats,downbeats
        # Distributed pitch corroboration protects against a provisional offset.
        # It is intentionally not a global sync proof; every edit still requires
        # its own local source/attack evidence.
        groups=_groups(raw)
        sample=groups[::max(1,len(groups)//40)][:40]
        supported=sum(evidence.pitch(g[0][0],min(_pitches(g)),-18) for g in sample)
        if len(sample)<8 or supported/len(sample)<.60:
            result['status']='sync_review';return result,beats,downbeats
        new_beats,new_downbeats,repairs=repair_beats(beats,downbeats,bpm)
        from tab_engine import build_sixteenth_timeline
        grid,meter,_=build_sixteenth_timeline([t for t in new_beats if t<duration],[t for t in new_downbeats if t<duration],bpm,duration,subdivisions=4)
        if meter!=4:
            result['status']='meter_unsupported';return result,beats,downbeats
        times=list(grid)+[grid.end_time]
        cutoff_sec=cutoff(profile)
        limit=min(duration,cutoff_sec) if cutoff_sec is not None else duration
        active=[n for n in raw if n[0]+n[1]<=limit]
        removed,added,review=_timbre(active,parent,evidence)
        interim=_apply(raw,removed,added)
        edits,bars,more=_riff([n for n in interim if n[0]+n[1]<=limit],times,evidence)
        final=interim
        for old,new in edits:final=_apply(final,old,new)
        # Tail: do not automatically discard an audible repeated final chord.
        # Flag when the last two groups are identical near the quiet suffix.
        gs=_groups(interim)
        if len(gs)>1 and cutoff_sec and cutoff_sec-gs[-1][0][0]<.9 and _pitches(gs[-1])==_pitches(gs[-2]):
            more.append(dict(type='tail_repeat',start_sec=round(gs[-1][0][0],3)))
        from guitar_repeat import find_repeated_phrases
        phrases=find_repeated_phrases([n for n in final if n[0]+n[1]<=limit],times)
        result.update(status='checked',grid_repairs=repairs,timbre_removed=len(removed),chord_recovered=len(added),riff_bars=bars,repeat_phrases=phrases,review=(review+more)[:60],
                      input_hash=_fingerprint(raw),sync_pitch_support=round(supported/len(sample),3))
        # Persist only the exact note replacements, not a second full MIDI.
        orig=Counter(_key(n) for n in raw); dest=Counter(_key(n) for n in final)
        result['remove']=[list(k) for k in (orig-dest).elements()]
        result['add']=[list(k) for k in (dest-orig).elements()]
        return result,new_beats,new_downbeats
    except Exception as exc:
        result.update(status='unavailable',error=str(exc),grid_repairs=[])
        return result,beats,downbeats
    finally:
        if evidence is not None:evidence.close()


def apply(notes,profile,offset):
    proof=(profile or {}).get('riff_refinement') or {}
    if proof.get('revision')!=REVISION or proof.get('status')!='checked' or proof.get('offset_ms')!=int(offset or 0):return list(notes)
    if proof.get('input_hash')!=_fingerprint(notes):return list(notes)
    try:
        def read(rows):
            out=[]
            for s,e,p,v in rows:
                if not (math.isfinite(s) and math.isfinite(e) and 0<=s<e and isinstance(p,int) and 0<=p<=127 and isinstance(v,int) and 0<=v<=127):raise ValueError()
                out.append((s,e-s,p,v))
            return out
        return _apply(notes,read(proof['remove']),read(proof['add']))
    except (ValueError,TypeError,KeyError):return list(notes)

def authorize(store, midi_path, stem, combined, offset, old_offset, confirm, enabled):
    """User listening confirmation, bound to SHA256 of stem, split, parent and
    saved offset. A changed offset cannot be confirmed in the same request."""
    key='guitar_riff_consent'
    if not enabled:
        store.pop(key,None)
        return False
    if confirm is not None and (int(confirm)!=int(offset) or int(old_offset)!=int(offset)):
        raise ValueError("Prima applica il nuovo offset, ascolta e poi conferma Smart Riff.")
    try:
        from guitar_sync_proof import file_hash
        identity=dict(revision=REVISION,offset_ms=int(offset),midi_sha256=file_hash(midi_path),
                      stem_sha256=file_hash(stem),parent_sha256=file_hash(combined))
    except (OSError,TypeError,ValueError):
        store.pop(key,None)
        return False
    if confirm is not None:store[key]=identity
    if store.get(key)==identity:return True
    store.pop(key,None)
    return False


def summary(proof):
    return {k:v for k,v in (proof or {}).items() if k not in ('remove','add','input_hash')}
