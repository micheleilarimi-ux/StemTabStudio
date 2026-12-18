"""Guitar-only conservative tail validation, and review-only isolated phrases.
No inference, no source changes. Missing/ambiguous evidence always retains notes.
"""
import math
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

REVISION=1


def _shifted(midi, offset_ms, instruments=None):
    delta=max(-2000,min(2000,int(offset_ms or 0)))/1000
    return sorted((max(0.,float(n.start)+delta),float(n.end)+delta,int(n.pitch))
                  for i in (midi.instruments if instruments is None else instruments) if not i.is_drum
                  for n in i.notes if n.end+delta>max(0.,n.start+delta))


def _spectral_support(audio, sr, origin, start, end, pitch):
    """150ms Hann windows, stereo peaks independently; a repeated peak is
    evidence even with missing fundamentals. No phase cancellation.
    """
    centers=np.arange(start-.06,min(end,start+.32)+.001,.04)
    width=round(.15*sr); nfft=2**math.ceil(math.log2(max(sr,width)))
    freqs=np.fft.rfftfreq(nfft,1/sr); freq=440*2**((pitch-69)/12)
    levels=[]
    for t in centers:
        idx=round((t-origin)*sr)-width//2
        if idx<0 or idx+width>len(audio): continue
        spec=np.abs(np.fft.rfft(audio[idx:idx+width]*np.hanning(width)[:,None],nfft,axis=0))
        ref=float(spec[(freqs>=65)&(freqs<=2500)].max())
        if ref<1e-5: continue
        vals=np.full(6,-120.)
        for channel in range(spec.shape[1]):
            peaks=find_peaks(spec[:,channel])[0]
            for k in range(1,7):
                near=peaks[np.abs(freqs[peaks]-k*freq)<=max(2.5,k*freq*.015)]
                if len(near): vals[k-1]=max(vals[k-1],20*np.log10(max(1e-12,float(spec[near,channel].max())/ref)))
        levels.append(vals)
    if not levels: return {'frames':0,'supported':True}
    a=np.asarray(levels); strong=a>=-18
    # Retain if a fundamental is present, two simultaneous harmonics occur,
    # or ANY harmonic persists across neighbouring windows.
    supported=bool(np.any(strong[:,0]) or np.any(strong.sum(axis=1)>=2) or np.any(strong[1:]&strong[:-1]))
    return {'frames':len(a),'supported':supported,'fundamental_peak_db':round(float(a[:,0].max()),1),
            'strong_harmonic_frames':int(np.any(strong,axis=1).sum())}


def inspect_notes(path, midi, offset_ms, tail, instruments=None):
    result={'revision':REVISION,'offset_ms':int(offset_ms or 0),'status':'not_applicable','rejected':[]}
    try:
        from guitar_cleanup import cutoff
        limit=cutoff(tail)
        if path is None or limit is None: return result
        notes=[n for n in _shifted(midi,offset_ms,instruments) if n[0]<limit]
        if not notes: return result
        s,e,p=notes[-1]
        # Only a final, isolated sustained attack reaching into a confirmed
        # quiet suffix. Never apply this to an internal note or final chord.
        previous=[n for n in notes[:-1] if n[0]<s-.055]
        if not (40<=p<=76 and .12<=limit-s<=.65 and e>=limit and e-s>=.25 and previous): return result
        if any(n[0]>=s-.055 for n in notes[:-1]): return result
        if any(n[1]>s+.055 for n in previous): return result
        # Require a preceding chord with reliable spectral evidence to reduce
        # risk from an incorrect global offset or silence-only recordings.
        last=max(n[0] for n in previous)
        chord=[n for n in previous if abs(n[0]-last)<=.045]
        if len({n[2] for n in chord})<2 or not .1<=s-last<=.65: return result
        with sf.SoundFile(str(path)) as f:
            sr=f.samplerate; origin=max(0.,last-.25); index=int(origin*sr); origin=index/sr
            f.seek(index); audio=f.read(max(0,min(f.frames-index,math.ceil((limit+.2-origin)*sr))),dtype='float32',always_2d=True)
        if not np.isfinite(audio).all() or len(audio)<sr*.25: return result
        prior=[_spectral_support(audio,sr,origin,a,b,c) for a,b,c in chord]
        evidence=_spectral_support(audio,sr,origin,s,min(e,limit),p)
        result.update(status='retained',candidate={'start_sec':round(s,6),'pitch':p,**evidence},preceding_supported=sum(x['supported'] and x['frames']>=3 for x in prior))
        if evidence['frames']>=7 and not evidence['supported'] and result['preceding_supported']>=2:
            result.update(status='excluded',rejected=[{'start_sec':round(s,6),'pitch':p}])
    except Exception as exc:
        result.update(status='unavailable',error=str(exc),rejected=[])
    return result


def filter_validated(notes,profile,offset_ms):
    """Offset-specific decisions; stale/malformed sidecars never remove notes."""
    v=(profile or {}).get('acoustic_validation') or {}
    if v.get('revision')!=REVISION or v.get('status')!='excluded' or v.get('offset_ms')!=int(offset_ms or 0): return list(notes)
    try:
        rejected=[(int(r['pitch']),float(r['start_sec'])) for r in (v.get('rejected') or [])]
    except (ValueError,TypeError,KeyError):return list(notes)
    return [n for n in notes if not any(n[2]==p and abs(n[0]-s)<=.008 for p,s in rejected)]


def isolated_phrases(midi,offset_ms,tail,instruments=None):
    """Review-only MIDI islands, NOT a timbre classifier. No automatic edits."""
    from guitar_cleanup import cutoff
    end=cutoff(tail)
    notes=[n for n in _shifted(midi,offset_ms,instruments) if end is None or n[0]<end]
    groups=[]
    for s,e,p in notes:
        if end is not None:e=min(e,end)
        if not groups or s-groups[-1][1]>.2: groups.append([s,e,1])
        else: groups[-1][1]=max(groups[-1][1],e); groups[-1][2]+=1
    return [{'start_sec':round(s,3),'end_sec':round(e,3),'notes':n} for s,e,n in groups[1:-1] if e-s<=.65 and n<=8]


def timbre_overlap(midi, tab, offset_ms, tail, instruments=None, combined_path=None):
    """Detect same-pitch, near-simultaneous attacks across GM timbres.
    For a split, only use a combined MIDI if its entire selected track matches.
    Unison playing is valid; this diagnostic never reassigns or deletes notes.
    """
    from guitar_cleanup import cutoff
    def kind(i):
        n=(i.name or '').lower(); p=int(i.program)
        if 'acoustic' in n or 'nylon' in n or 'steel' in n or p in (24,25):return 'guitar_acoustic'
        if 'distort' in n or 'overdrive' in n or 'drive' in n or p in (29,30,31):return 'guitar_distorted'
        return 'guitar_clean'
    def groups(pm):
        out={}
        for i in pm.instruments:
            if not i.is_drum:out.setdefault(kind(i),[]).append(i)
        return out
    result={'status':'no_matching_source','duplicate_attacks':0,'zones':[]}
    try:
        grouped=groups(midi)
        if tab!='guitar' and len(grouped)<2 and combined_path:
            import pretty_midi
            grouped=groups(pretty_midi.PrettyMIDI(str(combined_path)))
        if len(grouped)<2:return result
        if tab!='guitar':
            if tab not in grouped:return result
            a=sorted(_shifted(midi,0,instruments),key=lambda n:(n[2],n[0],n[1]));b=sorted(_shifted(midi,0,grouped[tab]),key=lambda n:(n[2],n[0],n[1]))
            if len(a)!=len(b) or any(p!=q or abs(s-t)>.008 or abs(e-u)>.008 for (s,e,p),(t,u,q) in zip(a,b)):return result
        end=cutoff(tail)
        # Cross-track correspondence uses the same original MIDI timeline.
        by_kind={k:[(s,e,p) for s,e,p in _shifted(midi,offset_ms,inst) if end is None or s<end] for k,inst in grouped.items()}
        keys=sorted(by_kind); hits=[]
        for ix,k in enumerate(keys):
            for other in keys[ix+1:]:
                if tab!='guitar' and tab not in (k,other):continue
                right={}
                for s,e,p in by_kind[other]:right.setdefault(p,[]).append(s)
                for s,e,p in by_kind[k]:
                    choices=right.get(p,[])
                    if not choices:continue
                    j=min(range(len(choices)),key=lambda j:abs(choices[j]-s))
                    if abs(choices[j]-s)<=.06:
                        hits.append(s if tab!=other else choices[j]);choices.pop(j)
        zones=[]
        for s in sorted(hits):
            if not zones or s-zones[-1][1]>.55:zones.append([s,s,1])
            else:zones[-1][1]=s;zones[-1][2]+=1
        return {'status':'review_only','duplicate_attacks':len(hits),'zones':[{'start_sec':round(s,3),'end_sec':round(e,3),'notes':n} for s,e,n in zones]}
    except (OSError,ValueError,TypeError,AttributeError,IndexError):return result
