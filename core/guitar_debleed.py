"""Read-only evidence for paired RoFormer WAVs.

Revision 2 distinguishes a verified attack from a later unrelated sound,
shortens a sustain only at sustained near-silence, and treats ambiguous notes
conservatively. All edits are derived notation/preview operations, matched
against the exact original note and the applied offset. No song boundaries.
"""
import math
import warnings
from pathlib import Path
import numpy as np
from scipy.io import wavfile

REVISION = 2
TABS = ('guitar_ai_lead', 'guitar_ai_rhythm')


def partner_path(source, tab):
    if tab not in TABS or source is None:
        return None
    source = Path(source)
    if source.name != tab + '.wav' or source.parent.name != 'processed_stems':
        return None
    return source.with_name(next(k for k in TABS if k != tab) + '.wav')


def _read(path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', wavfile.WavFileWarning)
        sr, x = wavfile.read(str(path), mmap=True)
    if sr != 44100 or x.ndim != 2 or x.shape[1] != 2 or x.dtype != np.float32 or not len(x):
        raise ValueError('Richiesti WAV RoFormer stereo float32 a 44,1 kHz.')
    return sr, x


def _db(p):
    return 10*np.log10(np.maximum(p, 1e-20))


def _envelope(x, sr, hop_sec=.02):
    h = round(sr*hop_sec)
    blocks = []
    for i in range(0, len(x), h*500):
        block = np.asarray(x[i:i+h*500])
        if not np.isfinite(block).all():
            raise ValueError('Audio RoFormer non finito.')
        if len(block)%h:
            block = np.pad(block, ((0,h-len(block)%h),(0,0)))
        blocks.append(_db(np.mean(block.reshape(-1,h,2)**2,axis=1).max(axis=1)))
    return np.concatenate(blocks), h/sr


def _notes(midi, instruments=None):
    return sorted((float(n.start), float(n.end), int(n.pitch))
        for inst in (midi.instruments if instruments is None else instruments)
        if not inst.is_drum for n in inst.notes
        if math.isfinite(n.start) and math.isfinite(n.end) and n.end>n.start)


def _harmonic_db(x, sr, center, pitch):
    # Absolute spectral amplitude, maximum across channels; never mono sum.
    width = round(.10*sr)
    lo = round(center*sr) - width//2
    hi = lo + width
    if lo<0 or hi>len(x):
        return None
    win = np.hanning(width).astype(np.float32)
    fft = 8192
    spectrum = np.abs(np.fft.rfft(x[lo:hi]*win[:,None],n=fft,axis=0))*2/win.sum()
    freq = 440.*2**((pitch-69)/12)
    levels = []
    for h in range(1,5):
        hz = freq*h
        if hz>7000: break
        margin = max(10.,hz*.015)
        a=max(1,int(math.floor((hz-margin)*fft/sr)))
        b=min(len(spectrum),int(math.ceil((hz+margin)*fft/sr))+1)
        if b>a: levels.append(float(np.max(spectrum[a:b])))
    if not levels: return None
    return 20*math.log10(max(max(levels),1e-10))


def verify_first_attack(source, midi, suggestion, instruments=None):
    """Corroborate an existing suggestion using the first strong attack.
    Does not search arbitrary offsets or override a user's choice.
    """
    info = {'confirmed':False, 'offset_ms':int(suggestion or 0)}
    try:
        sr,x = _read(source)
        env,step = _envelope(x,sr,.01)
        notes = _notes(midi,instruments)
        if not notes: return info
        first = notes[0][0]
        if first<0: return info  # audio pre-roll is checked independently below
        reference = float(np.percentile(env,90))
        threshold = max(-50.,reference-22)
        active = env>threshold
        indices=np.flatnonzero(active[:-1]&active[1:])
        if not len(indices): return info
        idx=int(indices[0]); start=idx*step
        delta=int(suggestion or 0)/1000.
        if idx<10 or abs(first+delta-start)>.085:
            return dict(info,first_audio_sec=round(start,3),first_midi_sec=round(first,3),reason='insufficient_preroll' if idx<10 else 'first_attack_mismatch')
        if float(np.max(env[max(0,idx-10):idx]))>threshold:
            return info
        if abs(delta)>.1 and abs(first-start)<.15:
            return info
        # The first MIDI chord must be supported by this strong audio attack.
        pitches={p for s,e,p in notes if s-first<=.045}
        supported=sum((_harmonic_db(x,sr,start+.055,p) or -200)>-48 for p in pitches)
        info.update(first_audio_sec=round(start,3),first_midi_sec=round(first,3),
                    supported_pitches=supported,first_pitches=len(pitches))
        info['confirmed']=supported>=max(1,math.ceil(len(pitches)/2))
    except (OSError,ValueError,TypeError,AttributeError,IndexError) as exc:
        info['error']=str(exc)
    return info


def _slice(env, step, start, end):
    return env[max(0,int(math.floor(start/step))):min(len(env),int(math.ceil(end/step)))]


def _maximum(env, step, start, end):
    v=_slice(env,step,start,end)
    return float(np.max(v)) if len(v) else -200.


def _spectral_contrast(own, other, sr, pitch, centers):
    pairs=[]
    for t in centers:
        u=_harmonic_db(own,sr,t,pitch); v=_harmonic_db(other,sr,t,pitch)
        if u is not None and v is not None: pairs.append((u,v))
    if not pairs: return None, None
    u,v=np.max(pairs,axis=0)
    return float(v-u),float(v)


def _identity(start,end,pitch):
    return dict(start_sec=round(start,6),end_sec=round(end,6),pitch=int(pitch))


def _release_guard(a,step,s,e,ref,own, sr,pitch):
    # Never infer a new attack from a later sound. Only an attack already
    # supported by the target can be shortened. Preserve long notes, decays,
    # chorus and tremolo dips unless there is >=420 ms of deep silence.
    if e-s<.55: return None
    attack=_maximum(a,step,s-.04,min(e,s+.20))
    if attack<max(-49.,ref-23.): return None
    threshold=min(-55.,ref-28.,attack-26.)
    lo=max(0,int(math.floor((s+.12)/step)))
    hi=min(len(a),int(math.ceil(e/step)))
    def gaps(active,min_seconds):
        prev=0
        for idx in np.r_[active,hi-lo]:
            if idx-prev>=math.ceil(min_seconds/step):
                yield (lo+prev)*step,(lo+idx)*step
            prev=idx+1
    # Broadband near-silence excludes sustain on EVERY string, even when a
    # constituent pitch was weak at the chord's attack.
    candidates=[]
    for begin,finish in gaps(np.flatnonzero(a[lo:hi]>threshold),.42):
        cut=begin+.06
        if s+.14<cut<e-.25:
            candidates.append((cut,'internal_silence',threshold));break
    # A pitch may stop while residual crosstalk/noise produces brief peaks.
    # Require a full 600ms of jointly low median envelope AND independently
    # weak harmonics, contrasting with the earlier real pitch. Unlike a
    # threshold on RMS alone this protects other sounding/changing notes.
    levels=[_harmonic_db(own,sr,c,pitch) for c in (s+.025,s+.09,min(e,s+.17))]
    hmax=max((v for v in levels if v is not None),default=-200)
    if hmax>=-48 and hi-lo>=30:
        weak=min(-48.,ref-21.,attack-19.)
        hlimit=min(-55.,hmax-23.)
        vals=a[lo:hi]; padded=np.pad(vals,(2,2),mode='edge')
        smooth=np.median(np.lib.stride_tricks.sliding_window_view(padded,5),axis=-1)
        for begin,finish in gaps(np.flatnonzero(smooth>weak),.6):
            cut=begin+.08
            if not s+.14<cut<e-.30:continue
            # Search within a quiet interval for a full 600ms subsequence.
            # Permit just one extremely weak residual spike, not a sounding
            # note or a periodically interrupted tremolo. Start and end must
            # both be weak. The 100ms spectral frames overlap in time.
            centers=np.arange(begin+.055,finish-.04,.055)
            if len(centers)<11:continue
            # Bound cost: if a very long silence exists, the broadband guard
            # has already found it; only examine its first few seconds.
            centers=centers[:80]
            h=[_harmonic_db(own,sr,float(t),pitch) for t in centers]
            for i in range(len(h)-10):
                win=h[i:i+11]
                if any(v is None for v in win):continue
                if win[0]<=hlimit and win[-1]<=hlimit and max(win)<=hlimit+6 and sum(v<=hlimit for v in win)>=10:
                    release=float(centers[i])+.025
                    if s+.14<release<e-.30:candidates.append((release,'internal_pitch_silence',weak))
                    break
    if not candidates:return None
    end,reason,limit=min(candidates)
    return dict(_identity(s,e,pitch),new_end_sec=round(float(end),6),
                silence_db=round(float(limit),2),reason=reason)


def _smooth_join(own,sr,env,step,s,pitch):
    # A possible modulation-created reattack must remain audible, tonal and
    # smooth across the boundary. Percussive high-band transients veto it.
    vals=_slice(env,step,s-.04,s+.04)
    if len(vals)<4 or float(np.min(vals))<-43 or float(np.ptp(vals))>5: return False
    levels=[_harmonic_db(own,sr,c,pitch) for c in (s-.035,s,s+.035)]
    if any(v is None or v<-48 for v in levels) or max(levels)-min(levels)>5: return False
    # A short-frame spectrum detects genuine picks even when note RMS hardly
    # changes. Compare high-band power with adjacent pre-attack blocks.
    width=round(.012*sr); window=np.hanning(width).astype(np.float32)
    bins=np.fft.rfftfreq(width,1/sr); high=(bins>=1800)&(bins<=9000)
    energies=[]
    for i in range(-5,5):
        j=round(s*sr)+i*width
        if j<0 or j+width>len(own):return False
        block=np.asarray(own[j:j+width])*window[:,None]
        spec=np.abs(np.fft.rfft(block,axis=0))**2
        energies.append(float(np.max(np.sum(spec[high],axis=0))))
    # Only compare if the absolute high-band signal is appreciable. A pure
    # smooth sinusoid has numerical/FFT leakage, not a physical pick transient.
    before=max(np.median(energies[:4]),1e-8)
    if max(energies[4:8])>max(before*3.2,0.008):return False
    return True


def _modulation_groups(notes, own, sr, env, step):
    # Only four or more adjacent, near-periodic, monophonic SAME-pitch
    # fragments. Chords, genuinely separated picks, overlapping voices, bends,
    # pitch changes and ambiguous onsets are not modified. No pitch invention.
    out=[]; chain=[]
    def save(group):
        if len(group)<4:return
        periods=np.diff([n[0] for n in group])
        if np.max(np.abs(periods-np.median(periods)))>.12*np.median(periods):return
        if not all(_smooth_join(own,sr,env,step,n[0],n[2]) for n in group[1:]):return
        out.append(dict(pitch=group[0][2],members=[_identity(*n) for n in group],
                        new_end_sec=round(group[-1][1],6),reason='continuous_modulation'))
    # Any concurrent original event interrupts the candidate chain; rejected
    # attacks are kept in the sequence as barriers by the caller.
    for n in notes:
        s,e,p=n
        if chain:
            a,b,q=chain[-1]
            if p==q and .065<=s-a<=.19 and -.012<=s-b<=.015 and .05<=e-s<=.21:
                chain.append(n);continue
            save(chain);chain=[]
        if .05<=e-s<=.21:chain=[n]
    save(chain)
    # Additional overlap guard, including a long note that began BEFORE chain.
    # The input is sorted; prefix end maxima and binary search keep this cheap.
    from bisect import bisect_left
    starts=[n[0] for n in notes]
    prefix=np.maximum.accumulate([n[1] for n in notes]) if notes else []
    protected=[]
    for row in out:
        members=row['members']; s=members[0]['start_sec']; e=row['new_end_sec']
        i=bisect_left(starts,s-.00001); j=bisect_left(starts,e-.00001)
        if i and prefix[i-1]>s+.001:continue
        inside=notes[i:j]
        if len(inside)!=len(members) or any(p!=row['pitch'] for _,_,p in inside):continue
        protected.append(row)
    return protected


def inspect_pair(source, tab, midi, offset_ms, instruments=None, *, enabled=True, sync_confirmed=True):
    info={'revision':REVISION,'offset_ms':int(offset_ms or 0),'enabled':bool(enabled),
          'status':'disabled' if not enabled else 'unavailable','rejected':[],
          'trimmed':[],'modulation_groups':[]}
    if not enabled: return info
    peer=partner_path(source,tab)
    if peer is None or not peer.is_file(): return info
    if not sync_confirmed:
        info['status']='sync_review'
        return info
    try:
        sr,own=_read(source); sr2,other=_read(peer)
        if sr!=sr2 or own.shape!=other.shape:
            raise ValueError('Gli STEM AI hanno durate/canali diversi.')
        a,step=_envelope(own,sr); b,_=_envelope(other,sr)
        ref=float(np.percentile(a,90)); peer_ref=float(np.percentile(b,90))
        quiet=min(-45.,ref-18.); very_quiet=min(-59.,ref-30.)
        if ref < -55 or peer_ref < -55:
            return dict(info,status='insufficient_signal')
        delta=int(offset_ms or 0)/1000
        notes=_notes(midi,instruments)
        info.update(status='checked',source=Path(source).name,peer=peer.name,
                    quiet_limit_db=round(quiet,2),extreme_limit_db=round(very_quiet,2),
                    checked_notes=0,ambiguous=0)
        rejected=[]; trimmed=[]; aligned=[]; blocked=set()
        for s,e,p in notes:
            start=max(0.,s+delta); end=e+delta
            if end<=start or start>=len(own)/sr or end>len(own)/sr+.10:
                continue
            aligned.append((start,end,p))
            # Original very conservative full-note check remains valid.
            target=_slice(a,step,start-.08,end+.08); opposite=_slice(b,step,start-.08,end+.08)
            if len(target)<3:continue
            info['checked_notes']+=1
            own_max=float(np.max(target)); peer_max=float(np.max(opposite))
            reason=None; harmonic_gap=None
            if own_max<=quiet and peer_max>=-38 and peer_max-own_max>=18:
                extreme=own_max<=very_quiet and peer_max-own_max>=25
                harmonic_gap,level=_spectral_contrast(own,other,sr,p,(start-.025,start+.045,min(end,start+.12)))
                if extreme or (harmonic_gap is not None and harmonic_gap>=18 and level>=-48):
                    reason='near_silence' if extreme else 'weak_harmonics'
                else:info['ambiguous']+=1
            if reason is None:
                # Separate attack from duration. A peak in a distant later
                # section must not legitimize an attack in near-silence. Use a
                # robust attack window AND look ahead up to 650ms to protect
                # slow attacks and real sustains. Never remove by ratio alone.
                stop=min(end,start+.24)
                x=_slice(a,step,start-.035,stop+.025); y=_slice(b,step,start-.035,stop+.025)
                if len(x)>=3:
                    oq,pq=float(np.percentile(x,80)),float(np.percentile(y,80))
                    om,pm=float(np.max(x)),float(np.max(y))
                    later=_maximum(a,step,start+.24,min(end,start+.65))
                    if oq<=quiet and pq>=-38 and pq-oq>=17 and om<=quiet+8 and pm-om>=15 and (end-start<=.24 or later<=quiet+6):
                        harmonic_gap,level=_spectral_contrast(own,other,sr,p,(start+.015,start+.065,min(end-.005,start+.135)))
                        if harmonic_gap is not None and harmonic_gap>=18 and level>=-48:
                            reason='unsupported_attack'
                    # A second path uses a much longer, consistently weak
                    # neighborhood to distinguish a short residual attack from
                    # an independently active instrument. Peak, local energy,
                    # dynamic reference and harmony all have to agree.
                    if reason is None and end-start<=.48 and oq<=min(-40.,ref-20.) and pm-om>=15:
                        xn=_slice(a,step,start-.8,start+.8); yn=_slice(b,step,start-.8,start+.8)
                        if len(xn)>=60:
                            local=float(_db(np.mean(10**(xn/10))))
                            peer_local=float(_db(np.mean(10**(yn/10))))
                            if local<=min(-43.,ref-24.) and peer_local-local>=20 and np.max(xn)<=min(-32.,ref-16.):
                                harmonic_gap,level=_spectral_contrast(own,other,sr,p,(start+.015,start+.065,min(end-.005,start+.135)))
                                if harmonic_gap is not None and harmonic_gap>=15 and level>=-45 and level-harmonic_gap<=-42:
                                    reason='quiet_neighborhood'
            if reason:
                rejected.append(dict(_identity(start,end,p),own_peak_rms_db=round(own_max,2),
                    peer_peak_rms_db=round(peer_max,2),harmonic_gap_db=round(harmonic_gap,2) if harmonic_gap is not None else None,reason=reason))
                blocked.add((start,end,p));continue
            edit=_release_guard(a,step,start,end,ref,own,sr,p)
            if edit:
                trimmed.append(edit);blocked.add((start,end,p))
        # Phrase evidence is conservative and offset-specific. Preserve the
        # original v2 identity format for existing sidecar readers.
        from guitar_phrase_refinement import phrase_bleed,short_releases
        phrase_rejected,phrase_review=phrase_bleed(aligned,blocked,own,other,sr,a,b,step,_harmonic_db)
        rejected.extend(phrase_rejected)
        blocked.update((n['start_sec'],n['end_sec'],n['pitch']) for n in phrase_rejected)
        # Use original (not rounded) identities for blocked notes.
        blocked_keys={(round(s,6),round(e,6),p) for s,e,p in blocked}
        blocked_exact={n for n in aligned if (round(n[0],6),round(n[1],6),n[2]) in blocked_keys}
        short=short_releases(aligned,blocked_exact,a,step)
        trimmed.extend(short);blocked.update((n['start_sec'],n['end_sec'],n['pitch']) for n in short)
        info['phrase_review']=phrase_review
        info['phrase_rejected']=len(phrase_rejected)
        info['short_releases']=len(short)
        # Both stems must be deeply silent throughout the discarded pre-roll.
        active=np.flatnonzero((a>-65.)|(b>-65.))
        info['silent_intro_until_sec']=round(float(active[0])*step,6) if len(active) else 0.
        # Never erase a complete transcription on acoustics alone.
        if rejected and len(rejected)>=len(notes)*.8:
            return dict(info,status='review_only',ambiguous=info['ambiguous']+len(rejected))
        mod=_modulation_groups(aligned,own,sr,a,step)
        blocked_ids={(round(s,6),round(e,6),p) for s,e,p in blocked}
        info['modulation_groups']=[g for g in mod if not any((n['start_sec'],n['end_sec'],n['pitch']) in blocked_ids for n in g['members'])]
        info['rejected']=rejected;info['trimmed']=trimmed
        return info
    except (OSError,ValueError,TypeError,AttributeError,IndexError,OverflowError) as exc:
        return dict(info,status='unavailable',error=str(exc),rejected=[],trimmed=[],modulation_groups=[])


def filter_debleed(notes, profile, offset_ms):
    """Apply reproducible note edits to derived data. Support v1 sidecars until
    regeneration, so updating the program never silently changes old preview."""
    notes=list(notes)
    decision=(profile or {}).get('debleed') or {}
    if decision.get('revision') not in (1,REVISION) or decision.get('status')!='checked' or not decision.get('enabled') or decision.get('offset_ms')!=int(offset_ms or 0):
        return notes
    def identity(row):
        s,e,p=float(row['start_sec']),float(row['end_sec']),int(row['pitch'])
        if not math.isfinite(s) or not math.isfinite(e) or s<0 or e<=s or not 0<=p<=127: raise ValueError('Invalid identity')
        return s,e,p
    def match(n,key):
        s,e,p=key
        return n[2]==p and abs(n[0]-s)<=.008 and abs(n[0]+n[1]-e)<=.012
    try:
        by_pitch={}; trim={}
        for row in decision.get('rejected',[]):
            key=identity(row);by_pitch.setdefault(key[2],[]).append(key)
        if decision['revision']==REVISION:
            for row in decision.get('trimmed',[]):
                key=identity(row);t=float(row['new_end_sec'])
                if not math.isfinite(t) or not key[0]<t<key[1]:raise ValueError('Invalid release')
                trim.setdefault(key[2],[]).append((key,t))
        # Only apply a continuation when ALL exact members are present once.
        # This avoids extending notes when tuning, deduplication or metadata
        # have changed. No partial continuation or unverified pitch extension.
        changes={}; removed=set(); indexes={}
        for i,n in enumerate(notes):indexes.setdefault(n[2],[]).append(i)
        if decision['revision']==REVISION:
            for row in decision.get('modulation_groups',[]):
                keys=[identity(r) for r in row['members']]; t=float(row['new_end_sec'])
                if len(keys)<4 or len({k[2] for k in keys})!=1 or not math.isfinite(t) or abs(t-keys[-1][1])>.001 or any(a[0]>=b[0] for a,b in zip(keys,keys[1:])):raise ValueError('Invalid modulation')
                ids=[[i for i in indexes.get(key[2],[]) if match(notes[i],key)] for key in keys]
                if any(len(x)!=1 for x in ids):continue
                seq=[x[0] for x in ids]
                if len(set(seq))!=len(seq) or any(i in removed or i in changes for i in seq):continue
                if any(any(match(notes[i],key) for key in by_pitch.get(notes[i][2],[])) or any(match(notes[i],key) for key,_ in trim.get(notes[i][2],[])) for i in seq):continue
                changes[seq[0]]=t;removed.update(seq[1:])
        out=[]
        for i,n in enumerate(notes):
            if i in removed or any(match(n,k) for k in by_pitch.get(n[2],[])): continue
            if i in changes:
                out.append((n[0],max(n[1],changes[i]-n[0]),*n[2:]));continue
            ends=[t for k,t in trim.get(n[2],[]) if match(n,k)]
            if ends and min(ends)>n[0]:out.append((n[0],min(n[1],min(ends)-n[0]),*n[2:]))
            else:out.append(n)
        return out
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,OverflowError):
        return notes
