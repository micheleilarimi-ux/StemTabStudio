"""CPU-only, read-only MIDI/audio alignment. Negative shift advances MIDI notes.

Uses onset novelty and pitch agreement; refuses ambiguous estimates. No model,
no network, no modification of MIDI or audio. Designed for isolated stems.
"""
from pathlib import Path
import subprocess
import hashlib
import json
import os
import tempfile
from smart_music import distinct_notes
import numpy as np
from scipy.signal import find_peaks
from scipy.fft import rfft, irfft, next_fast_len

SR = 8000
HOP = 40  # 5 ms
STEP_SEC = HOP / SR
STEP_MS = int(STEP_SEC * 1000)


def decode_audio(path):
    p = subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(path),
                        '-vn','-ac','1','-ar',str(SR),'-f','f32le','pipe:1'],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                       timeout=180, check=True)
    return np.frombuffer(p.stdout,dtype='<f4').copy()


def features(audio, monophonic=True):
    audio=np.asarray(audio,dtype=np.float32)
    if audio.ndim != 1 or len(audio)<SR or not np.isfinite(audio).all():
        raise ValueError('Audio insufficiente o non valido.')
    if np.sqrt(np.mean(audio**2)) < 10**(-65/20):
        raise ValueError('Stem silenzioso: Auto Sync non applicabile.')
    win=640 if monophonic else 1024
    pad=np.pad(audio,(win//2,win//2))
    frames=np.lib.stride_tricks.sliding_window_view(pad,win)[::HOP]
    n=len(frames); pitch=np.full(n,np.nan); periodic=np.zeros(n); rms=np.zeros(n)
    # Spectral flux, computed in batches to bound memory use.
    flux=np.zeros(n); prev=None
    spectra=[] if not monophonic else None
    nfft=next_fast_len(2*win)
    for i in range(0,n,512):
        x=frames[i:i+512].copy(); x-=x.mean(axis=1,keepdims=True)
        rms[i:i+len(x)]=np.sqrt(np.mean(x*x,axis=1))
        spec=np.abs(rfft(x*np.hanning(win),n=2048,axis=1))
        log=np.log1p(spec*10)
        lead=log[:1] if prev is None else prev[None,:]
        flux[i:i+len(x)]=np.maximum(np.diff(np.vstack([lead,log]),axis=0),0).mean(axis=1)
        prev=log[-1]
        if not monophonic:
            # Note-bin harmonic evidence, normalized within each frame.
            f=440*2**((np.arange(128)-69)/12)
            bins=f*2048/SR
            weights=np.zeros((len(x),128),dtype=np.float32)
            for h,w in ((1,1.),(2,.45),(3,.22)):
                idx=np.clip(np.round(bins*h).astype(int),1,spec.shape[1]-1)
                valid=(bins*h<spec.shape[1]-1)&(bins*h>=2)
                weights += w*np.maximum.reduce([spec[:,idx],spec[:,np.maximum(1,idx-1)],spec[:,np.minimum(spec.shape[1]-1,idx+1)]])*valid
            weights/=np.maximum(weights.max(axis=1,keepdims=True),1e-8)
            spectra.append(weights)
            continue
        ac=irfft(abs(rfft(x,n=nfft,axis=1))**2,n=nfft,axis=1)[:,:win//2]
        ac/=np.maximum(ac[:,:1],1e-12)
        # Unbiased lag correction; reject weak periodic peaks.
        ac*=win/(win-np.arange(ac.shape[1]))
        for j,row in enumerate(ac):
            peaks,_=find_peaks(row[7:270]); peaks=peaks+7
            if not len(peaks): continue
            best=max(row[peaks]); good=peaks[row[peaks]>=max(.42,best*.86)]
            if not len(good): continue
            lag=int(good[0]); a,b,c=row[lag-1:lag+2]
            correction=.5*(a-c)/(a-2*b+c) if abs(a-2*b+c)>1e-9 else 0
            hz=SR/(lag+np.clip(correction,-.5,.5))
            pitch[i+j]=69+12*np.log2(hz/440); periodic[i+j]=row[lag]
    active=rms>max(1e-5,np.percentile(rms,90)*.025)
    # Normalize novelty locally enough to handle soft notes; cap isolated spikes.
    scale=max(float(np.percentile(flux[active],90)) if active.any() else 0,1e-8)
    flux=np.clip(flux/scale,0,2)/2
    return pitch,periodic,active,flux,(None if monophonic else np.concatenate(spectra))


def estimate_offset(audio, midi_data, instrument='bass', grid=None, smart_cleanup=False, detect_slides=False):
    mono=instrument in ('bass','trumpet','sax','vocals')
    distinct,removed=distinct_notes(midi_data.instruments,enabled=smart_cleanup)
    notes=sorted((float(n.start),float(n.end),int(n.pitch)) for n in distinct
                 if np.isfinite(n.start) and np.isfinite(n.end) and n.start>=0
                 and n.end-n.start>=.045 and 0<=n.pitch<=127)
    if instrument=='guitar':
        notes=[(a,b,k) for a,b,k in notes if a < len(audio)/SR+2 and b>0]
    if len(notes)<12: raise ValueError('Servono almeno 12 note MIDI utilizzabili.')
    p,q,active,flux,spec=features(audio,mono)
    all_notes=notes
    # Bound temporary matrix size on densely polyphonic / long MIDI files.
    if len(notes)>3000:
        notes=[notes[i] for i in np.linspace(0,len(notes)-1,3000,dtype=int)]
    start,end,keys=np.asarray(notes).T; keys=keys.astype(int)
    # Sample note interiors, avoiding the immediate transient and release.
    center=start+np.minimum((end-start)*.5,.16)
    # Distinct MIDI onsets (chords contribute once to attack matching).
    shifts=np.arange(-2000//STEP_MS,2000//STEP_MS+1,dtype=int)
    def evaluate(mask):
        c=np.rint(center[mask]/STEP_SEC).astype(int)
        k=keys[mask]; idx=c[None,:]+shifts[:,None]
        valid=(idx>=0)&(idx<len(active)); ix=np.clip(idx,0,len(active)-1)
        if mono:
            reliable=active[ix]&(q[ix]>=.42)&np.isfinite(p[ix])&valid
            err=np.abs(p[ix]-k[None,:]); match=(err<=.7)&reliable
            # Fixed denominator discourages alignment to only a few easy notes.
            ps=match.mean(axis=1)
        else:
            ps=(spec[ix,k[None,:]]*active[ix]*valid).mean(axis=1)
            reliable=active[ix]&valid
        onset=np.unique(np.rint(start[mask]/STEP_SEC).astype(int))
        if instrument=='guitar':
            # A strummed chord contributes one onset, not six. Limit influence
            # of chorus/tremolo by retaining pitch evidence as primary signal.
            onset=onset[np.r_[True,np.diff(onset)>4]] if len(onset) else onset
        oi=onset[None,:]+shifts[:,None]; ov=(oi>=0)&(oi<len(flux)); oi=np.clip(oi,0,len(flux)-1)
        # Flux centered on onset; max within ±10ms tolerates detector jitter.
        onsetval=np.maximum.reduce([flux[np.clip(oi+d,0,len(flux)-1)] for d in (-2,-1,0,1,2)])
        os=(onsetval*ov).mean(axis=1)
        return .85*ps+.15*os,ps,os,reliable.mean(axis=1)
    allmask=np.ones(len(notes),dtype=bool)
    scores,ps,os,cov=evaluate(allmask)
    best=int(np.argmax(scores)); offset=int(shifts[best]*STEP_MS)
    # Independent rival must be at least 100ms away (same peak is not ambiguity).
    rival=np.abs(shifts-shifts[best])>=100//STEP_MS
    margin=float(scores[best]-scores[rival].max())
    acoustic_offset=offset
    grid_detail=None
    if grid is not None and len(grid)>4 and mono:
        g=np.asarray(grid,dtype=float)
        # Never choose another rhythmic phase: refine only within ±25 ms
        # of the acoustic maximum, and only on its near-optimal plateau.
        close=np.flatnonzero((np.abs(shifts-shifts[best])*STEP_MS<=25)&(scores>=scores[best]-.018))
        def grid_error(i):
            v=start+shifts[i]*STEP_SEC
            idx=np.clip(np.searchsorted(g,v),1,len(g)-1)
            dist=np.minimum(abs(v-g[idx-1]),abs(v-g[idx]))
            return float(np.mean(np.minimum(dist,.045)))
        if len(close)>1:
            errors=[grid_error(i) for i in close]
            chosen=int(close[int(np.argmin(errors))])
            grid_detail={'acoustic_offset_ms':acoustic_offset,'grid_offset_ms':int(shifts[chosen]*STEP_MS),
                         'grid_error_before_ms':round(grid_error(best)*1000,2),'grid_error_after_ms':round(grid_error(chosen)*1000,2),
                         'acoustic_score_loss':round(float(scores[best]-scores[chosen]),4)}
            if grid_error(best)-grid_error(chosen)>=.002:
                best=chosen; offset=int(shifts[best]*STEP_MS)
    segments=[]
    for a,b in zip(np.linspace(start.min(),start.max()+.001,5)[:-1],np.linspace(start.min(),start.max()+.001,5)[1:]):
        mask=(start>=a)&(start<b)
        if mask.sum()<12: continue
        ss,pp,oo,cc=evaluate(mask); bi=int(np.argmax(ss))
        segments.append({'start_sec':round(float(a),2),'end_sec':round(float(b),2),'notes':int(mask.sum()),'offset_ms':int(shifts[bi]*STEP_MS),'score':round(float(ss[bi]),4)})
    agree=sum(abs(s['offset_ms']-offset)<=60 for s in segments)
    stable=len(segments)>=2 and agree>=max(2,len(segments)-1)
    high=bool(mono and stable and margin>=.035 and ps[best]>=.60 and cov[best]>=.65 and abs(offset)<2000 and abs(acoustic_offset)<2000)
    # Polyphonic / mixed stems can suggest but never auto-apply without confirmation.
    if instrument in ('trumpet','sax'): high=False
    reasons=[]
    if not stable: reasons.append('Offset non stabile nelle sezioni.')
    if margin<.035: reasons.append('Picchi alternativi simili: possibile ambiguità ritmica.')
    if ps[best]<.60 or cov[best]<.65: reasons.append('Evidenza acustica insufficiente.')
    if abs(offset)==2000 or abs(acoustic_offset)==2000: reasons.append('Ottimo al limite della ricerca.')
    if not mono or instrument in ('trumpet','sax'): reasons.append('Stem polifonico o misto: conferma manuale necessaria.')
    sustain=[]
    if mono:
        # Diagnostic only: a periodic, matching pitch is evidence of sustain,
        # not proof of the played note. Never shorten the MIDI automatically.
        for a,b,k in all_notes:
            if b-a<2: continue
            first=max(0,int(np.ceil((a+offset/1000)/STEP_SEC)))
            last=min(len(p)-1,int(np.floor((b+offset/1000)/STEP_SEC)))
            if last<=first: continue
            ok=active[first:last+1]&(q[first:last+1]>=.42)&(np.abs(p[first:last+1]-k)<=.7)
            hit=np.flatnonzero(ok)
            tail=(last-first-hit[-1])*STEP_SEC if len(hit) else (last-first)*STEP_SEC
            sustain.append({'midi_start_sec':round(a,3),'pitch':k,'midi_duration_sec':round(b-a,3),
                            'pitch_support_fraction':round(float(ok.mean()),3),'tail_without_pitch_support_sec':round(float(tail),3)})
    slides=[]  # Articolazioni sperimentali disabilitate
    return {'duplicate_notes':removed,'acoustic_slides':slides,'offset_ms':offset,'confidence':'alta' if high else 'da verificare','auto_safe':high,
            'notes':len(notes),'total_eligible_notes':len(all_notes),'sustain_diagnostics':sustain,'pitch_score':round(float(ps[best]),4),'pitch_score_zero':round(float(ps[len(shifts)//2]),4),
            'onset_score':round(float(os[best]),4),'coverage':round(float(cov[best]),4),
            'margin':round(margin,4),'segments':segments,'reasons':reasons,'method':'pitch+onset DSP 5 ms' if instrument!='guitar' else 'guitar polyphonic pitch + grouped onsets DSP 5 ms',
            'range_ms':[-2000,2000],'acoustic_offset_ms':acoustic_offset,'grid_refinement':grid_detail}


def _midi_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_slide_cache(cache_path,midi_path,result):
    cache_path=Path(cache_path)
    payload={'midi_sha256':_midi_hash(midi_path),'offset_ms':int(result['offset_ms']),
             'pairs':result.get('acoustic_slides',[]) if result.get('auto_safe') else [],'diagnostics':result}
    # Unique temp file avoids collision between two concurrent requests.
    fd,tmp=tempfile.mkstemp(prefix=cache_path.name+'.',suffix='.tmp',dir=cache_path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f: json.dump(payload,f,separators=(',',':'))
        os.replace(tmp,cache_path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_sync_cache(cache_path,midi_path):
    try:
        data=json.loads(Path(cache_path).read_text(encoding='utf-8'))
        if data['midi_sha256']==_midi_hash(midi_path):
            return data
    except (OSError,ValueError,TypeError,KeyError): pass
    return {}


def load_slide_cache(cache_path,midi_path,offset_ms):
    data=load_sync_cache(cache_path,midi_path)
    return data.get("pairs",[]) if data.get("offset_ms")==int(offset_ms) else []


def estimate_song_offset(song_dir, tab, smart_cleanup=False, detect_slides=False):
    import json
    import pretty_midi
    song_dir=Path(song_dir)
    meta=json.loads((song_dir/'meta.json').read_text(encoding='utf-8'))
    if tab not in meta.get('tabs',[]) or not tab.replace('_','').isalnum():
        raise ValueError('Tablatura non valida.')
    instrument='guitar' if tab.startswith('guitar') else tab
    if instrument not in ('bass','guitar','piano','trumpet','sax','vocals'):
        raise ValueError('Strumento non supportato.')
    key='other' if instrument in ('trumpet','sax') else tab
    if tab in ('guitar_clean','guitar_distorted','guitar_acoustic'): key='guitar'
    candidates=[song_dir/'processed_stems'/f'{key}.wav',song_dir/'original_stems'/f'{key}.wav',song_dir/'stems'/f'{key}.mp3']
    source=next((x for x in candidates if x.is_file()),None)
    if source is None: raise ValueError('Stem di riferimento non disponibile.')
    midi=pretty_midi.PrettyMIDI(str(song_dir/'tabs'/f'{tab}.mid'))
    grid=None
    rhythm_path=song_dir/'rhythm.json'
    if rhythm_path.is_file():
        from tab_engine import build_sixteenth_timeline
        rhythm=json.loads(rhythm_path.read_text(encoding='utf-8'))
        if len(rhythm.get('beats') or [])>=4:
            grid,_,_=build_sixteenth_timeline(rhythm['beats'],rhythm.get('downbeats'),int(meta.get('bpm',120)),
                    midi.get_end_time()+2,bpm_multiplier=meta.get('bpm_multiplier',1),downbeat_shift=meta.get('downbeat_shift',0))
    result=estimate_offset(decode_audio(source),midi,instrument,grid,smart_cleanup=smart_cleanup,detect_slides=detect_slides)
    result.update({'tab':tab,'source':str(source.relative_to(song_dir))})
    tags=meta.get('transcription_preprocessing') or {}
    tag=tags.get(tab,tags.get('guitar') if tab in ('guitar_clean','guitar_distorted','guitar_acoustic') else None)
    if tag not in (None,'','Originale'):
        result['reasons'].append('La trascrizione usa audio trattato; confronto con lo stem del mixer.')
        result['auto_safe']=False; result['confidence']='da verificare'
    if detect_slides or smart_cleanup:
        save_slide_cache(song_dir/"tabs"/f"{tab}.slides.json",song_dir/"tabs"/f"{tab}.mid",result)
    return result
