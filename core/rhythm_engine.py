"""Validated beat tracking and non-destructive recovery of missing library grids.
Librosa supplies beat timestamps, never invented downbeat detections.
"""
import math
from pathlib import Path
import numpy as np


def clean_times(values):
    try:
        a=np.asarray(values if values is not None else [], dtype=float).reshape(-1)
    except (ValueError,TypeError):
        return []
    return sorted(set(float(x) for x in a if math.isfinite(x) and x>=0))


def validate_beats(beats, duration=None):
    b=clean_times(beats)
    if len(b)<4:
        return False
    gaps=np.diff(b); ibi=float(np.median(gaps))
    if not .19<=ibi<=1.5 or np.mean((gaps>=.45*ibi)&(gaps<=1.8*ibi))<.75:
        return False
    if duration and duration>8:
        if b[-1]>duration+1 or b[-1]-b[0]<.65*duration:
            return False
    return True


def valid_downbeats(beats, downbeats):
    b=np.asarray(beats,dtype=float); d=clean_times(downbeats)
    if len(b)<4 or len(d)<2: return None
    tolerance=min(.09,.25*float(np.median(np.diff(b))))
    good=[float(b[np.argmin(abs(b-x))]) for x in d if np.min(abs(b-x))<=tolerance]
    good=sorted(set(good))
    return good if len(good)>=2 else None


def nominal_bpm(beats):
    return int(round(60/float(np.median(np.diff(beats)))))


def adapt_manual_tempo(beats, downbeats, manual_bpm):
    """Use manual BPM as a metrical prior, not permission to erase audio timestamps.
    Half/double corrections preserve the detected pulse anchors. Other disagreements
    retain audio-derived tempo and are exposed in the source label by caller.
    """
    b=list(beats); d=downbeats
    original_b,original_d=b,d
    if manual_bpm and 40<=manual_bpm<=260:
        ratio=manual_bpm/nominal_bpm(b)
        if abs(ratio-2)<.18:
            b=[x for a,z in zip(b,b[1:]) for x in (a,(a+z)/2)]+[b[-1]]
            d=None # meter after changing tactus is not known
        elif abs(ratio-.5)<.065:
            phase=0
            if d:
                phase=int(np.argmin(abs(np.asarray(b)-d[0])))%2
            b=b[phase::2];d=None
    return (b,d) if validate_beats(b) else (original_b,original_d)


def track_librosa(y,sr=22050,prior=None):
    import librosa
    y=np.asarray(y,dtype=np.float32)
    if y.ndim!=1 or len(y)<2*sr or not np.isfinite(y).all() or float(np.sqrt(np.mean(y*y)))<1e-5:
        raise ValueError('Audio insufficiente per rilevare pulsazioni')
    hop=max(1,int(round(sr*.01)))
    onset=librosa.onset.onset_strength(y=y,sr=sr,hop_length=hop)
    kwargs={'onset_envelope':onset,'sr':sr,'hop_length':hop,'trim':False}
    if prior and 40<=prior<=260: kwargs['start_bpm']=float(prior)
    _, frames=librosa.beat.beat_track(**kwargs)
    beats=clean_times(librosa.frames_to_time(frames,sr=sr,hop_length=hop))
    if not validate_beats(beats,len(y)/sr): raise ValueError('Griglia librosa non sufficientemente affidabile')
    return beats


def compatible_grids(a,b):
    """Beat rates and phases must agree before replacing mix with drum tracking."""
    if not validate_beats(a) or not validate_beats(b):return False
    a=np.asarray(a); b=np.asarray(b); ibi=float(np.median(np.diff(a)))
    if abs(float(np.median(np.diff(b)))-ibi)>.05*ibi:return False
    a=a[(a>=b[0])&(a<=b[-1])]
    if len(a)<4:return False
    idx=np.clip(np.searchsorted(b,a),1,len(b)-1)
    distance=np.minimum(abs(a-b[idx]),abs(a-b[idx-1]))
    return bool(np.mean(distance<=.25*ibi)>=.75 and np.median(distance)<=.15*ibi)


def first_bar_diagnostics(beats,downbeats,bpm,mult=1,shift=0):
    from tab_engine import build_sixteenth_timeline
    grid,meter,_=build_sixteenth_timeline(beats,downbeats,bpm,10,bpm_multiplier=mult,downbeat_shift=shift)
    duration=float(grid[meter*4]) if len(grid)>meter*4 else float(grid.end_time)
    expected=meter*60/(bpm*mult)
    return {"first_bar_sec":round(duration,3),"nominal_bar_sec":round(expected,3),
            "first_bar_ratio":round(duration/expected,3),
            "first_bar_review":bool(abs(duration/expected-1)>.25 or not downbeats)}


def midi_grid_comparison(song_dir,beats,offsets=None):
    """Advisory only: compare MIDI attacks with audio and internal MIDI beat grids.
    This is not independent ground truth and never changes the audio beat grid.
    """
    import pretty_midi
    import warnings
    result={}
    def errors(attacks,anchors):
        if len(anchors)<2:return None
        anchors=np.asarray(anchors)
        grid=np.sort(np.concatenate([anchors[:-1]+np.diff(anchors)*k/4 for k in range(4)]+[anchors[-1:]]))
        a=np.asarray(attacks); a=a[(a>=grid[0])&(a<=grid[-1])]
        if not len(a):return None
        i=np.clip(np.searchsorted(grid,a),1,len(grid)-1)
        e=np.minimum(abs(a-grid[i]),abs(a-grid[i-1]))
        return round(float(np.median(e))*1000,2)
    for path in sorted((Path(song_dir)/'tabs').glob('*.mid')):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                pm=pretty_midi.PrettyMIDI(str(path))
                midi_beats=pm.get_beats()
            offset=float((offsets or {}).get(path.stem,0))/1000
            attacks=[n.start+offset for i in pm.instruments if not i.is_drum for n in i.notes]
            result[path.stem]={'audio_grid_median_ms':errors(attacks,beats),
              'midi_grid_median_ms':errors(attacks,np.asarray(midi_beats)+offset),
              'midi_tempo_events':len(pm.get_tempo_changes()[0]),
              'midi_tempo_warning':any('Tempo' in str(w.message) for w in caught)}
        except Exception as exc:
            result[path.stem]={'error':str(exc)}
    return result


def library_audio(song_dir):
    """Rebuild only primary mixer stems; do not sum guitar split duplicates."""
    import librosa
    root=Path(song_dir); names=('bass','drums','guitar','piano','vocals','other')
    mix=None; drums=None; used=[]
    for name in names:
        candidates=(root/'original_stems'/f'{name}.wav',root/'stems'/f'{name}.mp3',root/'stems'/f'{name}.wav')
        p=next((x for x in candidates if x.is_file()),None)
        if p is None:continue
        try:y,_=librosa.load(str(p),sr=22050,mono=True)
        except Exception:continue
        if len(y)<22050 or not np.isfinite(y).all() or np.sqrt(np.mean(y*y))<1e-5:continue
        if name=='drums':drums=y
        if mix is None:mix=np.zeros(len(y),dtype=np.float32)
        if len(y)>len(mix):mix=np.pad(mix,(0,len(y)-len(mix)))
        mix[:len(y)]+=y;used.append(name)
    return mix,drums,used


def estimate_metric_phase(beats, mix, drums=None, sr=22050):
    """Conservative 4/4 phase estimate; never a verified neural downbeat."""
    b=np.asarray(clean_times(beats)); result={'phase':None,'confidence':'insufficiente','scores':[]}
    if not validate_beats(b) or len(b)<32 or mix is None:return result
    from tab_engine import _repair_beats
    b,ibi=_repair_beats(b.tolist(),[],nominal_bpm(b)); b=np.asarray(b)
    def features(y):
        y=np.asarray(y,dtype=np.float32); n=int(sr*.12); freq=np.fft.rfftfreq(n,1/sr)
        pitch=np.round(69+12*np.log2(np.maximum(freq,1)/440)).astype(int)%12
        mask=(freq>=55)&(freq<=1800); chrom=[]; low=[]; high=[]
        for t in b:
            j=round(t*sr); a=j-int(.035*sr); x=y[max(0,a):max(0,a)+n]; x=np.pad(x,(0,max(0,n-len(x))))[:n]
            s=abs(np.fft.rfft(x*np.hanning(n))); c=np.bincount(pitch[mask],weights=s[mask],minlength=12); chrom.append(c/(np.linalg.norm(c)+1e-9))
            low.append(np.log1p(np.sum(s[(freq>=35)&(freq<160)]))); high.append(np.log1p(np.sum(s[(freq>=180)&(freq<3500)])))
        return np.asarray(chrom),np.asarray(low),np.asarray(high)
    c,_,_=features(mix); change=np.r_[0,1-np.sum(c[1:]*c[:-1],axis=1)]
    def standard(x):return np.clip((x-np.median(x))/(np.std(x)+1e-9),-3,3)
    h=standard(change); d=np.zeros(len(b))
    if drums is not None:
        _,lo,hi=features(drums); d=standard(lo)-.35*standard(hi)
    def scores(indices):
        return np.array([np.mean(h[indices[indices%4==p]])+.25*np.mean(d[indices[indices%4==p]]) for p in range(4)])
    idx=np.arange(4,len(b)-4); s=scores(idx); p=int(np.argmax(s)); halves=[int(np.argmax(scores(x))) for x in np.array_split(idx,2)]
    margin=float(np.sort(s)[-1]-np.sort(s)[-2]); result.update(scores=s.round(4).tolist(),candidate=p,margin=round(margin,4),halves=halves)
    if margin>=.12 and halves==[p,p]:result.update(phase=p,confidence='stimata',downbeats=b[p::4].tolist())
    return result
