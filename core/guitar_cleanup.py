"""Conservative, guitar-only end-of-audio guard. No source audio/MIDI writes.
A sustained near-silent suffix is evidence; internal gaps and pitch/timbre are
not. All channels are checked independently (no stereo cancellation).
"""
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf

REVISION = 1


def stem_path(root, tab):
    key = 'guitar' if tab in ('guitar_clean','guitar_distorted','guitar_acoustic') else tab
    for folder, ext in (('processed_stems','.wav'),('original_stems','.wav'),('stems','.mp3')):
        p = Path(root)/folder/(key+ext)
        if p.is_file():
            return p
    return None


def inspect_tail(path):
    """20 ms windows, channel-max RMS AND peak, minimum 600 ms quiet suffix.
    Absolute limits (-65 RMS/-55 peak) prevent removing quiet but audible tails;
    relative limits are stricter for quiet recordings. Leave an 80 ms margin.
    """
    result={'revision':REVISION,'status':'unavailable','cutoff_sec':None}
    if path is None:
        return result
    try:
        with sf.SoundFile(str(path)) as f:
            sr=f.samplerate; hop=max(1,round(sr*.02)); duration=f.frames/sr
            rms=[]; peak=[]
            for block in f.blocks(blocksize=hop*500,dtype='float32',always_2d=True):
                if not np.isfinite(block).all(): raise ValueError('Audio non finito')
                if len(block)%hop: block=np.pad(block,((0,hop-len(block)%hop),(0,0)))
                x=block.reshape(-1,hop,f.channels)
                rms.extend(10*np.log10(np.maximum(1e-24,np.mean(x*x,axis=1).max(axis=1))))
                peak.extend(20*np.log10(np.maximum(1e-12,np.abs(x).max(axis=(1,2)))))
        if not rms: raise ValueError('Audio vuoto')
        rms=np.asarray(rms); peak=np.asarray(peak)
        ref=float(np.percentile(rms,90)); rms_limit=min(-65.,ref-38.); peak_limit=min(-55.,ref-28.)
        active=np.flatnonzero((rms>rms_limit)|(peak>peak_limit))
        result.update(duration_sec=duration,rms_limit_db=round(rms_limit,2),peak_limit_db=round(peak_limit,2),source=Path(path).name,status='no_quiet_tail')
        if ref < -55 or not len(active):
            result['status']='insufficient_signal'; return result
        end=min(duration,(int(active[-1])+1)*hop/sr)
        result['last_audible_sec']=round(end,6)
        if duration-end>=.6:
            result.update(status='confirmed',cutoff_sec=round(min(duration,end+.08),6))
        return result
    except Exception as exc:
        result['error']=str(exc); return result


def cutoff(profile):
    try:
        x=float(profile['cutoff_sec']); d=float(profile['duration_sec'])
        if profile.get('revision')==REVISION and profile.get('status')=='confirmed' and math.isfinite(x) and 0<x<d and d-x>=.5: return x
    except (TypeError,ValueError,KeyError,AttributeError): pass
    return None


def filter_tail(notes, profile):
    end=cutoff(profile)
    if end is None: return list(notes)
    # Keep real attacks before the silence, cap only the unsupported sustain.
    return [(s,min(d,end-s),p,v) for s,d,p,v in notes if s<end]


def apply_guards(notes,profile,offset_ms):
    """Run exact-identity operations before any duration or pitch edit."""
    from guitar_debleed import filter_debleed
    from guitar_validation import filter_validated
    notes=filter_debleed(notes,profile,offset_ms)
    notes=filter_validated(notes,profile,offset_ms)
    if (profile or {}).get("riff_refinement"):
        from guitar_riff import apply as apply_riff
        notes=apply_riff(notes,profile,offset_ms)
    return filter_tail(notes,profile)


def playable_guitar_notes(notes,profile,offset_ms,audio_end,low,high,enabled=True,legacy=False):
    """One common pre-quantization path for notation and corrected preview.
    Historical v1/v2 sidecars lack guard_order; keep their preview unchanged
    until regenerated, not a mix of old score and new corrections.
    """
    if enabled and not legacy:
        notes=apply_guards(notes,profile,offset_ms)
    out=[]
    for s,d,p,v in notes:
        while p<low and p+12<=high:p+=12
        if audio_end:
            if s>=audio_end:continue
            d=min(d,audio_end-s)
        if low<=p<=high and d>0:out.append((s,d,p,v))
    if enabled and legacy:
        from guitar_debleed import filter_debleed, REVISION as DEBLEED_REVISION
        from guitar_validation import filter_validated
        v2=((profile or {}).get('debleed') or {}).get('revision')==DEBLEED_REVISION
        if v2:out=filter_debleed(out,profile,offset_ms)
        out=filter_tail(out,profile)
        out=filter_validated(out,profile,offset_ms)
        if not v2:out=filter_debleed(out,profile,offset_ms)
    return out


def sidecar(midi_path):
    return Path(midi_path).with_suffix('.guitar_guard.json')


def load(midi_path):
    try: return json.loads(sidecar(midi_path).read_text(encoding='utf-8'))
    except (OSError,ValueError): return {}


def diagnostics(profile, midi_data, offset_ms, duration, enabled=True, instruments=None):
    end=cutoff(profile) if enabled else None
    delta=max(-2000,min(2000,int(offset_ms or 0)))/1000
    notes=[n for i in (midi_data.instruments if instruments is None else instruments) if not i.is_drum for n in i.notes]
    starts=[(max(0,n.start+delta),n.end+delta,n.pitch) for n in notes if n.end+delta>max(0,n.start+delta)]
    eligible=[(s,e,p) for s,e,p in starts if not duration or s<duration]
    return dict(profile,enabled=bool(enabled),removed_attacks=int(sum(s>=end for s,e,p in eligible)) if end is not None else 0,
                clipped_sustains=int(sum(s<end<e for s,e,p in eligible)) if end is not None else 0,
                outside_file=int(sum(s>=duration for s,e,p in starts)) if duration else 0,offset_ms=int(offset_ms or 0))
