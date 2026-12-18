"""Guitar-only duration boundary, derived from measured STEM metadata."""
import math

def duration_from_meta(meta):
    try:
        d=float(meta['audio_integrity']['guitar']['duration_sec'])
        return d if math.isfinite(d) and d>0 else None
    except (KeyError,TypeError,ValueError): return None

def with_duration(opts,meta):
    return dict(opts or {},guitar_audio_duration=duration_from_meta(meta))
