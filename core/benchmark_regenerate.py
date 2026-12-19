"""Rebuild only derived notation, retaining original MIDI and historical settings."""
import json, tempfile, shutil, os
from pathlib import Path
import pretty_midi
from midi_player import base_instrument, note_events
from tab_fidelity import report

def rebuild(root, run, refine=None, settings=None, debleed=None, confirm_debleed_offset_ms=None):
    import analyze as a
    root=Path(root); work=root/'benchmarks'/run
    result=json.loads((work/'result.json').read_text(encoding='utf-8'))
    meta=json.loads((work/'meta.json').read_text(encoding='utf-8'))
    tab=result['tab']; base=base_instrument(tab)
    if tab not in meta.get('tabs',[]) or not tab.replace('_','').isalnum(): raise ValueError('Tab non valida')
    if base not in ('bass','guitar'): raise ValueError('Rigenerazione disponibile per basso e chitarra')
    source=work/'tabs'/f'{tab}.mid'; pm=pretty_midi.PrettyMIDI(str(source))
    settings=settings or {}
    for key in ('bpm_multiplier','downbeat_shift'):
        if settings.get(key) is not None:
            val=settings[key]
            if key=='bpm_multiplier' and val not in (.5,1,2): raise ValueError('Moltiplicatore non valido')
            if key=='downbeat_shift' and not -8<=val<=8: raise ValueError('Downbeat non valido')
            meta[key]=val
    for inst,key in [('bass','bass_tuning'),('guitar','guitar_tuning'),('trumpet','trumpet_key'),('sax','sax_key')]:
        if settings.get(key) is not None: meta.setdefault('tunings',{})[inst]=settings[key]
    old_riff_offset=int((meta.get('midi_offsets_ms') or {}).get(tab,0))
    meta['cleanup_options']=a._resolve_cleanup_options(meta.get('cleanup_options') or {},**{k:settings[k] for k in ('smart_cleanup','filter_ghost_notes','suppress_octaves','merge_sustain','strum_grouping','adaptive_quantization','guitar_riff_refinement') if settings.get(k) is not None})
    if settings.get('midi_offset_ms') is not None: meta.setdefault('midi_offsets_ms',{})[tab]=max(-2000,min(2000,int(settings['midi_offset_ms'])))
    if refine is None: refine=result.get('dettato_bass_refinement',True)
    from dettato_refinement import options_for_engine
    song_meta=json.loads((root/'meta.json').read_text(encoding='utf-8'))
    meta["audio_integrity"]=song_meta.get("audio_integrity",meta.get("audio_integrity",{}))
    title=song_meta.get('title') or root.name
    engine=result.get('actual_engine','')
    label=a.FRIENDLY_TAB_LABELS.get(tab,tab)
    opts=options_for_engine(dict(meta.get('cleanup_options') or {},dettato_bass_refinement=bool(refine)),engine)
    from guitar_timing import with_duration
    opts=with_duration(opts,meta)
    from guitar_debleed import TABS as DEBLEED_TABS
    from guitar_sync_proof import trial_proof, pending
    ai_tab=tab in DEBLEED_TABS
    if confirm_debleed_offset_ms is not None and (not ai_tab or settings.get('midi_offset_ms') is not None):
        raise ValueError("Conferma Smart Guitar separata dall'applicazione dell'offset.")
    sync_verification=None
    if ai_tab:
        if debleed is None: debleed=result.get('guitar_debleed_enabled',True)
        opts['guitar_debleed_enabled']=bool(debleed)
        current=int((meta.get('midi_offsets_ms') or {}).get(tab,result.get('applied_offset_ms',0)))
        meta.setdefault('midi_offsets_ms',{})[tab]=current
        opts['guitar_debleed_sync_confirmed']=False
        sync_verification=pending(current)
    if base=='guitar':
        opts['guitar_treated_audio']=a.guitar_treated_audio(meta,tab)
        if opts['guitar_treated_audio'] and confirm_debleed_offset_ms is not None:
            raise ValueError('Smart Guitar non disponibile: MIDI da audio trattato.')
        from guitar_cleanup import inspect_tail,stem_path
        stem=stem_path(root,tab)
        from midi_benchmark import file_hash
        expected=result.get('stem_sha256')
        actual_stem=file_hash(stem) if stem else None
        if opts['guitar_treated_audio']:
            opts['guitar_tail_profile']={'revision':1,'status':'treated_audio','cutoff_sec':None}
        elif stem and expected and actual_stem!=expected:
            opts['guitar_tail_profile']={'revision':1,'status':'stem_changed','cutoff_sec':None}
        else:
            opts['guitar_tail_profile']=inspect_tail(stem)
            opts['guitar_validation_source']=stem
            opts['guitar_combined_source']=root/'tabs'/'guitar.mid'
        if tab=="guitar_distorted":
            from guitar_riff import authorize,eligible
            opts["guitar_riff_authorized"]=authorize(result,source,stem,root/'tabs'/'guitar.mid',
                int((meta.get('midi_offsets_ms') or {}).get(tab,0)),old_riff_offset,
                settings.get('guitar_riff_confirm_offset_ms'),
                eligible(tab,opts) and not (expected and expected!=actual_stem))
        if ai_tab:
            sync_verification=trial_proof(result,stem,tab,source,pm,current,
                enabled=bool(not opts['guitar_treated_audio'] and opts['guitar_debleed_enabled'] and opts.get('filter_ghost_notes',True)),
                confirm_offset=confirm_debleed_offset_ms,actual_stem=actual_stem)
            opts['guitar_debleed_sync_confirmed']=sync_verification['confirmed']
    beats,downbeats,sections=a._load_rhythm_data(work if (work/'rhythm.json').exists() else root,meta)
    if not beats: raise ValueError('Griglia ritmica non disponibile')
    # A legacy trial did not store beat anchors; use current song rhythm explicitly.
    with tempfile.TemporaryDirectory(dir=work,prefix='.regen-') as td:
        stage=Path(td); tabs=stage/'tabs'; tabs.mkdir(); shutil.copy2(source,tabs/source.name)
        a._write_tab_outputs(tabs,tab,label,base,pm,None,int(meta.get('bpm',120)),(meta.get('tunings') or {}).get(base) or ('standard_4' if base=='bass' else 'standard_6'),beats,downbeats,f"{title} — {engine}",opts,sections,float(meta.get('bpm_multiplier') or 1),int(meta.get('downbeat_shift',0)),int((meta.get('midi_offsets_ms') or {}).get(tab,0)))
        metrics=report(note_events(stage,tab,'corrected',meta),note_events(stage,tab,'score',meta))
        backup=work/'notation_pre3102'; backup.mkdir(exist_ok=True)
        for p in tabs.iterdir():
            if p.suffix=='.mid': continue
            dest=work/'tabs'/p.name
            if dest.exists() and not (backup/p.name).exists(): shutil.copy2(dest,backup/p.name)
            os.replace(p,dest)
        result.update(tab_fidelity=metrics,score_attacks=metrics['score_attacks'],corrected_notes=metrics['corrected_notes'],has_score=True,notation_revision=3102,dettato_bass_refinement=bool(base=="bass" and opts["dettato_bass_refinement"]),regeneration_grid='griglia salvata della prova' if (work/'rhythm.json').exists() else 'griglia attuale del brano')
        if base=='guitar':
            from guitar_cleanup import load
            result['guitar_silence_guard']=load(work/'tabs'/source.name)
            result['notation_revision']=3111
            if ai_tab:
                result['notation_revision']=3117
                result['guitar_debleed_enabled']=bool(debleed)
                result['guitar_debleed_sync']=sync_verification

        result['applied_offset_ms']=int((meta.get('midi_offsets_ms') or {}).get(tab,0))
        tmpmeta=work/'meta.json.tmp'; tmpmeta.write_text(json.dumps(meta,indent=2),encoding='utf-8'); os.replace(tmpmeta,work/'meta.json')
        tmp=work/'result.json.tmp'; tmp.write_text(json.dumps(result,indent=2),encoding='utf-8'); os.replace(tmp,work/'result.json')
    return result


def estimate_trial(root, run, smart_cleanup=True):
    import analyze as a
    from midi_benchmark import stem_for,file_hash
    from midi_sync import estimate_offset,decode_audio
    root=Path(root); work=root/'benchmarks'/run
    result=json.loads((work/'result.json').read_text(encoding='utf-8')); meta=json.loads((work/'meta.json').read_text(encoding='utf-8'))
    tab=result['tab']; source=stem_for(root,tab)
    if result.get('stem_sha256') and file_hash(source)!=result['stem_sha256']: raise ValueError('STEM diverso dalla prova originale')
    pm=pretty_midi.PrettyMIDI(str(work/'tabs'/f'{tab}.mid'))
    beats,downbeats,_=a._load_rhythm_data(work if (work/'rhythm.json').exists() else root,meta); grid=None
    if beats: grid,_,_=a.build_sixteenth_timeline(beats,downbeats,int(meta.get('bpm',120)),pm.get_end_time()+2,bpm_multiplier=meta.get('bpm_multiplier',1),downbeat_shift=meta.get('downbeat_shift',0))
    diag=estimate_offset(decode_audio(source),pm,base_instrument(tab),grid,smart_cleanup=smart_cleanup,detect_slides=False)
    if a.guitar_treated_audio(meta,tab):
        diag["auto_safe"]=False;diag["confidence"]="da verificare"
        diag.setdefault("reasons",[]).append("MIDI da audio trattato; confronto con lo STEM originale.")
    return diag
