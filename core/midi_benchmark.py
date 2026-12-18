"""Independent, repeatable transcription trials on a saved stem; no active MIDI replacement."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone

import pretty_midi
import analyze as a
from midi_player import base_instrument, note_events
from midi_sync import estimate_offset, decode_audio
from smart_music import distinct_notes

ENGINES=('muscriptor_large','muscriptor_medium','fcpe_onset','yourmt3','dettato','hybrid_pro','pyin_onset')
TABS=('bass','guitar','guitar_lead','guitar_rhythm','guitar_left','guitar_right','guitar_ai_lead','guitar_ai_rhythm','piano','trumpet','sax')


def stem_for(song_dir, tab):
    if tab not in TABS and tab not in ("guitar_clean","guitar_distorted","guitar_acoustic"): raise ValueError('Seleziona uno stem direttamente trascrivibile.')
    key='other' if tab in ('trumpet','sax') else ('guitar' if tab in ('guitar_clean','guitar_distorted','guitar_acoustic') else tab)
    for folder,suffix in [('processed_stems','.wav'),('original_stems','.wav'),('stems','.mp3')]:
        path=Path(song_dir)/folder/(key+suffix)
        if path.is_file(): return path
    raise ValueError('Stem di riferimento non disponibile.')


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def list_runs(song_dir):
    runs=[]
    for p in (Path(song_dir)/'benchmarks').glob('*/result.json'):
        try:
            data=json.loads(p.read_text(encoding='utf-8'))
            if data.get('id')==p.parent.name:
                data['settings']={k:v for k,v in json.loads((p.parent/'meta.json').read_text(encoding='utf-8')).items() if k in ('cleanup_options','tunings','bpm','bpm_multiplier','downbeat_shift','midi_offsets_ms')}; runs.append(data)
        except (OSError,ValueError): pass
    return sorted(runs,key=lambda r:r.get('created',''),reverse=True)


def run_trial(song_dir, tab, engine, progress=lambda p,m:None, cancel_event=None):
    song_dir=Path(song_dir)
    if engine not in ENGINES: raise ValueError('Motore non supportato.')
    source=stem_for(song_dir,tab); base=base_instrument(tab)
    if engine in ('fcpe_onset','pyin_onset') and base in ('guitar','piano'):
        raise ValueError('FCPE monofonico non è adatto a questo confronto polifonico.')
    if engine=='yourmt3' and base not in ('bass','guitar','piano'):
        raise ValueError('Usa YourMT3+ per basso, chitarra o piano in questo benchmark.')
    meta=json.loads((song_dir/'meta.json').read_text(encoding='utf-8'))
    beats,downbeats,sections=a._load_rhythm_data(song_dir,meta)
    bpm=int(meta.get('bpm',120)); mult=float(meta.get('bpm_multiplier') or 1); shift=int(meta.get('downbeat_shift') or 0)
    tunings=meta.get('tunings') or {}; preset=tunings.get(base)
    opts=a._resolve_cleanup_options(meta.get('cleanup_options') or {},smart_cleanup=True)
    profile=dict(bpm=bpm,bpm_multiplier=mult,downbeat_shift=shift,tunings=tunings,cleanup_options=opts,beats=beats,downbeats=downbeats)
    profile_sha=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()
    run_id=uuid.uuid4().hex; start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='stemtab_benchmark_') as td:
        work=Path(td); tabs=work/'tabs'; tabs.mkdir(); wav=work/'input.wav'
        progress(8,'Preparazione dello stesso STEM, senza trattamenti aggiuntivi...')
        sha=file_hash(source)
        if source.suffix.lower()=='.wav': shutil.copy2(source,wav)
        else: a._run_cancellable(['ffmpeg','-y','-loglevel','error','-i',str(source),str(wav)],cancel_event=cancel_event).check_returncode()
        if file_hash(source)!=sha: raise ValueError('STEM modificato durante la preparazione; ripeti il benchmark.')
        a._check_cancel(cancel_event)
        if a.inspect_audio(wav).rms_db < -65: raise ValueError('Stem silenzioso.')
        midi_path=tabs/f'{tab}.mid'; progress(20,'Inferenza '+engine+' (cronometro attivo)...')
        tic=time.perf_counter()
        if engine.startswith('muscriptor_'):
            token=(a.load_config().get('hf_token') or os.environ.get('HF_TOKEN') or '').strip()
            if not token: raise ValueError('Token HF necessario per MuScriptor.')
            pm,actual=a.transcribe_with_muscriptor(wav,midi_path,base,engine.split('_')[-1],token,cancel_event=cancel_event)
        elif engine in ('dettato','hybrid_pro','fcpe_onset','pyin_onset'):
            pm,actual=a.transcribe_commercial_dispatch(wav,midi_path,base,preset,engine,cancel_event=cancel_event)
        else:
            pm,actual=a.transcribe_with_yourmt3(wav,midi_path,base,cancel_event=cancel_event)
        if engine=='yourmt3' and base=='bass':
            rawdir=tabs/'yourmt3_raw'; rawdir.mkdir(); shutil.copy2(midi_path,rawdir/midi_path.name)
            tracks=[i for i in pm.instruments if not i.is_drum and 32<=i.program<=39 and i.notes]
            if not tracks: raise ValueError('YourMT3+ non ha identificato una traccia di basso (GM 32–39).')
            pm.instruments=tracks
            from bass_tracks import consolidate
            consolidate(pm); pm.write(str(midi_path))
        # Use the persisted MIDI, exactly as manual regeneration does.
        pm=pretty_midi.PrettyMIDI(str(midi_path))
        inference=round(time.perf_counter()-tic,3); a._check_cancel(cancel_event)
        progress(75,'Analisi acustica e generazione della tablatura di confronto...')
        grid=None
        if beats and len(beats)>=4:
            grid,_,_=a.build_sixteenth_timeline(beats,downbeats,bpm,pm.get_end_time()+2,bpm_multiplier=mult,downbeat_shift=shift)
        try: diag=estimate_offset(decode_audio(wav),pm,base,grid,smart_cleanup=True,detect_slides=False)
        except Exception as exc: diag={'auto_safe':False,'error':str(exc)}
        applied=int(diag.get('offset_ms',0)) if diag.get('auto_safe') else 0
        from guitar_debleed import TABS as DEBLEED_TABS, verify_first_attack
        debleed_sync=None
        if tab in DEBLEED_TABS:
            candidate=diag.get('offset_ms')
            if not diag.get('auto_safe') and isinstance(candidate,(int,float)) and 100<=abs(candidate)<=2000:
                debleed_sync=verify_first_attack(source,pm,int(candidate))
                if debleed_sync['confirmed']: applied=int(candidate)
        from dettato_refinement import options_for_engine
        label=a.FRIENDLY_TAB_LABELS.get(tab,tab)
        from guitar_timing import with_duration
        common=dict(tabs_dir=tabs,tab_key=tab,display_label=label,base_inst=base,midi_data=pm,bpm=bpm,beats=beats,downbeats=downbeats,title=f"{meta.get('title',song_dir.name)} — {actual}",cleanup_options=with_duration(options_for_engine(opts,actual),meta),sections=sections,bpm_multiplier=mult,downbeat_shift=shift,midi_offset_ms=applied)
        if base=='guitar':
            from guitar_cleanup import inspect_tail
            common['cleanup_options']['guitar_tail_profile']=inspect_tail(source)
            common['cleanup_options']['guitar_validation_source']=source
            if tab in DEBLEED_TABS:
                if diag.get('auto_safe') is True and diag.get('offset_ms')==applied:
                    debleed_sync={'confirmed':True,'offset_ms':applied,'method':'auto_safe'}
                else:
                    if not debleed_sync or not debleed_sync.get('confirmed'):
                        debleed_sync=verify_first_attack(source,pm,applied)
                    debleed_sync['method']='first_attack'
                common['cleanup_options']['guitar_debleed_sync_confirmed']=debleed_sync['confirmed']
        if base in ('bass','guitar'):
            a._write_tab_outputs(**common,midi_instruments=None,tuning_preset=preset or ('standard_4' if base=='bass' else 'standard_6'))
        else:
            a._write_score_outputs(**common,transpose_cfg=a.get_wind_transposition(base,preset) if base in ('trumpet','sax') else None)
        preview_meta=dict(audio_integrity=meta.get("audio_integrity",{}),sections=sections,title=meta.get("title",song_dir.name),downbeat_shift=shift,transcriber_by_tab={tab:actual},tabs=[tab],cleanup_options=opts,tunings=tunings,bpm=bpm,bpm_multiplier=mult,midi_offsets_ms={tab:applied})
        raw=sum(len(i.notes) for i in pm.instruments if not i.is_drum)
        unique,duplicates=distinct_notes(pm.instruments,enabled=True)
        result=dict(id=run_id,tab=tab,requested_engine=engine,actual_engine=actual,created=datetime.now(timezone.utc).isoformat(),stem=str(source.relative_to(song_dir)),stem_sha256=sha,profile_sha256=profile_sha,inference_sec=inference,total_sec=round(time.perf_counter()-start,3),raw_notes=raw,duplicates=duplicates,corrected_notes=len(note_events(work,tab,'corrected',preview_meta)),score_attacks=len(note_events(work,tab,'score',preview_meta)),suggested_offset_ms=diag.get('offset_ms'),applied_offset_ms=applied,confidence=diag.get('confidence','non disponibile'),auto_safe=bool(diag.get('auto_safe')),pitch_score=diag.get('pitch_score'),onset_score=diag.get('onset_score'),coverage=diag.get('coverage'),diagnostic_error=diag.get('error'),device='CUDA disponibile' if a.torch.cuda.is_available() else 'CPU',peak_vram_mb=None)
        if base=='guitar':
            from guitar_cleanup import load
            result['guitar_silence_guard']=load(midi_path)
            if tab in DEBLEED_TABS:
                result['guitar_debleed_enabled']=True
                result['notation_revision']=3117
                result['midi_sha256']=file_hash(midi_path)
                result['guitar_debleed_sync']=debleed_sync
        from tab_fidelity import report
        result["tab_fidelity"]=report(note_events(work,tab,"corrected",preview_meta),note_events(work,tab,"score",preview_meta))
        from dettato_engine import artifact_paths
        stats_path=artifact_paths(midi_path)[1]
        if stats_path.exists():
            stats=json.loads(stats_path.read_text(encoding='utf-8')); result.update(device=stats['device'],peak_vram_mb=stats['peak_vram_mb'],model_load_sec=stats['load_sec'],model_inference_sec=stats['inference_sec'])
        result["has_yourmt3_raw"]=(tabs/"yourmt3_raw"/(tab+".mid")).is_file()
        result["has_muscriptor_raw"]=(tabs/"muscriptor_raw"/(tab+".mid")).is_file()
        (work/'meta.json').write_text(json.dumps(preview_meta),encoding='utf-8')
        (work/'rhythm.json').write_text(json.dumps(dict(beats=beats,downbeats=downbeats,sections=sections)),encoding='utf-8')
        (work/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        a._check_cancel(cancel_event)
        # Publish only complete candidates, and never copy the input WAV into library.
        parent=song_dir/'benchmarks'; parent.mkdir(exist_ok=True)
        stage=parent/('.'+run_id); dest=parent/run_id
        try:
            stage.mkdir(); shutil.copytree(tabs,stage/'tabs'); shutil.copy2(work/'meta.json',stage/'meta.json'); shutil.copy2(work/'result.json',stage/'result.json'); shutil.copy2(work/'rhythm.json',stage/'rhythm.json'); a._check_cancel(cancel_event); stage.rename(dest)
        finally:
            if stage.exists(): shutil.rmtree(stage,ignore_errors=True)
        return result
