"""Read-only snapshots of the earliest available transcription per instrument."""
import json, shutil, tempfile, uuid, threading, hashlib
from pathlib import Path
from datetime import datetime, timezone
_LOCK=threading.RLock()

def preserve_first(song_dir, meta=None, history=False):
    root=Path(song_dir)
    with _LOCK:
        if meta is None:
            meta=json.loads((root/'meta.json').read_text(encoding='utf-8'))
        parent=root/'benchmarks'; parent.mkdir(exist_ok=True)
        for tab in meta.get('tabs',[]):
            if not isinstance(tab,str) or not tab.replace('_','').isalnum(): continue
            src=root/'tabs'; midi=src/(tab+'.mid')
            if not midi.is_file(): continue
            engines=meta.get('transcriber_by_tab') or {}
            engine=engines.get(tab) or (engines.get('guitar') if tab.startswith('guitar_') else None) or (meta.get('engines') or {}).get('transcriber') or 'Motore non registrato'
            if history:
                digest=hashlib.sha256(midi.read_bytes()).hexdigest()
                first=parent/uuid.uuid5(uuid.NAMESPACE_URL,'stemtab-first:'+tab).hex
                if (first/'tabs'/midi.name).is_file() and (first/'tabs'/midi.name).read_bytes()==midi.read_bytes(): continue
                run=uuid.uuid5(uuid.NAMESPACE_URL,'stemtab-history:'+tab+':'+engine+':'+digest).hex
            else: run=uuid.uuid5(uuid.NAMESPACE_URL,'stemtab-first:'+tab).hex
            dest=parent/run
            if dest.exists(): continue
            with tempfile.TemporaryDirectory(dir=parent,prefix='.first-') as td:
                stage=Path(td)/'snapshot'; tabs=stage/'tabs'; tabs.mkdir(parents=True)
                for ext in ('.mid','.musicxml','.sync.json','.atex','.txt','.guitar_guard.json'):
                    p=src/(tab+ext)
                    if p.is_file(): shutil.copy2(p,tabs/p.name)
                raw=src/'dettato_raw'/(tab+'.mid')
                if raw.is_file():
                    (tabs/'dettato_raw').mkdir(); shutil.copy2(raw,tabs/'dettato_raw'/raw.name)
                saved=dict(meta,tabs=[tab])
                result=dict(id=run,tab=tab,actual_engine=engine,requested_engine='storico' if history else 'prima disponibile',kind='history' if history else 'first',created=datetime.now(timezone.utc).isoformat(),inference_sec=None,total_sec=None,stem_sha256='',profile_sha256='',applied_offset_ms=(meta.get('midi_offsets_ms') or {}).get(tab,0),has_score=(tabs/(tab+'.musicxml')).is_file() and (tabs/(tab+'.sync.json')).is_file(),has_raw=(tabs/'dettato_raw'/(tab+'.mid')).is_file())
                if tab.startswith('guitar'):
                    from guitar_cleanup import load
                    result['guitar_silence_guard']=load(midi)
                (stage/'meta.json').write_text(json.dumps(saved),encoding='utf-8'); (stage/'result.json').write_text(json.dumps(result),encoding='utf-8')
                if (root/'rhythm.json').is_file(): shutil.copy2(root/'rhythm.json',stage/'rhythm.json')
                stage.rename(dest)


def preserve_history(song_dir,meta=None):
    return preserve_first(song_dir,meta,history=True)
