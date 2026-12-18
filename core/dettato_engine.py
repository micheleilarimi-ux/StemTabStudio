"""Dettato adapter: explicit routing, local weights and safe MIDI publication."""
import os
import json
import shutil
import tempfile
from pathlib import Path
import pretty_midi

ROOT=Path(__file__).resolve().parent.parent
REPOS=('dettato','dettato-evidence','dettato-grouper','dettato-drums')
MONO=('bass','trumpet','sax')
PROGRAMS={'bass':33,'guitar':27,'piano':0,'trumpet':56,'sax':65}


def resolve_engine(mode, instrument):
    if mode not in ('hybrid_pro','dettato','fcpe_onset','muscriptor_large','muscriptor_medium','commercial_auto','yourmt3','basic_pitch','pyin_onset'):
        raise ValueError('Motore di trascrizione sconosciuto.')
    if mode=='hybrid_pro': return 'fcpe_onset' if instrument in MONO else 'dettato'
    if mode in ('fcpe_onset','pyin_onset') and instrument not in MONO:
        raise ValueError('FCPE/pYIN sono monofonici: usa Ibrido Pro o Dettato per chitarra/piano.')
    return mode


def python_path():
    override=os.environ.get('STEMTAB_DETTATO_PYTHON')
    if override: return Path(override)
    return ROOT/'.venv_dettato'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')


def weights_path():
    return Path(os.environ.get('DETTATO_WEIGHTS') or ROOT/'models'/'dettato_weights')


def ready():
    w=weights_path()
    return python_path().is_file() and all((w/r/f).is_file() for r in REPOS for f in ('config.json','model.safetensors'))


def select_tracks(pm, instrument):
    """Dedicated stems: retain pitched tracks regardless of guessed GM label.
    Shared winds/other stem: select only matching GM programs, not arbitrary notes.
    The unmodified model output is retained separately for inspection.
    """
    tracks=[i for i in pm.instruments if not i.is_drum and i.notes]
    if instrument=='trumpet': tracks=[i for i in tracks if i.program in (56,59)]
    elif instrument=='sax': tracks=[i for i in tracks if 64<=i.program<=67]
    if not tracks: raise ValueError('Dettato: nessuna traccia melodica compatibile con '+instrument+'. MIDI precedente conservato.')
    pm.instruments=tracks
    if instrument in ('bass','guitar','piano'):
        for i in tracks:
            # retain genuine guitar timbre classification, otherwise normalize to known stem
            if instrument!='guitar' or not 24<=i.program<=31:
                i.program=PROGRAMS[instrument]
    return pm


def artifact_paths(out):
    out=Path(out); folder=out.parent/'dettato_raw'
    return folder/(out.stem+'.mid'), folder/(out.stem+'.stats.json')


def transcribe(wav_path, out_midi_path, instrument, cancel_event=None, device=None):
    import analyze as a
    device=device or os.environ.get('STEMTAB_DETTATO_DEVICE','cuda').lower()
    if device not in ('cuda','cpu'): raise ValueError('STEMTAB_DETTATO_DEVICE deve essere cuda o cpu.')
    if not ready():
        raise RuntimeError('Dettato non installato o checkpoint incompleti: esegui INSTALLA_DETTATO.bat nella cartella principale.')
    out=Path(out_midi_path)
    env=os.environ.copy(); env['DETTATO_WEIGHTS']=str(weights_path().resolve()); env['HF_HUB_OFFLINE']='1'
    a._check_cancel(cancel_event)
    # Free unused allocator blocks; worker exits after each stem so model VRAM is released.
    if a.torch.cuda.is_available(): a.torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(prefix='dettato_') as td:
        raw=Path(td)/'raw.mid'
        cmd=[str(python_path().resolve()),str(Path(__file__).with_name('dettato_worker.py').resolve()),str(Path(wav_path).resolve()),str(raw),'--device',device]
        res=a._run_cancellable(cmd,cancel_event=cancel_event,env=env)
        if res.returncode or not raw.is_file():
            raise RuntimeError('Dettato: '+(res.stderr or res.stdout or 'output MIDI mancante')[-1800:])
        pm=select_tracks(pretty_midi.PrettyMIDI(str(raw)),instrument)
        a._check_cancel(cancel_event)
        selected=Path(td)/'selected.mid'; pm.write(str(selected))
        stats=json.loads(Path(str(raw)+'.json').read_text(encoding='utf-8'))
        # Atomic replacement of each file only after validated output.
        raw_dst,stats_dst=artifact_paths(out); raw_dst.parent.mkdir(exist_ok=True)
        for src,dst in [(raw,raw_dst),(Path(str(raw)+'.json'),stats_dst),(selected,out)]:
            tmp=dst.with_name(dst.name+'.tmp'); shutil.copy2(src,tmp); os.replace(tmp,dst)
        return pm, 'Dettato 2.0.1 '+stats['device'].upper()
