"""Experimental audio-only Lead/Rhythm separation. No mutation of source audio/MIDI.
Lead is the model prediction, Rhythm is the mixture-consistent residual.
The model architecture is reused from the installed audio-separator package.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import urllib.request

import numpy as np
import soundfile as sf

KEYS = ('guitar_ai_lead', 'guitar_ai_rhythm')
MODEL = 'model_mel_band_roformer_ep_72_sdr_3.2232.ckpt'
MODEL_SHA = 'b3c47bca33609ca1ba0bb2d2076410bfd1eb941b051b72afc1f3e24d12b17eef'
MODEL_URL = ('https://huggingface.co/dshdaaf/separation-models/resolve/main/GUITAR/'
             'GUITAR-Mel-Roformer_lead_rhythm_by_Dry_Paint_Dealer_Undr/' + MODEL)
# Architecture from the paired published YAML; no training-only settings.
MODEL_ARGS = dict(dim=384, depth=4, stereo=True, num_stems=1,
    time_transformer_depth=1, freq_transformer_depth=1, num_bands=60,
    dim_head=64, heads=8, attn_dropout=0., ff_dropout=0., flash_attn=False,
    dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048,
    stft_hop_length=441, stft_win_length=2048, stft_normalized=False,
    mask_estimator_depth=2, multi_stft_resolution_loss_weight=2.,
    multi_stft_resolutions_window_sizes=(4096,2048,1024,512,256),
    multi_stft_hop_size=147, multi_stft_normalized=False,
    mlp_expansion_factor=2, use_torch_checkpoint=False, skip_connection=False)
REVISION = 1


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def get_weights(model_dir):
    model_dir=Path(model_dir); model_dir.mkdir(parents=True,exist_ok=True)
    p=model_dir/MODEL
    if p.is_file():
        if digest(p)==MODEL_SHA: return p
        raise RuntimeError(f'Checkpoint RoFormer non valido: elimina {p} e riprova.')
    # Download only the verified checkpoint, never executable code.
    for stale in model_dir.glob(".guitar-model-*.part"):
        stale.unlink(missing_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.guitar-model-',suffix='.part',dir=model_dir)
    os.close(fd)
    try:
        req=urllib.request.Request(MODEL_URL,headers={'User-Agent':'StemTabStudio/3.11.7'})
        with urllib.request.urlopen(req,timeout=60) as r, open(tmp,'wb') as f:
            shutil.copyfileobj(r,f,1024*1024)
        if digest(tmp)!=MODEL_SHA: raise RuntimeError('SHA256 checkpoint RoFormer non corrispondente.')
        os.replace(tmp,p)
        return p
    finally: Path(tmp).unlink(missing_ok=True)


def model_class_and_args():
    import inspect
    try:
        from audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer import MelBandRoformer
    except ImportError as exc:
        raise RuntimeError('audio-separator installato non espone MelBandRoformer. Non modificare la .venv: invia il messaggio di errore.') from exc
    args=dict(MODEL_ARGS)
    params=inspect.signature(MelBandRoformer).parameters
    # These are inference-only optional switches. Never drop architecture-defining arguments.
    for key in ('use_torch_checkpoint','skip_connection'):
        if key not in params and not args[key]: args.pop(key)
    if 'match_input_audio_length' in params: args['match_input_audio_length']=True
    # Older implementations may not expose the factor at all; the strict
    # checkpoint compatibility check below handles only the known 4x/2x case.
    if 'mlp_expansion_factor' not in params:
        args.pop('mlp_expansion_factor')
    return MelBandRoformer,args


def load_model(weights,device,model_spec=None):
    import torch
    cls,args=model_spec or model_class_and_args()
    from guitar_roformer_compat import match_mask_width
    state=torch.load(str(weights),map_location='cpu',weights_only=True)
    if isinstance(state,dict) and 'state_dict' in state: state=state['state_dict']
    if not isinstance(state,dict):
        raise RuntimeError('RoFormer: checkpoint senza state_dict valido.')
    model=cls(**args)
    repaired=match_mask_width(model,state,torch.nn,dim=MODEL_ARGS['dim'],
        expansion=MODEL_ARGS['mlp_expansion_factor'],bands=MODEL_ARGS['num_bands'],
        stems=MODEL_ARGS['num_stems'])
    model.load_state_dict(state,strict=True)
    del state
    model._stemtab_mask_layers_rebuilt=repaired
    return model.eval().to(device)


def overlap_predict(audio, predict, chunk=132300):
    """Stereo [frames,2], 50% overlap, taper only overlapping boundaries."""
    audio=np.asarray(audio,dtype=np.float32)
    if audio.ndim!=2 or audio.shape[1]!=2 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Input stereo non valido.')
    hop=chunk//2; n=len(audio)
    out=np.zeros_like(audio); counts=np.zeros(n,np.float32)
    ramp=np.linspace(0,1,hop,endpoint=False,dtype=np.float32)
    for start in range(0,n,hop):
        length=min(chunk,n-start)
        block=audio[start:start+length]
        if length<chunk: block=np.pad(block,((0,chunk-length),(0,0)))
        result=np.asarray(predict(block),dtype=np.float32)
        if result.shape!=block.shape or not np.isfinite(result).all(): raise ValueError('Output RoFormer non valido.')
        w=np.ones(chunk,np.float32)
        if start: w[:hop]=ramp
        if start+chunk<n: w[-hop:]=1-ramp
        w=w[:length]
        out[start:start+length]+=result[:length]*w[:,None]; counts[start:start+length]+=w
        if start+chunk>=n: break
    if np.any(counts<=0): raise ValueError('Copertura temporale RoFormer incompleta.')
    return out/counts[:,None]


def run_worker(wav,output,model_dir):
    import torch
    data,sr=sf.read(str(wav),dtype='float32',always_2d=True)
    if sr!=44100 or data.shape[1]!=2: raise ValueError('Il worker richiede WAV stereo 44,1 kHz.')
    # No automatic CPU fallback: this would be unexpectedly slow on the target machine.
    if not torch.cuda.is_available(): raise RuntimeError('CUDA non disponibile per RoFormer Guitar.')
    model_spec=model_class_and_args()
    weights=get_weights(model_dir); device='cuda'
    model=load_model(weights,device,model_spec)
    max_shortfall=0; max_excess=0
    def predict(block):
        nonlocal max_shortfall,max_excess
        with torch.inference_mode():
            x=torch.from_numpy(np.ascontiguousarray(block.T)).unsqueeze(0).to(device)
            y=model(x)
            if y.ndim==4 and y.shape[1]==1: y=y[:,0]
            if y.ndim!=3 or y.shape[:2]!=(1,2): raise ValueError(f'Forma output inattesa: {tuple(y.shape)}')
            y=y[0].detach().float().cpu().numpy().T
            if abs(len(y)-len(block))>441: raise ValueError('Durata del blocco predetto non valida.')
            max_shortfall=max(max_shortfall,len(block)-len(y))
            max_excess=max(max_excess,len(y)-len(block))
            return np.pad(y,((0,max(0,len(block)-len(y))),(0,0)))[:len(block)]
    torch.cuda.reset_peak_memory_stats()
    attempts=[]
    for chunk in (132300,88200,66150):
        attempts.append(chunk)
        max_shortfall=0; max_excess=0
        try:
            lead=overlap_predict(data,predict,chunk)
            break
        except torch.cuda.OutOfMemoryError:
            if chunk==66150: raise
        import gc
        gc.collect(); torch.cuda.empty_cache()
    rhythm=data-lead
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    for key,part in zip(KEYS,(lead,rhythm)):
        sf.write(str(output/(key+'.wav')),part,sr,subtype='FLOAT')
    (output/'worker.json').write_text(json.dumps({'chunk_samples':chunk,'chunk_attempts':attempts,'oom_retries':len(attempts)-1,'max_output_shortfall_samples':max_shortfall,'max_output_excess_samples':max_excess,'device':device,'peak_vram_mb':round(torch.cuda.max_memory_allocated()/1024**2,1),'mask_layers_rebuilt':model._stemtab_mask_layers_rebuilt}),encoding='utf-8')


def source_for(root):
    root=Path(root)
    for folder,suffix in (('original_stems','.wav'),('stems','.mp3')):
        p=root/folder/('guitar'+suffix)
        if p.is_file(): return p
    raise ValueError('STEM chitarra Standard non disponibile.')


def ready(root,meta):
    info=meta.get('guitar_ai') or {}; root=Path(root)
    return (info.get('revision')==REVISION and info.get('model_sha256')==MODEL_SHA and
        all((root/'processed_stems'/(k+'.wav')).is_file() and (root/'stems'/(k+'.mp3')).is_file() for k in KEYS))


def validate_pair(wav,output):
    source,sr=sf.read(str(wav),dtype='float32',always_2d=True)
    parts=[]; stats={}
    for key in KEYS:
        d,r=sf.read(str(Path(output)/(key+'.wav')),dtype='float32',always_2d=True)
        if r!=sr or d.shape!=source.shape or not np.isfinite(d).all(): raise ValueError('STEM RoFormer: durata, canali o valori non validi.')
        parts.append(d)
        rms=float(np.sqrt(np.mean(d.astype(np.float64)**2)))
        stats[key]={'rms_dbfs':round(20*np.log10(max(rms,1e-12)),2),'peak':float(np.max(np.abs(d))),'duration_sec':len(d)/sr}
    error=float(np.max(np.abs(source-parts[0]-parts[1])))
    if error>2e-5: raise ValueError('Ricostruzione Lead + Rhythm non coerente con input.')
    if max(s['peak'] for s in stats.values())>4: raise ValueError('Livello anomalo negli STEM RoFormer.')
    return stats,error


def separate_saved(root, meta, report, cancel_event=None):
    """Run isolated process in the existing venv. Commit new files only after both validate."""
    import analyze as a
    root=Path(root); source=source_for(root); sha=digest(source)
    if ready(root,meta):
        if meta['guitar_ai'].get('source_sha256')==sha:
            report(95,'STEM RoFormer già disponibili: riuso senza inferenza.'); return meta['guitar_ai']
        raise ValueError('Lo STEM originale è cambiato: crea una nuova versione del brano per preservare le prove AI.')
    if any((root/'tabs'/(k+'.mid')).exists() for k in KEYS):
        raise ValueError('STEM AI mancanti ma MIDI presenti: conserva la versione e ripristina gli STEM prima di riprovare.')
    started=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='.guitar-ai-',dir=root) as td:
        work=Path(td); inp=work/'input.wav'; out=work/'output'
        report(10,'Preparazione dello STEM chitarra originale (44,1 kHz stereo)...')
        a._run_cancellable(['ffmpeg','-y','-loglevel','error','-i',str(source),'-ar','44100','-ac','2','-c:a','pcm_f32le',str(inp)],cancel_event=cancel_event).check_returncode()
        if a.inspect_audio(inp).rms_db < -65: raise ValueError('STEM chitarra silenzioso.')
        report(20,'Mel-Band RoFormer: download checkpoint se necessario (~337 MB), poi inferenza CUDA FP32...')
        import gc, torch
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        res=a._run_cancellable([sys.executable,str(Path(__file__).resolve()),'--worker',str(inp),str(out),str(a.MODELS_DIR/'guitar_roformer')],cancel_event=cancel_event)
        if res.returncode: raise RuntimeError('RoFormer Guitar: '+(res.stderr or res.stdout or 'errore sconosciuto')[-3500:])
        a._check_cancel(cancel_event)
        report(85,'Controllo durata e ricostruzione Lead + Rhythm...')
        stats,error=validate_pair(inp,out)
        if digest(source)!=sha: raise ValueError('STEM originale modificato durante la separazione.')
        # WAV float remains lossless. Apply common attenuation ONLY to MP3 audition if necessary.
        peak=max(s['peak'] for s in stats.values()); gain=min(1.,.98/max(peak,1e-9))
        for key in KEYS:
            a._run_cancellable(['ffmpeg','-y','-loglevel','error','-i',str(out/(key+'.wav')),'-af',f'volume={gain:.9f}','-codec:a','libmp3lame','-b:a','192k',str(out/(key+'.mp3'))],cancel_event=cancel_event).check_returncode()
        a._check_cancel(cancel_event)
        worker=json.loads((out/'worker.json').read_text(encoding='utf-8'))
        published=[]
        try:
            for key in KEYS:
                for folder,ext in [('processed_stems','.wav'),('stems','.mp3')]:
                    dest=root/folder/(key+ext)
                    # No overwriting of an existing experimental output.
                    if dest.exists(): raise ValueError('Output AI già presente senza metadati validi; conserva i file e crea una nuova versione.')
                    a.atomic_copy(out/(key+ext),dest); published.append(dest)
        except Exception:
            for p in published: p.unlink(missing_ok=True)
            raise
    return dict(revision=REVISION,model='Mel-Band RoFormer Lead/Rhythm (listra92)',model_sha256=MODEL_SHA,
        source_sha256=sha,source=str(source.relative_to(root)),stems=list(KEYS),stats=stats,
        max_reconstruction_error=error,mp3_gain=gain,total_sec=round(time.perf_counter()-started,2),**worker)


def split_song(root,report,cancel_event=None):
    root=Path(root); path=root/'meta.json'; meta=json.loads(path.read_text(encoding='utf-8'))
    if not any(k=='guitar' or k.startswith('guitar_') for k in meta.get('stems',[])):
        raise ValueError('Chitarra non esportata nel mixer: potrebbe essere inclusa nella Base. Usa un brano con STEM chitarra disponibile.')
    info=separate_saved(root,meta,report,cancel_event)
    meta=json.loads(path.read_text(encoding='utf-8'))
    meta['guitar_ai']=info
    integrity=meta.setdefault('audio_integrity',{})
    integrity.update(info['stats'])
    integrity.setdefault('guitar',{'duration_sec':info['stats'][KEYS[0]]['duration_sec']})
    temp=path.with_suffix('.guitar-ai.tmp')
    temp.write_text(json.dumps(meta,indent=2),encoding='utf-8'); os.replace(temp,path)
    return meta

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--worker',nargs=3,required=True)
    args=parser.parse_args(); run_worker(*args.worker)
