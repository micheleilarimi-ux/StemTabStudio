"""One-time model download; subsequent inference uses local paths only."""
from pathlib import Path
from huggingface_hub import snapshot_download
from dettato import Dettato
import os
root=Path(__file__).resolve().parent.parent/'models'/'dettato_weights'
for name in ('dettato','dettato-evidence','dettato-grouper','dettato-drums'):
    print('Download',name,flush=True)
    snapshot_download(repo_id='kobimusic/'+name,local_dir=str(root/name),allow_patterns=['config.json','model.safetensors'])
    for fname in ('config.json','model.safetensors'):
        if not (root/name/fname).is_file(): raise RuntimeError(f'Checkpoint incompleto: {name}/{fname}')
os.environ['DETTATO_WEIGHTS']=str(root)
os.environ['HF_HUB_OFFLINE']='1'
# Smoke-load the actual four checkpoints on CUDA before declaring success.
model=Dettato.from_pretrained('cuda')
print('Caricamento checkpoint locale riuscito.',flush=True)
# Verify inference, not just imports/model load. Synthetic sound only; no user audio.
import tempfile
import numpy as np
import soundfile as sf
import pretty_midi
with tempfile.TemporaryDirectory(prefix='dettato_install_check_') as td:
    path=Path(td)/'test.wav'; mid=Path(td)/'test.mid'
    sr=44100; t=np.arange(sr*8,dtype=np.float32)/sr
    # Stable notes, simple alternating harmonic tone with quiet onset/offset.
    signal=.1*np.sin(2*np.pi*220*t)*np.minimum(1,t*20)*np.minimum(1,(8-t)*20)
    sf.write(path,signal,sr)
    model.transcribe(str(path)).save_midi(str(mid))
    pretty_midi.PrettyMIDI(str(mid))
print('Inferenza di prova CUDA riuscita.',flush=True)
