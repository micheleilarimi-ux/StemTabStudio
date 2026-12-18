"""Installation smoke test: real CUDA inference before declaring ready."""
import subprocess
import sys
import tempfile
from pathlib import Path
from importlib.metadata import version
import numpy as np
import soundfile as sf
import torch
import transformers
from mt3_infer import download_model
from yourmt3_env import python_path

assert Path(sys.prefix).resolve() == python_path().parent.parent.resolve(), 'Ambiente YourMT3 errato'
assert torch.cuda.is_available(), 'CUDA non disponibile'
assert transformers.utils.is_torch_available(), 'Transformers non riconosce PyTorch'
print('Torch:', torch.__version__, 'Transformers:', transformers.__version__, 'mt3-infer:', version('mt3-infer'), flush=True)
print('GPU:', torch.cuda.get_device_name(0), flush=True)
print('CUDA:', torch.ones(1,device='cuda').item(), flush=True)
print('Checkpoint:', download_model('yourmt3'), flush=True)
# A short synthetic pitched signal; only verifies execution, not musical accuracy.
t=np.arange(32000,dtype=np.float32)/16000
with tempfile.TemporaryDirectory() as td:
    dest=Path(td)/'test.mid'
    wav=Path(td)/'test.wav'
    sf.write(str(wav),0.2*np.sin(2*np.pi*110*t),16000)
    subprocess.run([sys.executable,'-c','from mt3_infer.cli import main; raise SystemExit(main())','transcribe',str(wav),'-o',str(dest),'--model','yourmt3','--device','cuda'],check=True)
    assert dest.stat().st_size>0
(python_path().parent.parent/'stemtab_ready.txt').write_text('CUDA smoke test OK\n',encoding='utf-8')
print('YourMT3+ CUDA OK',flush=True)
