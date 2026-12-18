"""Isolated Dettato 2.0.1 inference process. No changes to the main Python environment."""
import argparse
import json
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('audio'); p.add_argument('output'); p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args()
    import torch
    from dettato import Dettato
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA non disponibile in .venv_dettato: controlla driver e installazione.')
    if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model=Dettato.from_pretrained(args.device)
    if args.device=='cuda': torch.cuda.synchronize()
    loaded=time.perf_counter()
    result=model.transcribe(args.audio)
    if args.device=='cuda': torch.cuda.synchronize()
    result.save_midi(args.output)
    stats={'device':args.device,'load_sec':round(loaded-start,3),'inference_sec':round(time.perf_counter()-loaded,3),'peak_vram_mb':round(torch.cuda.max_memory_allocated()/1048576,1) if args.device=='cuda' else None}
    Path(args.output+'.json').write_text(json.dumps(stats),encoding='utf-8')

if __name__=='__main__': main()
