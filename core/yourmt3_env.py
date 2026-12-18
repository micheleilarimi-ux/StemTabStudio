"""Isolate YourMT3 from the main application Python environment."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent

def python_path():
    return ROOT/'.venv_yourmt3'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')

def ready():
    return python_path().is_file() and (python_path().parent.parent/'stemtab_ready.txt').is_file()

def environment(models_dir):
    env=os.environ.copy()
    for key in ('PYTHONHOME','PYTHONPATH','VIRTUAL_ENV','__PYVENV_LAUNCHER__'):
        env.pop(key,None)
    env['PYTHONNOUSERSITE']='1'
    env['PATH']=str(python_path().parent)+os.pathsep+env.get('PATH','')
    env['MT3_CHECKPOINT_DIR']=str((Path(models_dir)/'mt3').resolve())
    return env
