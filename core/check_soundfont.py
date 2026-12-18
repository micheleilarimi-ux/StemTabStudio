from soundfont_player import configuration, render
import io, soundfile as sf
import numpy as np
cfg=configuration()
if not cfg: raise SystemExit('FluidSynth o SoundFont non trovato')
audio,sr=sf.read(io.BytesIO(render(cfg,None,[(0.,.5,40,90)],'bass')))
assert sr==44100 and np.max(np.abs(audio))>.01
print('FluidSynth: render audio verificato')
