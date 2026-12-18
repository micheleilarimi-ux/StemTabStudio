"""Offline FluidSynth rendering. No changes to the transcription environment."""
import os, shutil, subprocess, tempfile, ctypes, ctypes.util
from pathlib import Path
import numpy as np
import soundfile as sf
import pretty_midi
ROOT=Path(__file__).resolve().parent.parent
PROGRAMS={'bass':33,'guitar':27,'piano':0,'trumpet':56,'sax':65,
          'guitar_clean':27,'guitar_distorted':30,'guitar_acoustic':25}


def preview_program(tab, midi_path=None):
    """Use a source GM program compatible with the split guitar label.
    Full guitar and all other instruments retain their existing render timbre.
    """
    allowed={'guitar_clean':{26,27,28},'guitar_distorted':{29,30,31},'guitar_acoustic':{24,25}}
    if tab in allowed and midi_path is not None:
        try:
            pm=pretty_midi.PrettyMIDI(str(midi_path))
            tracks=[i for i in pm.instruments if not i.is_drum and i.program in allowed[tab] and i.notes]
            if tracks: return int(max(tracks,key=lambda i:len(i.notes)).program)
        except (OSError,ValueError,EOFError): pass
    return PROGRAMS.get(tab,0)

def configuration():
    font=Path(os.environ.get('STEMTAB_SOUNDFONT',str(ROOT/'models'/'soundfonts'/'GeneralMIDI.sf2')))
    if not font.is_file() and os.name!='nt' and not os.environ.get('STEMTAB_SOUNDFONT'):
        font=Path('/usr/share/sounds/sf2/default-GM.sf2')
    exe=os.environ.get('STEMTAB_FLUIDSYNTH') or next((str(p) for p in (ROOT/'tools'/'fluidsynth').rglob('fluidsynth.exe')),None) or shutil.which('fluidsynth')
    lib=ctypes.util.find_library('fluidsynth') if os.name!='nt' and not exe else None
    if font.is_file() and (exe or lib): return font,exe,lib
    return None

def _native_render(lib, font, midi, wav):
    """Use the same FluidSynth file renderer on Linux when the CLI is absent."""
    d=ctypes.CDLL(lib); ptr=ctypes.c_void_p; char=ctypes.c_char_p; integer=ctypes.c_int
    signatures={'new_fluid_settings':([],ptr),'fluid_settings_setnum':([ptr,char,ctypes.c_double],integer),'fluid_settings_setstr':([ptr,char,char],integer),'fluid_settings_setint':([ptr,char,integer],integer),'new_fluid_synth':([ptr],ptr),'fluid_synth_sfload':([ptr,char,integer],integer),'new_fluid_player':([ptr],ptr),'fluid_player_add':([ptr,char],integer),'fluid_player_play':([ptr],integer),'fluid_player_get_status':([ptr],integer),'new_fluid_file_renderer':([ptr],ptr),'fluid_file_renderer_process_block':([ptr],integer),'delete_fluid_file_renderer':([ptr],None),'delete_fluid_player':([ptr],None),'delete_fluid_synth':([ptr],None),'delete_fluid_settings':([ptr],None)}
    for name,(args,result) in signatures.items():
        f=getattr(d,name); f.argtypes=args; f.restype=result
    settings=d.new_fluid_settings(); synth=player=renderer=None
    if not settings: raise RuntimeError('FluidSynth settings non disponibili')
    try:
        d.fluid_settings_setnum(settings,b'synth.sample-rate',44100)
        d.fluid_settings_setnum(settings,b'synth.gain',.8)
        d.fluid_settings_setint(settings,b'synth.reverb.active',0); d.fluid_settings_setint(settings,b'synth.chorus.active',0)
        d.fluid_settings_setstr(settings,b'player.timing-source',b'sample')
        d.fluid_settings_setstr(settings,b'audio.file.name',os.fsencode(wav)); d.fluid_settings_setstr(settings,b'audio.file.type',b'wav')
        synth=d.new_fluid_synth(settings)
        if not synth or d.fluid_synth_sfload(synth,os.fsencode(font),1)<0: raise RuntimeError('SoundFont non caricabile')
        player=d.new_fluid_player(synth)
        if not player or d.fluid_player_add(player,os.fsencode(midi))!=0 or d.fluid_player_play(player)!=0: raise RuntimeError('MIDI non caricabile')
        renderer=d.new_fluid_file_renderer(synth)
        if not renderer: raise RuntimeError('Renderer non disponibile')
        blocks=0
        while d.fluid_player_get_status(player)==1:
            if d.fluid_file_renderer_process_block(renderer)!=0: raise RuntimeError('Errore render FluidSynth')
            blocks+=1
            if blocks>1300000: raise RuntimeError('Render troppo lungo')
    finally:
        if renderer: d.delete_fluid_file_renderer(renderer)
        if player: d.delete_fluid_player(player)
        if synth: d.delete_fluid_synth(synth)
        d.delete_fluid_settings(settings)

def render(config, original_path, notes, instrument, program=None):
    font,exe,lib=config
    with tempfile.TemporaryDirectory(prefix='stemtab_sf_') as td:
        midi=Path(td)/'source.mid'; wav=Path(td)/'render.wav'
        if original_path is not None:
            shutil.copyfile(original_path,midi) # exact exported file, including channels/controllers
        else:
            pm=pretty_midi.PrettyMIDI(); track=pretty_midi.Instrument(PROGRAMS.get(instrument,0) if program is None else int(program))
            for start,end,pitch,vel in notes:
                if end>start>=0 and 0<=pitch<=127: track.notes.append(pretty_midi.Note(max(1,min(127,vel)),pitch,start,end))
            pm.instruments.append(track); pm.write(str(midi))
        if exe:
            cmd=[exe,'-ni','-F',str(wav),'-r','44100','-g','0.8','-R','0','-C','0','-o','player.timing-source=sample',str(font),str(midi)]
            res=subprocess.run(cmd,capture_output=True,timeout=240,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if res.returncode or not wav.is_file(): raise RuntimeError('FluidSynth: '+res.stderr.decode(errors='replace')[-600:])
        else: _native_render(lib,font,midi,wav)
        audio,sr=sf.read(wav,dtype='float32',always_2d=True)
        peak=float(np.max(np.abs(audio))) if len(audio) else 0
        if peak<1e-7: raise RuntimeError('FluidSynth ha generato audio silenzioso')
        audio*=min(12,.86/peak)
        import io
        out=io.BytesIO(); sf.write(out,audio,sr,format='WAV',subtype='PCM_16'); return out.getvalue()
