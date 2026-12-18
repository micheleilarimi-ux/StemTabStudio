from smart_music import distinct_notes
import itertools
import math
from bisect import bisect_left
from collections import Counter
from statistics import median
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import Optional

# Accordature dalla corda 1 (più acuta) alla corda N (più grave)
TUNING_PRESETS = {
    "bass": {
        "standard_4": {
            "label": "Basso 4 corde Standard (E-A-D-G)",
            "alphatex": "G2 D2 A1 E1",
            "strings": [("G", 43, "G", 0, 2), ("D", 38, "D", 0, 2), ("A", 33, "A", 0, 1), ("E", 28, "E", 0, 1)],
            "min_freq": 38.0,
            "max_freq": 420.0,
        },
        "drop_d_4": {
            "label": "Basso 4 corde Drop D (D-A-D-G)",
            "alphatex": "G2 D2 A1 D1",
            "strings": [("G", 43, "G", 0, 2), ("D", 38, "D", 0, 2), ("A", 33, "A", 0, 1), ("D", 26, "D", 0, 1)],
            "min_freq": 34.0,
            "max_freq": 420.0,
        },
        "eb_4": {
            "label": "Basso 4 corde Half-Step Down (Eb-Ab-Db-Gb)",
            "alphatex": "Gb2 Db2 Ab1 Eb1",
            "strings": [("Gb", 42, "G", -1, 2), ("Db", 37, "D", -1, 2), ("Ab", 32, "A", -1, 1), ("Eb", 27, "E", -1, 1)],
            "min_freq": 36.0,
            "max_freq": 420.0,
        },
        "standard_5": {
            "label": "Basso 5 corde Standard (B-E-A-D-G)",
            "alphatex": "G2 D2 A1 E1 B0",
            "strings": [
                ("G", 43, "G", 0, 2), ("D", 38, "D", 0, 2), ("A", 33, "A", 0, 1),
                ("E", 28, "E", 0, 1), ("B", 23, "B", 0, 0),
            ],
            "min_freq": 29.0,
            "max_freq": 420.0,
        },
    },
    "guitar": {
        "standard_6": {
            "label": "Chitarra 6 corde Standard (E-A-D-G-B-e)",
            "alphatex": "E4 B3 G3 D3 A2 E2",
            "strings": [
                ("e", 64, "E", 0, 4), ("B", 59, "B", 0, 3), ("G", 55, "G", 0, 3),
                ("D", 50, "D", 0, 3), ("A", 45, "A", 0, 2), ("E", 40, "E", 0, 2),
            ],
            "min_freq": 78.0,
            "max_freq": 1350.0,
        },
        "drop_d_6": {
            "label": "Chitarra 6 corde Drop D (D-A-D-G-B-e)",
            "alphatex": "E4 B3 G3 D3 A2 D2",
            "strings": [
                ("e", 64, "E", 0, 4), ("B", 59, "B", 0, 3), ("G", 55, "G", 0, 3),
                ("D", 50, "D", 0, 3), ("A", 45, "A", 0, 2), ("D", 38, "D", 0, 2),
            ],
            "min_freq": 70.0,
            "max_freq": 1350.0,
        },
        "eb_6": {
            "label": "Chitarra 6 corde Half-Step Down (Eb)",
            "alphatex": "Eb4 Bb3 Gb3 Db3 Ab2 Eb2",
            "strings": [
                ("eb", 63, "E", -1, 4), ("Bb", 58, "B", -1, 3), ("Gb", 54, "G", -1, 3),
                ("Db", 49, "D", -1, 3), ("Ab", 44, "A", -1, 2), ("Eb", 39, "E", -1, 2),
            ],
            "min_freq": 73.0,
            "max_freq": 1350.0,
        },
    },
}

# Preset di trasposizione per fiati:
# written_shift = semitoni da sommare al pitch reale (Do) per ottenere la nota scritta sullo spartito.
# xml_diatonic / xml_chromatic / xml_octave = tag MusicXML <transpose> (da scritto a reale).
WIND_TRANSPOSITION_PRESETS = {
    "trumpet": {
        "bb": {
            "label": "Tromba in Si♭ (+2 semitoni)",
            "short": "Si♭",
            "written_shift": 2,
            "xml_diatonic": -1,
            "xml_chromatic": -2,
            "xml_octave": 0,
            "min_pitch": 52,
            "max_pitch": 90,
            "min_freq": 160.0,
            "max_freq": 1200.0,
        },
        "c": {
            "label": "Tromba in Do (note reali)",
            "short": "Do",
            "written_shift": 0,
            "xml_diatonic": 0,
            "xml_chromatic": 0,
            "xml_octave": 0,
            "min_pitch": 52,
            "max_pitch": 90,
            "min_freq": 160.0,
            "max_freq": 1200.0,
        },
    },
    "sax": {
        "alto_eb": {
            "label": "Sax Contralto in Mi♭ (+9 semitoni)",
            "short": "Contralto Mi♭",
            "written_shift": 9,
            "xml_diatonic": -5,
            "xml_chromatic": -9,
            "xml_octave": 0,
            "min_pitch": 49,
            "max_pitch": 88,
            "min_freq": 135.0,
            "max_freq": 1050.0,
        },
        "tenor_bb": {
            "label": "Sax Tenore in Si♭ (+14 semitoni)",
            "short": "Tenore Si♭",
            "written_shift": 14,
            "xml_diatonic": -1,
            "xml_chromatic": -2,
            "xml_octave": -1,
            "min_pitch": 44,
            "max_pitch": 84,
            "min_freq": 103.0,
            "max_freq": 900.0,
        },
        "soprano_bb": {
            "label": "Sax Soprano in Si♭ (+2 semitoni)",
            "short": "Soprano Si♭",
            "written_shift": 2,
            "xml_diatonic": -1,
            "xml_chromatic": -2,
            "xml_octave": 0,
            "min_pitch": 56,
            "max_pitch": 92,
            "min_freq": 200.0,
            "max_freq": 1350.0,
        },
        "c": {
            "label": "Sax in Do (note reali)",
            "short": "Do",
            "written_shift": 0,
            "xml_diatonic": 0,
            "xml_chromatic": 0,
            "xml_octave": 0,
            "min_pitch": 44,
            "max_pitch": 90,
            "min_freq": 103.0,
            "max_freq": 1200.0,
        },
    },
}

SCORE_INSTRUMENT_RANGES = {
    "piano": {"min_pitch": 21, "max_pitch": 108, "min_freq": 27.5, "max_freq": 4186.0},
    "trumpet": {"min_pitch": 52, "max_pitch": 90, "min_freq": 160.0, "max_freq": 1200.0},
    "sax": {"min_pitch": 44, "max_pitch": 90, "min_freq": 103.0, "max_freq": 1200.0},
}

DEFAULT_CLEANUP_OPTIONS = {
    "filter_ghost_notes": True,
    "suppress_octaves": True,
    "merge_sustain": False,
    "strum_grouping": True,
    "detect_articulations": False,
    "adaptive_quantization": True,
}

PITCH_TO_STEP_ALTER = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]

PITCH_TO_ATEX_NOTE = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
]


def midi_to_atex_pitch(midi_pitch: int) -> str:
    p = max(12, min(119, int(midi_pitch)))
    name = PITCH_TO_ATEX_NOTE[p % 12]
    octave = (p // 12) - 1
    return f"{name}{octave}"


def get_tuning(instrument: str, preset: Optional[str] = None) -> dict:
    base_inst = "bass" if instrument.startswith("bass") else "guitar"
    inst_presets = TUNING_PRESETS.get(base_inst, TUNING_PRESETS["guitar"])
    if preset and preset in inst_presets:
        return inst_presets[preset]
    return next(iter(inst_presets.values()))


def get_wind_transposition(instrument: str, preset: Optional[str] = None) -> dict:
    base_inst = "trumpet" if instrument.startswith("trumpet") else "sax"
    inst_presets = WIND_TRANSPOSITION_PRESETS.get(base_inst, WIND_TRANSPOSITION_PRESETS["sax"])
    if preset and preset in inst_presets:
        return inst_presets[preset]
    return next(iter(inst_presets.values()))


class TimeGrid(list):
    """Griglia con estremo finale separato: mantiene l'interfaccia storica list."""
    def __init__(self, values, end_time, subdivisions=4):
        super().__init__(values)
        self.end_time = end_time
        self.subdivisions = subdivisions


class NoteSlots(dict):
    """Onset → note, con unità e griglia condivise dagli esportatori."""
    def __init__(self, grid, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grid = grid
        self.subdivisions = grid.subdivisions


def _valid_times(values):
    result = []
    for value in values if values is not None else []:
        try:
            t = float(value)
            if math.isfinite(t) and t >= 0:
                result.append(t)
        except (ValueError, TypeError):
            continue
    return sorted(set(result))


def _repair_beats(beats, downbeats, bpm):
    """Solo anomalie evidenti: impulsi troppo vicini e buchi prossimi a multipli.
    I dati ritmici originali restano immutati. Non è un nuovo beat tracker.
    """
    expected = 60.0 / max(30.0, float(bpm))
    diffs = [b-a for a,b in zip(beats,beats[1:]) if 0.55*expected <= b-a <= 1.65*expected]
    ibi = median(diffs) if diffs else expected
    # Preferisci un downbeat rilevato quando due impulsi sono troppo vicini.
    db_set = set(downbeats)
    repaired = []
    for t in beats:
        if repaired and t-repaired[-1] < 0.55*ibi:
            if t in db_set and repaired[-1] not in db_set:
                repaired[-1] = t
            continue
        repaired.append(t)
    filled = []
    for a,b in zip(repaired,repaired[1:]):
        filled.append(a)
        gap = b-a
        count = round(gap/ibi)
        if 2 <= count <= 8 and abs(gap/count-ibi) <= 0.22*ibi:
            filled.extend(a+gap*k/count for k in range(1,count))
    if repaired:
        filled.append(repaired[-1])
    return filled, ibi


def build_sixteenth_timeline(beats, downbeats, bpm, max_time,
                             bpm_multiplier=1.0, downbeat_shift=0, subdivisions=4):
    """Griglia monotona a origine zero, beat reali e ultimo confine esplicito.
    subdivisions=4 (1/16) o 8 (1/32). Il primo bar può essere ricostruito
    quando il rilevamento iniziale non copre t=0; il metro rimane costante.
    """
    if subdivisions not in (4,8):
        raise ValueError('Suddivisione non supportata')
    mult = float(bpm_multiplier) if bpm_multiplier in (0.5,1.0,2.0) else 1.0
    shift = int(downbeat_shift or 0)
    bt, db = _valid_times(beats), _valid_times(downbeats)
    bpb = 4
    max_time = max(0.0, float(max_time))
    if len(bt) >= 4:
        bt, ibi = _repair_beats(bt, db, bpm)
    if len(bt) >= 4:
        # Associa i downbeat ai beat, ignora i duplicati troppo vicini.
        indices = []
        for d in db:
            k = _nearest_step_index(bt,d)
            if abs(bt[k]-d) <= max(0.045,0.35*ibi):
                if not indices or k-indices[-1] >= 2:
                    indices.append(k)
        diffs = [j-i for i,j in zip(indices,indices[1:]) if j-i in (3,4,6)]
        if diffs and mult == 1:
            counts = Counter(diffs)
            mode, n = counts.most_common(1)[0]
            if n >= 2 and n >= 0.60*len(diffs):
                bpb = mode
        # Fase del battere stimata da tutti i downbeat, non solo il primo.
        phase = Counter(k % bpb for k in indices).most_common(1)[0][0] if indices else 0
        if mult == 2:
            expanded=[]
            for a,b in zip(bt,bt[1:]):
                expanded.extend((a,(a+b)/2))
            expanded.append(bt[-1]); bt=expanded; ibi/=2
            phase=(phase*2)%bpb
        elif mult == 0.5 and len(bt) >= 4:
            parity=phase%2
            bt=bt[parity::2]; ibi*=2
            phase=((phase-parity)//2)%bpb
        phase=(phase+shift)%bpb
        if phase:
            bt = [bt[0]-ibi*k for k in range(bpb-phase,0,-1)] + bt
        # Completa l'origine audio. Evita battute quasi nulle e sync negativi.
        while bt[0] > 0.5*ibi:
            bt = [bt[0]-ibi*k for k in range(bpb,0,-1)] + bt
        # A first partial measure would require an anacrusis representation.
        # For this version, combine a too-short synthetic pickup with the next
        # measure and interpolate ONLY the first measure, preserving later beats.
        if len(bt)>bpb and bt[0]<-1e-9:
            while len(bt)>2*bpb and bt[bpb]<=0:
                bt=bt[bpb:]
            if not db:
                # Librosa non individua il battere. Non gonfiare una battuta
                # iniziale a 6/7 pulsazioni quando la fase stimata è incerta.
                # Scegli il confine più vicino a una battuta nominale; gli
                # impulsi reali successivi restano esattamente invariati.
                if len(bt)>2*bpb and abs(bt[2*bpb]-bpb*ibi)<abs(bt[bpb]-bpb*ibi):
                    bt=bt[bpb:]
            else:
                while len(bt)>2*bpb and bt[bpb] < 0.65*bpb*ibi:
                    bt=bt[bpb:]
            end_first=bt[bpb]
            if end_first>0:
                bt[:bpb]=[end_first*k/bpb for k in range(bpb)]
        else:
            bt[0]=0.0
        # L'ultimo beat rilevato è un attacco, non la fine del brano.
        target=max(max_time,bt[-1]+ibi)
    else:
        ibi=60.0/max(30.0,float(bpm)*mult)
        bt=[0.0]
        # In fallback, applica lo shift come fase del secondo bar.
        phase=shift%bpb
        if phase:
            count=bpb+phase if shift>0 else phase
            first_bar=count*ibi
            bt=[first_bar*k/bpb for k in range(bpb+1)]
        target=max(max_time,ibi*bpb)
    # In pathological detection cases prefer the predictable nominal grid.
    if not bt or abs(bt[0])>1e-8 or any(b-a<=1e-6 for a,b in zip(bt,bt[1:])):
        ibi=60.0/max(30.0,float(bpm)*mult)
        bt=[0.0]; bpb=4; target=max(max_time,ibi*bpb)
    # Estende fino a includere ogni nota e allinea l'ultimo confine di bar.
    while bt[-1] < target-1e-9 or (len(bt)-1)%bpb:
        bt.append(bt[-1]+ibi)
    if len(bt)<2:
        bt=[0.0,ibi,2*ibi,3*ibi,4*ibi]
    grid=[]
    for a,b in zip(bt,bt[1:]):
        grid.extend(a+(b-a)*k/subdivisions for k in range(subdivisions))
    return TimeGrid(grid,bt[-1],subdivisions), bpb, len(grid)


def _grid_with_end(grid):
    if not grid:
        return [0.0]
    end=getattr(grid,'end_time',grid[-1]+(grid[-1]-grid[-2] if len(grid)>1 else 0.125))
    return list(grid)+[end]


def build_flat_sync_points(grid_times, beats_per_bar, total_steps):
    """Punti a ogni quarto, con origine ed estremo finale coerenti col MusicXML."""
    q=getattr(grid_times,'subdivisions',4)
    spb=beats_per_bar*q
    values=_grid_with_end(grid_times)
    if not total_steps:
        return []
    points=[]
    for st in range(0,total_steps,q):
        points.append({'barIndex':st//spb,'barPosition':(st%spb)/spb,
                       'barOccurence':0,'millisecondOffset':round(values[st]*1000)})
    points.append({'barIndex':total_steps//spb-1,'barPosition':1,
                   'barOccurence':0,'millisecondOffset':round(values[total_steps]*1000)})
    return points


def _nearest_step_index(grid_times, t):
    if not grid_times:
        return 0
    i=min(len(grid_times)-1,bisect_left(grid_times,t))
    if i and abs(grid_times[i-1]-t) <= abs(grid_times[i]-t):
        return i-1
    return i


def _quantized_notes(raw_notes, grid, total_steps, monophonic=False, beats_per_bar=4):
    """Auto: prova 1/32 solo dove il ritmo lo giustifica, non per jitter.
    Gli intervalli fra attacchi, anziché un offset sistematico dalla griglia,
    determinano se la battuta necessita di una risoluzione più fine.
    """
    values=_grid_with_end(grid)
    q=grid.subdivisions
    coarse=values[::2] if q==8 else values
    spb=q*beats_per_bar
    occupied={}
    fine_bars=set()
    if q==8:
        # Converti timestamp in unità musicali frazionarie (tempo locale).
        def coord(t):
            i=max(0,min(total_steps-1,bisect_left(values,t)-1))
            return i+max(0.0,min(1.0,(t-values[i])/(values[i+1]-values[i])))
        attacks=[]
        for start,_,_,_ in sorted(raw_notes):
            if not attacks or start-attacks[-1]>=0.012:
                attacks.append(start)
        votes=Counter()
        for a,b in zip(attacks,attacks[1:]):
            ca,cb=coord(a),coord(b)
            delta=cb-ca
            if delta<0.7 or delta>8.5:
                continue
            nearest=round(delta)
            bars={int(ca)//spb,int(cb)//spb}
            # Una vera successione rapida è sufficiente; altrimenti almeno
            # due intervalli dispari (3/32, 5/32...) per non inseguire jitter.
            if 0.7<=delta<1.6:
                fine_bars.update(bars)
            elif nearest%2 and abs(delta-nearest)<=0.30:
                for bar in bars: votes[bar]+=1
        fine_bars.update(bar for bar,count in votes.items() if count>=2)
    def snap(t,force_fine=False):
        fine=_nearest_step_index(values,t)
        if q==4:
            return fine
        c=_nearest_step_index(coarse,t)*2
        local=values[min(fine+1,total_steps)]-values[max(0,fine-1)]
        gain=abs(values[c]-t)-abs(values[fine]-t)
        return fine if force_fine and gain>=max(0.007,0.10*local) else c
    for start,dur,pitch,vel in sorted(raw_notes,key=lambda n:(n[0],-n[3],n[2])):
        fine=_nearest_step_index(values,start)
        fine_allowed=q==8 and fine//spb in fine_bars
        st=min(total_steps-1,snap(start,fine_allowed))
        key=lambda i:(i,0 if monophonic else pitch)
        # Never split simultaneous notes/chord harmonics just to occupy another slot.
        if q==8 and key(st) in occupied and abs(start-occupied[key(st)])>=0.012:
            fine=min(total_steps-1,fine)
            local=values[min(st+1,total_steps)]-values[max(0,st-1)]
            options=[i for i in range(max(0,fine-1),min(total_steps,fine+2))
                     if key(i) not in occupied and abs(values[i]-start)<=max(0.01,local*0.55)]
            if options:
                st=min(options,key=lambda i:abs(values[i]-start))
        occupied.setdefault(key(st),start)
        # Prefer rounded end on the same lattice as the attack (avoids
        # turning clean eighth notes into a succession of 32nds and ties).
        end_time=start+dur
        if q==8:
            parity=st%2
            lattice=values[parity::2]
            # nearest step, anchored to attack parity, not a second fake attack
            end_coarse=2*_nearest_step_index(lattice,end_time)+parity
            end_fine=_nearest_step_index(values,end_time)
            local_coarse=values[min(total_steps,st+2)]-values[st]
            improvement=abs(values[end_coarse]-end_time)-abs(values[end_fine]-end_time)
            # Use fine ends in fast bars, or to retain a genuinely short note.
            if (fine_allowed or dur<0.75*local_coarse) and improvement>=max(0.007,0.10*local_coarse):
                end=end_fine
            else:
                end=end_coarse
            if end<=st:
                end=st+(1 if dur<0.75*local_coarse else 2)
        else:
            end=snap(end_time)
        end=max(st+1,min(total_steps,end))
        yield st,end-st,pitch,vel,start,end_time


def _clean_raw_notes(
    raw_notes: list[tuple[float, float, int, int]],
    base_inst: str,
    cleanup_options: Optional[dict] = None,
    effective_bpm: float = 120.0,
) -> list[tuple[float, float, int, int]]:
    """
    Pulizia musicale pre-quantizzazione completamente configurabile:
      1. filter_ghost_notes: scarta micro-artefatti (< 42-48ms) e note fantasma molto deboli.
      2. merge_sustain: (default OFF) unisce solo micro-interruzioni spurie del sustain (< 18ms con forte calo di dinamica).
         Sul basso è disattivato di default per preservare sempre tutti i colpi ripetuti sulla stessa nota.
      3. suppress_octaves: sopprime raddoppi d'ottava spuri (+12 semitoni simultanei e più deboli).
      4. strum_grouping: per chitarra/piano allinea gli attacchi di un accordo pennato entro 32-42ms.
    """
    if not raw_notes:
        return []

    opts = dict(DEFAULT_CLEANUP_OPTIONS)
    if cleanup_options:
        opts.update({k: bool(v) for k, v in cleanup_options.items() if k in DEFAULT_CLEANUP_OPTIONS})

    # 1. Filtro anti-note fantasma
    if opts["filter_ghost_notes"]:
        vels = sorted(n[3] for n in raw_notes)
        med_vel = vels[len(vels) // 2]
        min_vel = max(18, int(med_vel * 0.30))
        min_dur = 0.045 if base_inst in ("bass", "trumpet", "sax") else 0.040
        # In a genuinely fast run, allow shorter notes at the local nominal
        # 1/32 duration. An isolated 30 ms transient is still filtered.
        step32=60.0/max(30.0,float(effective_bpm))/8.0
        fast_min=max(0.012,min(min_dur,0.65*step32))
        attack_times=sorted({n[0] for n in raw_notes})
        fast_attacks=set()
        if opts.get("adaptive_quantization",True):
            for a,b in zip(attack_times,attack_times[1:]):
                if 0.60*step32<=b-a<=1.40*step32:
                    fast_attacks.update((a,b))
        filtered=[(s,d,p,v) for s,d,p,v in raw_notes
                  if (d>=min_dur or (s in fast_attacks and d>=fast_min))
                  and (v>=min_vel or d>=0.16)]
        if not filtered:
            filtered = list(raw_notes)
    else:
        filtered = list(raw_notes)

    # 2. Unione micro-stacchi sustain (DISATTIVATA di default; se attivata, ultra-conservativa per non fondere ribattute)
    if opts["merge_sustain"]:
        by_pitch: dict[int, list[tuple[float, float, int, int]]] = {}
        for item in filtered:
            by_pitch.setdefault(item[2], []).append(item)

        merged: list[tuple[float, float, int, int]] = []
        for p, lst in by_pitch.items():
            lst.sort(key=lambda x: x[0])
            cur_s, cur_d, cur_p, cur_v = lst[0]
            for s, d, _, v in lst[1:]:
                gap = s - (cur_s + cur_d)
                # Unisce solo se il buco è minuscolo (< 18ms) E la seconda parte è nettamente più debole (< 55%)
                if 0 <= gap < 0.018 and v < cur_v * 0.55:
                    cur_d = max(cur_d, (s + d) - cur_s)
                    cur_v = max(cur_v, v)
                else:
                    merged.append((cur_s, cur_d, cur_p, cur_v))
                    cur_s, cur_d, cur_p, cur_v = s, d, p, v
            merged.append((cur_s, cur_d, cur_p, cur_v))
        merged.sort(key=lambda x: (x[0], x[2]))
    else:
        merged = sorted(filtered, key=lambda x: (x[0], x[2]))

    # 3. Soppressione falsi raddoppi d'ottava (+12 semitoni simultanei)
    if opts["suppress_octaves"] and base_inst != "piano":
        cleaned: list[tuple[float, float, int, int]] = []
        for i, (s, d, p, v) in enumerate(merged):
            is_harmonic_ghost = False
            for j in range(max(0, i - 8), min(len(merged), i + 9)):
                if i == j:
                    continue
                s2, d2, p2, v2 = merged[j]
                if abs(s2 - s) <= 0.045 and p == p2 + 12:
                    if base_inst in ("bass", "trumpet", "sax") and v <= v2 * 1.05:
                        is_harmonic_ghost = True
                        break
                    if base_inst == "guitar" and v < v2 * 0.72:
                        is_harmonic_ghost = True
                        break
            if not is_harmonic_ghost:
                cleaned.append((s, d, p, v))
    else:
        cleaned = merged

    # 4. Raggruppamento pennate chitarra/piano
    if opts["strum_grouping"] and base_inst in ("guitar", "piano") and len(cleaned) > 1:
        win = 0.042 if base_inst == "guitar" else 0.032
        if opts.get("adaptive_quantization",True):
            win=min(win,0.70*60.0/max(30.0,float(effective_bpm))/8.0)
        grouped: list[tuple[float, float, int, int]] = []
        cluster: list[tuple[float, float, int, int]] = [cleaned[0]]
        for item in cleaned[1:]:
            if (item[0] - cluster[0][0]) <= win and item[2] not in {n[2] for n in cluster}:
                cluster.append(item)
            else:
                if len(cluster) > 1:
                    anchor_s = cluster[0][0]
                    for s, d, p, v in cluster:
                        grouped.append((anchor_s, max(d, (s + d) - anchor_s), p, v))
                else:
                    grouped.extend(cluster)
                cluster = [item]
        if len(cluster) > 1:
            anchor_s = cluster[0][0]
            for s, d, p, v in cluster:
                grouped.append((anchor_s, max(d, (s + d) - anchor_s), p, v))
        else:
            grouped.extend(cluster)
        cleaned = grouped

    return cleaned


def _generate_candidates(
    pitches: list[int],
    tuning_strings: list[tuple],
    max_fret: int = 20,
    max_span: int = 4,
) -> list[tuple[tuple[int, int], ...]]:
    # Search complete playable assignments before reducing a chord. Prefer
    # the maximum number of distinct pitches, then ordinary hand spans.
    # Input order is priority order (velocity, then pitch) for partial chords.
    pitches = list(dict.fromkeys(pitches))
    per_note_opts = [[(i+1, p-entry[1]) for i,entry in enumerate(tuning_strings)
                      if 0 <= p-entry[1] <= max_fret] for p in pitches]
    per_note_opts = [opts for opts in per_note_opts if opts]
    if not per_note_opts:
        return []
    # DP/DFS over at most six strings; avoid factorial products of impossible
    # string collisions. Bound retained states in dense, contaminated chords.
    best_count = 0
    candidates = {}
    max_strings = len(tuning_strings)
    max_relaxed_span = max_span + 3 if max_strings >= 6 else max_span
    def visit(i, used, chosen, lo, hi, priority):
        nonlocal best_count
        if len(chosen)+min(len(per_note_opts)-i,max_strings-len(chosen)) < best_count:
            return
        if i==len(per_note_opts) or len(chosen)==max_strings:
            count=len(chosen)
            if not count or count<best_count: return
            if count>best_count:
                candidates.clear(); best_count=count
            key=tuple(sorted(chosen))
            candidates[key]=min(candidates.get(key, float('inf')),priority)
            return
        for string,fret in per_note_opts[i]:
            bit=1<<(string-1)
            if used&bit: continue
            nlo=min(lo,fret) if fret else lo
            nhi=max(hi,fret) if fret else hi
            if nhi and nhi-nlo>max_relaxed_span: continue
            visit(i+1,used|bit,chosen+[(string,fret)],nlo,nhi,priority+i)
        visit(i+1,used,chosen,lo,hi,priority)
    visit(0,0,[],float('inf'),0,0)
    # Retain ordinary positions first, but allow wider complete voicings rather
    # than silently sacrificing notes. Viterbi penalizes wider stretches.
    return sorted(candidates,key=lambda c:(candidates[c], _emission_cost(c,'guitar' if max_strings>=6 else 'bass'),c))[:96]


def _hand_anchor(candidate: tuple[tuple[int, int], ...]) -> float:
    fretted = [f for _, f in candidate if f > 0]
    if not fretted:
        return 0.0
    return sum(fretted) / len(fretted)


def _emission_cost(candidate: tuple[tuple[int, int], ...], base_inst: str) -> float:
    fretted = [f for _, f in candidate if f > 0]
    if not fretted:
        return -0.15 if base_inst == "bass" else -0.22

    avg_fret = sum(fretted) / len(fretted)
    span = max(fretted) - min(fretted)

    if base_inst == "bass":
        high_pen = sum(max(0, f - 10) * 1.15 for f in fretted)
        thick_high = sum(max(0, f - 7) * 0.35 for s, f in candidate if s >= 4)
        return (avg_fret * 0.14) + (span * 0.70) + high_pen + thick_high
    else:
        high_pen = sum(max(0, f - 14) * 1.05 for f in fretted)
        return (avg_fret * 0.16) + (span * 0.75) + high_pen


def _transition_cost(
    prev_cand: tuple[tuple[int, int], ...],
    curr_cand: tuple[tuple[int, int], ...],
    step_gap: int,
    base_inst: str,
) -> float:
    p_anchor = _hand_anchor(prev_cand)
    c_anchor = _hand_anchor(curr_cand)

    if p_anchor == 0.0 or c_anchor == 0.0:
        non_zero = max(p_anchor, c_anchor)
        fret_dist = non_zero * (0.28 if non_zero <= 5.0 else 0.55)
    else:
        fret_dist = abs(c_anchor - p_anchor)

    box_dist = max(0.0, fret_dist - 1.5) if base_inst == "bass" else fret_dist
    speed_mult = 1.55 if step_gap <= 2 else (1.15 if step_gap <= 4 else 0.72)
    jump_penalty = max(0.0, fret_dist - 3.5) * (1.55 if base_inst == "bass" else 1.25)

    p_str = sum(s for s, _ in prev_cand) / len(prev_cand)
    c_str = sum(s for s, _ in curr_cand) / len(curr_cand)
    string_skip = max(0.0, abs(c_str - p_str) - 1.0) * (0.55 if base_inst == "bass" else 0.45)

    return (box_dist * 1.05 * speed_mult) + jump_penalty + string_skip


def _silent_intro_grid(grid, meter, raw_notes, beats, downbeats, profile, multiplier, shift):
    """If the legacy first bar absorbed a *silent* pre-roll, start its score
    at the first real downbeat. Audio stays unchanged, with a nonzero first
    sync anchor. Do not renumber measures or change any later anchors.
    Only new, corroborated paired guitar sidecars provide silence evidence.
    """
    db=(profile or {}).get('debleed') or {}
    if meter!=4 or multiplier!=1 or shift or db.get('status')!='checked' or not raw_notes:
        return grid
    silence=db.get('silent_intro_until_sec')
    if not isinstance(silence,(float,int)) or not math.isfinite(silence):return grid
    q=grid.subdivisions;spb=meter*q
    if len(grid)<=spb:return grid
    bt,dt=_valid_times(beats),_valid_times(downbeats)
    if len(bt)<5 or len(dt)<2:return grid
    first=dt[0];boundary=grid[spb]
    if first<.065 or first>silence or min(n[0] for n in raw_notes)<first:return grid
    if abs(dt[1]-boundary)>.025:return grid
    i=_nearest_step_index(bt,first)
    if i+4>=len(bt) or abs(bt[i]-first)>.025 or abs(bt[i+4]-boundary)>.025:return grid
    local=[bt[j+1]-bt[j] for j in range(i,i+4)]
    ibi=median(local)
    if first>2*ibi or max(abs(v-ibi) for v in local)>.15*ibi or boundary<1.17*sum(local):return grid
    values=[]
    for j in range(i,i+4):
        values.extend(bt[j]+(bt[j+1]-bt[j])*k/q for k in range(q))
    return TimeGrid(values+list(grid[spb:]),grid.end_time,q)


def map_notes_viterbi(
    midi_data,
    instrument: str,
    bpm: int,
    tuning_preset: Optional[str] = None,
    beats: Optional[list[float]] = None,
    downbeats: Optional[list[float]] = None,
    midi_instruments: Optional[list] = None,
    cleanup_options: Optional[dict] = None,
    bpm_multiplier: float = 1.0,
    downbeat_shift: int = 0,
    midi_offset_ms: int = 0,
) -> tuple[dict[int, list[tuple[int, int, int, Optional[str], Optional[str]]]], int, int, list[dict]]:
    base_inst = "bass" if instrument.startswith("bass") else "guitar"
    tuning_cfg = get_tuning(base_inst, tuning_preset)
    tuning_strings = tuning_cfg["strings"]
    min_pitch = min(s[1] for s in tuning_strings)
    max_pitch = max(s[1] for s in tuning_strings) + 20

    inst_list = midi_instruments if midi_instruments is not None else getattr(midi_data, "instruments", [])
    raw_notes = []
    input_notes,_ = distinct_notes(inst_list,enabled=bool((cleanup_options or {}).get("smart_cleanup",False)))
    for n in input_notes:
        offset=max(-2000,min(2000,int(midi_offset_ms or 0)))/1000.0
        start=max(0.0,float(n.start)+offset)
        end=float(n.end)+offset
        if not math.isfinite(start) or not math.isfinite(end) or end<=start:
            continue
        raw_notes.append((start,end-start,int(n.pitch),int(getattr(n,"velocity",80))))

    audio_end=(cleanup_options or {}).get("guitar_audio_duration") if base_inst=="guitar" else None
    if base_inst=="guitar":
        from guitar_cleanup import playable_guitar_notes
        raw_notes=playable_guitar_notes(raw_notes,(cleanup_options or {}).get("guitar_tail_profile"),midi_offset_ms,audio_end,min_pitch,max_pitch,(cleanup_options or {}).get("filter_ghost_notes",True))
    else:
        playable=[]
        for start,d,pitch,vel in raw_notes:
            while pitch<min_pitch and pitch+12<=max_pitch:pitch+=12
            if min_pitch<=pitch<=max_pitch:playable.append((start,d,pitch,vel))
        raw_notes=playable
    if audio_end:
        beats=[b for b in (beats or []) if b<audio_end]
        downbeats=[b for b in (downbeats or []) if b<audio_end]
    raw_notes = _clean_raw_notes(raw_notes, base_inst, cleanup_options=cleanup_options, effective_bpm=bpm*(bpm_multiplier or 1.0))
    subdivisions = 8 if (cleanup_options or {}).get("adaptive_quantization", True) else 4

    if not raw_notes:
        grid_times, bpb, t_steps = build_sixteenth_timeline(beats, downbeats, bpm, audio_end or 2.0, bpm_multiplier=bpm_multiplier, downbeat_shift=downbeat_shift, subdivisions=subdivisions)
        return NoteSlots(grid_times), bpb, t_steps, build_flat_sync_points(grid_times, bpb, t_steps)

    max_time = audio_end or max(n[0] + n[1] for n in raw_notes)
    grid_times, beats_per_bar, total_steps = build_sixteenth_timeline(beats, downbeats, bpm, max_time, bpm_multiplier=bpm_multiplier, downbeat_shift=downbeat_shift, subdivisions=subdivisions)
    if base_inst=="guitar":
        grid_times=_silent_intro_grid(grid_times,beats_per_bar,raw_notes,beats,downbeats,(cleanup_options or {}).get("guitar_tail_profile"),bpm_multiplier,downbeat_shift)
    sync_points = build_flat_sync_points(grid_times, beats_per_bar, total_steps)

    step_pitches: dict[int, dict[int, tuple[int, int, float, float]]] = {}
    quantized = _quantized_notes(raw_notes, grid_times, total_steps, monophonic=base_inst == "bass", beats_per_bar=beats_per_bar)
    if base_inst == "guitar" and (cleanup_options or {}).get("strum_grouping", True):
        from guitar_chords import align_repeated_releases
        quantized = align_repeated_releases(quantized, _grid_with_end(grid_times), subdivisions)
    for step, dur_16, pitch, vel, start, end in quantized:

        bucket = step_pitches.setdefault(step, {})
        if pitch not in bucket or vel > bucket[pitch][1]:
            bucket[pitch] = (dur_16, vel, start, end)

    active_steps = sorted(step_pitches.keys())
    step_candidates: list[tuple[int, list[tuple[tuple[int, int], ...]], dict[int, int]]] = []

    for step in active_steps:
        items = list(step_pitches[step].items())
        items.sort(key=lambda kv: (-kv[1][1], kv[0]))

        if base_inst == "bass":
            pitches = [items[0][0]]
        else:
            pitches = [kv[0] for kv in items]

        cands = _generate_candidates(pitches, tuning_strings)
        if cands:
            dur_map = {p: step_pitches[step][p][0] for p in pitches}
            step_candidates.append((step, cands, dur_map))

    if not step_candidates:
        return NoteSlots(grid_times), beats_per_bar, total_steps, sync_points

    dp_costs: list[list[float]] = []
    backpointers: list[list[int]] = []

    first_step, first_cands, _ = step_candidates[0]
    dp_costs.append([_emission_cost(c, base_inst) for c in first_cands])
    backpointers.append([-1] * len(first_cands))

    for t in range(1, len(step_candidates)):
        curr_step, curr_cands, _ = step_candidates[t]
        prev_step, prev_cands, _ = step_candidates[t - 1]
        gap = max(1, (curr_step - prev_step) * 4 / subdivisions)

        curr_costs = []
        curr_bp = []
        prev_dp = dp_costs[t - 1]

        for c in curr_cands:
            emit = _emission_cost(c, base_inst)
            best_val = float("inf")
            best_idx = 0
            for j, pc in enumerate(prev_cands):
                val = prev_dp[j] + _transition_cost(pc, c, gap, base_inst) + emit
                if val < best_val:
                    best_val = val
                    best_idx = j
            curr_costs.append(best_val)
            curr_bp.append(best_idx)

        dp_costs.append(curr_costs)
        backpointers.append(curr_bp)

    best_last = min(range(len(dp_costs[-1])), key=lambda i: dp_costs[-1][i])
    chosen_indices = [0] * len(step_candidates)
    chosen_indices[-1] = best_last
    for t in range(len(step_candidates) - 1, 0, -1):
        chosen_indices[t - 1] = backpointers[t][chosen_indices[t]]

    slots = NoteSlots(grid_times)
    # Each note tuple: (s_num, fret, dur_16, art_start, art_stop)
    # art_start / art_stop in {None, "h", "p", "sl_up", "sl_down"}
    chosen_meta: list[tuple[int, list[list]]] = []
    for t, (step, cands, dur_map) in enumerate(step_candidates):
        cand = cands[chosen_indices[t]]
        next_step = step_candidates[t + 1][0] if t + 1 < len(step_candidates) else total_steps
        max_non_overlap = max(1, next_step - step)

        out_notes = []
        for s_num, fret in cand:
            pitch = tuning_strings[s_num - 1][1] + fret
            dur_16 = min(dur_map.get(pitch, 1), max_non_overlap) if base_inst == "bass" else dur_map.get(pitch, 1)
            out_notes.append([s_num, fret, dur_16, None, None, pitch])
        chosen_meta.append((step, out_notes))

    # Una nuova nota sulla stessa corda interrompe il sustain precedente;
    # sulle altre corde il sustain resta indipendente.
    if base_inst == "guitar":
        next_on_string = {}
        for step, notes in reversed(chosen_meta):
            for n in notes:
                nxt = next_on_string.get(n[0], total_steps)
                n[2] = max(1, min(n[2], nxt-step))
                next_on_string[n[0]] = step

    for step, out_notes in chosen_meta:
        slots[step] = [(n[0], n[1], n[2], n[3], n[4]) for n in out_notes]

    if base_inst == "bass" and (cleanup_options or {}).get("dettato_bass_refinement",False):
        from dettato_refinement import refine_bass_durations
        refine_bass_durations(slots,grid_times,beats_per_bar)

    return slots, beats_per_bar, total_steps, sync_points


# =============================================================================
# MOTORE PENTAGRAMMA (Piano Grand Staff, Tromba, Sax con Trasposizione)
# =============================================================================
def map_notes_score(
    midi_data,
    instrument: str,
    bpm: int,
    transposition_shift: int = 0,
    beats: Optional[list[float]] = None,
    downbeats: Optional[list[float]] = None,
    midi_instruments: Optional[list] = None,
    cleanup_options: Optional[dict] = None,
    bpm_multiplier: float = 1.0,
    downbeat_shift: int = 0,
    midi_offset_ms: int = 0,
) -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[tuple[int, int]]], int, int, list[dict]]:
    """
    Quantizza le note MIDI per strumenti a pentagramma (piano, tromba, sax).
    Restituisce:
      treble_slots: {step: [(written_pitch, dur_16), ...]}
      bass_slots:   {step: [(written_pitch, dur_16), ...]} (popolato solo per piano)
      beats_per_bar, total_steps, sync_points
    """
    base_inst = instrument
    rng = SCORE_INSTRUMENT_RANGES.get(base_inst, SCORE_INSTRUMENT_RANGES["piano"])
    min_p = rng["min_pitch"]
    max_p = rng["max_pitch"]

    inst_list = midi_instruments if midi_instruments is not None else getattr(midi_data, "instruments", [])
    raw_notes = []
    input_notes,_ = distinct_notes(inst_list,enabled=bool((cleanup_options or {}).get("smart_cleanup",False)))
    for n in input_notes:
        pitch = int(n.pitch)
        if min_p <= pitch <= max_p:
            offset=max(-2000,min(2000,int(midi_offset_ms or 0)))/1000.0
            start=max(0.0,float(n.start)+offset)
            end=float(n.end)+offset
            if not math.isfinite(start) or not math.isfinite(end) or end<=start:
                continue
            vel=int(getattr(n,"velocity",80))
            raw_notes.append((start,end-start,pitch,vel))

    raw_notes = _clean_raw_notes(raw_notes, base_inst, cleanup_options=cleanup_options, effective_bpm=bpm*(bpm_multiplier or 1.0))
    subdivisions = 8 if (cleanup_options or {}).get("adaptive_quantization", True) else 4

    if not raw_notes:
        grid_times, bpb, t_steps = build_sixteenth_timeline(beats, downbeats, bpm, 2.0, bpm_multiplier=bpm_multiplier, downbeat_shift=downbeat_shift, subdivisions=subdivisions)
        return NoteSlots(grid_times), NoteSlots(grid_times), bpb, t_steps, build_flat_sync_points(grid_times, bpb, t_steps)

    max_time = max(n[0] + n[1] for n in raw_notes)
    grid_times, beats_per_bar, total_steps = build_sixteenth_timeline(beats, downbeats, bpm, max_time, bpm_multiplier=bpm_multiplier, downbeat_shift=downbeat_shift, subdivisions=subdivisions)
    sync_points = build_flat_sync_points(grid_times, beats_per_bar, total_steps)

    step_pitches: dict[int, dict[int, tuple[int, int]]] = {}
    for step, dur_16, pitch, vel, start, end in _quantized_notes(raw_notes, grid_times, total_steps, monophonic=base_inst != "piano", beats_per_bar=beats_per_bar):
        written_p = max(12, min(115, pitch + int(transposition_shift)))
        bucket = step_pitches.setdefault(step, {})
        if written_p not in bucket or vel > bucket[written_p][1]:
            bucket[written_p] = (dur_16, vel)

    treble_slots = NoteSlots(grid_times)
    bass_slots = NoteSlots(grid_times)

    if base_inst == "piano":
        # Divide intorno al Do centrale (MIDI 60): >= 60 chiave di violino, < 60 chiave di basso
        rh_steps: dict[int, list[tuple[int, int]]] = {}
        lh_steps: dict[int, list[tuple[int, int]]] = {}
        for step, pmap in sorted(step_pitches.items()):
            items = sorted(pmap.items(), key=lambda kv: (-kv[1][1], kv[0]))
            rh = sorted([(p, d) for p, (d, _) in items if p >= 60], key=lambda x: x[0])[:5]
            lh = sorted([(p, d) for p, (d, _) in items if p < 60], key=lambda x: x[0])[:4]
            if rh:
                rh_steps[step] = rh
            if lh:
                lh_steps[step] = lh

        for src, dst in ((rh_steps, treble_slots), (lh_steps, bass_slots)):
            next_on_pitch = {}
            for st in sorted(src, reverse=True):
                dst[st] = [(p, max(1,min(d,next_on_pitch.get(p,total_steps)-st))) for p,d in src[st]]
                for p,d in src[st]:
                    next_on_pitch[p]=st
    else:
        # Fiati (tromba / sax): strumenti monofonici -> tieni la nota più forte allo step
        s_keys = sorted(step_pitches.keys())
        for idx, st in enumerate(s_keys):
            nxt = s_keys[idx + 1] if idx + 1 < len(s_keys) else total_steps
            max_non_ov = max(1, nxt - st)
            items = sorted(step_pitches[st].items(), key=lambda kv: (-kv[1][1], -kv[0]))
            best_p, (best_d, _) = items[0]
            treble_slots[st] = [(best_p, min(best_d, max_non_ov))]

    return treble_slots, bass_slots, beats_per_bar, total_steps, sync_points


# Catalogo delle figure a risoluzione di 1/32 (8 unità per quarto).
RHYTHM_CATALOG = [
    (32,"1",False,"whole"),(24,"2",True,"half"),(16,"2",False,"half"),
    (12,"4",True,"quarter"),(8,"4",False,"quarter"),(6,"8",True,"eighth"),
    (4,"8",False,"eighth"),(3,"16",True,"16th"),(2,"16",False,"16th"),
    (1,"32",False,"32nd"),
]


def _choose_rhythmic_pieces(pos_in_bar, span, allow_dotted=True, subdivisions=4):
    scale=8//subdivisions
    pos=pos_in_bar*scale; rem=span*scale; pieces=[]
    while rem>0:
        for u,atex,dotted,typ in RHYTHM_CATALOG:
            if u>rem or u%scale or (dotted and not allow_dotted):
                continue
            # Preferenza per figure allineate a pulsazione/suddivisione.
            if u>=24 and pos%8: continue
            if u==16 and pos%8: continue
            if u in (12,8) and pos%4: continue
            if u in (6,4) and pos%2: continue
            if u==3 and pos%2: continue
            if u==2 and pos%2: continue
            pieces.append((u//scale,atex,dotted,typ)); pos+=u; rem-=u; break
        else:
            raise ValueError('Figura ritmica non rappresentabile')
    return pieces


def _note_intervals(slots,dur_index):
    # Costruito una volta per ogni esportatore, non una volta per battuta.
    cached=getattr(slots,'_interval_cache',None)
    if cached is not None and cached[0]==dur_index:
        return cached[1]
    intervals=[]
    for st, notes in sorted(slots.items()):
        for n in notes:
            intervals.append((st,st+max(1,int(n[dur_index])),n))
    if isinstance(slots,NoteSlots):
        slots._interval_cache=(dur_index,intervals)
    return intervals


def _decompose_bar_events(slots, bar_start, steps_per_bar, dur_index=2):
    """Segmenta alle partenze/fini individuali; tie solo per la stessa nota.
    Nessuna pausa assorbita, nessuna perdita al confine tra due battute.
    """
    q=getattr(slots,'subdivisions',4)
    end_bar=bar_start+steps_per_bar
    intervals=[(a,b,n) for a,b,n in _note_intervals(slots,dur_index) if a<end_bar and b>bar_start]
    cuts=sorted({bar_start,end_bar}|{max(a,bar_start) for a,b,n in intervals}|{min(b,end_bar) for a,b,n in intervals})
    events=[]
    for lo,hi in zip(cuts,cuts[1:]):
        active=[(a,b,n) for a,b,n in intervals if a<=lo<b]
        active.sort(key=lambda x:x[2][0])
        pos=lo
        # Per le pause, spezza sui quarti se l'inizio non è sul battere.
        spans=[hi-lo]
        if not active and lo%q and hi-lo>q-lo%q:
            first=q-lo%q; spans=[first,hi-lo-first]
        for length in spans:
            pieces=_choose_rhythmic_pieces(pos-bar_start,length,allow_dotted=bool(active) or (lo==bar_start and hi==end_bar),subdivisions=q)
            for units,atex,dotted,typ in pieces:
                ties=[(a<pos,b>pos+units) for a,b,n in active]
                events.append({'kind':'note' if active else 'rest','chord':[n for a,b,n in active],
                               'units':units,'atex_dur':atex,'dotted':dotted,'xml_type':typ,
                               'ties':ties,'tie_stop':any(t[0] for t in ties),'tie_start':any(t[1] for t in ties)})
                pos+=units
    return events


def _bar_tempos(slots, bar_start, steps_per_bar):
    grid=getattr(slots,'grid',None)
    if grid is None:
        return []
    q=grid.subdivisions
    values=_grid_with_end(grid)
    return [(st-bar_start,60.0/(values[st+q]-values[st]))
            for st in range(bar_start,bar_start+steps_per_bar,q)]


def _atex_tempos(slots,bar_start,steps_per_bar):
    # alphaTex bar metadata: position is a ratio within the measure.
    # Round only the visual alphaTex tempi, XML keeps decimal precision.
    result=[]
    for offset,tempo in _bar_tempos(slots,bar_start,steps_per_bar):
        result.append(f'\\tempo ({tempo:.3f} "" {offset/steps_per_bar:.8f} hide)')
    return result


def _append_xml_tempos(measure,slots,bar_start,steps_per_bar,bpm):
    tempos=_bar_tempos(slots,bar_start,steps_per_bar)
    if not tempos and bar_start==0:
        tempos=[(0,float(bpm))]
    for offset,tempo in tempos:
        visible=bar_start==0 and offset==0
        direction=ET.SubElement(measure,'direction',placement='above')
        dt=ET.SubElement(direction,'direction-type')
        metro=ET.SubElement(dt,'metronome',**({} if visible else {'print-object':'no'}))
        ET.SubElement(metro,'beat-unit').text='quarter'
        ET.SubElement(metro,'per-minute').text=f'{tempo:.6f}'
        if offset:
            ET.SubElement(direction,'offset',sound='yes').text=str(offset)
        ET.SubElement(direction,'sound',tempo=f'{tempo:.6f}')


def _sections_by_bar(sections: Optional[list[dict]]) -> dict[int, str]:
    out: dict[int, str] = {}
    if not sections:
        return out
    for sec in sections:
        try:
            b = int(sec.get("bar", -1))
            lbl = str(sec.get("label", "")).strip()
            if b >= 0 and lbl and b not in out:
                out[b] = lbl.replace('"', "'")
        except Exception:
            continue
    return out


def build_alphatex(
    slots: dict[int, list[tuple[int, int, int]]],
    beats_per_bar: int,
    total_steps: int,
    instrument: str,
    title: str,
    bpm: int,
    tuning_preset: Optional[str] = None,
    display_label: Optional[str] = None,
    sections: Optional[list[dict]] = None,
) -> str:
    tuning_cfg = get_tuning(instrument, tuning_preset)
    tuning_str = tuning_cfg["alphatex"]
    label = display_label or instrument.capitalize()
    safe_title = title.replace('"', "'")
    subdivisions = getattr(slots, "subdivisions", 4)
    steps_per_bar = beats_per_bar * subdivisions

    heading=f'\\title "{safe_title} ({label})"\n'
    if instrument == 'guitar' and len(safe_title)+len(label)>65 and ' - ' in safe_title:
        artist, piece = safe_title.split(' - ',1)
        heading=f'\\title "{piece}"\n\\artist "{artist}"\n\\subtitle "{label}"\n'
    header = (
        heading +
        f"\\tempo {bpm}\n"
        f"\\ts {beats_per_bar} 4\n"
        f".\n"
        f'\\track "{label}"\n'
        f"\\staff {{tabs}}\n"
        f"\\tuning ({tuning_str})\n"
    )

    sec_map = _sections_by_bar(sections)
    bars = []
    for bar_idx, bar_start in enumerate(range(0, total_steps, steps_per_bar)):
        events = _decompose_bar_events(slots, bar_start, steps_per_bar, dur_index=2)
        tokens = _atex_tempos(slots, bar_start, steps_per_bar)
        if bar_idx in sec_map:
            tokens.append(f'\\section "{sec_map[bar_idx]}"')
        for ev in events:
            dot_fx = "{d}" if ev["dotted"] else ""
            if ev["kind"] == "rest":
                tokens.append(f"r.{ev['atex_dur']}{dot_fx}")
            else:
                chord = ev["chord"]
                def format_note(n, tie):
                    tie_stop, tie_start = tie
                    fret_tok = "-" if tie_stop else str(n[1])
                    art = n[3] if len(n)>3 else None
                    fx = ""
                    if not tie_start:
                        if art in ("h","p"): fx="{h}"
                        elif art in ("sl_up","sl_down"): fx="{sl}"
                    return f"{fret_tok}.{n[0]}{fx}"
                notes = [format_note(n,tie) for n,tie in zip(chord,ev["ties"])]
                # Parentheses keep note effects scoped to a single note.
                token = notes[0] if len(notes)==1 and "{" not in notes[0] else "("+" ".join(notes)+")"
                tokens.append(f"{token}.{ev['atex_dur']}{dot_fx}")
        bars.append(" ".join(tokens))

    return header + " |\n".join(bars)


def _format_score_staff_bars_atex(
    slots: dict[int, list[tuple[int, int]]],
    total_steps: int,
    steps_per_bar: int,
    sections: Optional[list[dict]] = None,
    include_tempo: bool = True,
) -> str:
    sec_map = _sections_by_bar(sections)
    bars = []
    for bar_idx, bar_start in enumerate(range(0, total_steps, steps_per_bar)):
        events = _decompose_bar_events(slots, bar_start, steps_per_bar, dur_index=1)
        tokens = _atex_tempos(slots,bar_start,steps_per_bar) if include_tempo else []
        if bar_idx in sec_map:
            tokens.append(f'\\section "{sec_map[bar_idx]}"')
        for ev in events:
            dot_fx = "{d}" if ev["dotted"] else ""
            if ev["kind"] == "rest":
                tokens.append(f"r.{ev['atex_dur']}{dot_fx}")
            else:
                chord = ev["chord"]
                notes=[midi_to_atex_pitch(n[0])+("{t}" if t[0] else "") for n,t in zip(chord,ev["ties"])]
                token=notes[0] if len(notes)==1 and "{" not in notes[0] else "("+" ".join(notes)+")"
                tokens.append(f"{token}.{ev['atex_dur']}{dot_fx}")
        bars.append(" ".join(tokens))
    return " |\n".join(bars)


def build_score_alphatex(
    treble_slots: dict[int, list[tuple[int, int]]],
    bass_slots: dict[int, list[tuple[int, int]]],
    beats_per_bar: int,
    total_steps: int,
    instrument: str,
    title: str,
    bpm: int,
    display_label: str,
    sections: Optional[list[dict]] = None,
) -> str:
    r"""Genera alphaTex in modalità pentagramma (\staff {score}) per Piano (doppio rigo), Tromba o Sax."""
    safe_title = title.replace('"', "'")
    subdivisions = getattr(treble_slots, "subdivisions", 4)
    steps_per_bar = beats_per_bar * subdivisions

    gm_instrument = 0 if instrument == "piano" else (56 if instrument == "trumpet" else 65)

    lines = [
        f'\\title "{safe_title} ({display_label})"',
        f"\\tempo {bpm}",
        f"\\ts {beats_per_bar} 4",
        ".",
        f'\\track "{display_label}"',
        f"\\instrument {gm_instrument}",
        "\\staff {score}",
        "\\clef G2",
        _format_score_staff_bars_atex(treble_slots, total_steps, steps_per_bar, sections=sections),
    ]

    if instrument == "piano":
        lines.extend([
            "\\staff {score}",
            "\\clef F4",
            _format_score_staff_bars_atex(bass_slots, total_steps, steps_per_bar, include_tempo=False),
        ])

    return "\n".join(lines)


def build_ascii_tab(
    slots: dict[int, list[tuple[int, int, int]]],
    beats_per_bar: int,
    total_steps: int,
    instrument: str,
    tuning_preset: Optional[str] = None,
    sections: Optional[list[dict]] = None,
) -> str:
    tuning_cfg = get_tuning(instrument, tuning_preset)
    tuning_strings = tuning_cfg["strings"]
    num_strings = len(tuning_strings)
    subdivisions = getattr(slots, "subdivisions", 4)
    steps_per_bar = beats_per_bar * subdivisions
    grid = [["--" for _ in range(total_steps)] for _ in range(num_strings)]

    for step, notes in slots.items():
        for n in notes:
            s_num, fret = n[0], n[1]
            art = n[3] if len(n) > 3 else None
            sym = "-"
            if art == "h":
                sym = "h"
            elif art == "p":
                sym = "p"
            elif art == "sl_up":
                sym = "/"
            elif art == "sl_down":
                sym = "\\"
            grid[s_num - 1][step] = f"{fret}{sym}" if fret < 10 else str(fret)
            for continuation in range(step+1,min(total_steps,step+int(n[2]))):
                if grid[s_num-1][continuation]=="--":
                    grid[s_num-1][continuation]="=="

    sec_map = _sections_by_bar(sections)
    lines = [f"Griglia 1/{subdivisions*4}; == nota sostenuta, -- pausa/cella libera", ""]
    bars_per_row = 2
    chunk = steps_per_bar * bars_per_row
    for start in range(0, total_steps, chunk):
        end = min(start + chunk, total_steps)
        bar_idx = (start // steps_per_bar) + 1
        sec_lbl = sec_map.get(bar_idx - 1) or sec_map.get(bar_idx)
        if sec_lbl:
            lines.append(f"=== {sec_lbl} ===")
        lines.append(f"[Battuta {bar_idx}]")
        for idx, entry in enumerate(tuning_strings):
            s_name = entry[0].ljust(2)
            segs = []
            for b in range(start, end, steps_per_bar):
                b_end = min(b + steps_per_bar, end)
                segs.append("".join(grid[idx][b:b_end]))
            lines.append(f"{s_name}|{'|'.join(segs)}|")
        lines.append("")
    return "\n".join(lines)


def build_ascii_score(
    treble_slots: dict[int, list[tuple[int, int]]],
    bass_slots: dict[int, list[tuple[int, int]]],
    beats_per_bar: int,
    total_steps: int,
    instrument: str,
    display_label: str,
    sections: Optional[list[dict]] = None,
) -> str:
    """Versione testuale leggibile battuta per battuta per Piano, Tromba e Sax."""
    subdivisions = getattr(treble_slots, "subdivisions", 4)
    steps_per_bar = beats_per_bar * subdivisions
    lines = [f"=== {display_label} ===", ""]

    def fmt_bar(slot_map, bar_start):
        events = _decompose_bar_events(slot_map, bar_start, steps_per_bar, dur_index=1)
        toks = []
        for ev in events:
            dur_lbl = f"1/{ev['atex_dur']}{'.' if ev['dotted'] else ''}"
            if ev["kind"] == "rest":
                toks.append(f"Pausa({dur_lbl})")
            else:
                notes = "+".join(("~" if tie[0] else "")+midi_to_atex_pitch(p) for (p,_),tie in zip(ev["chord"],ev["ties"]))
                toks.append(f"{notes}({dur_lbl})")
        return "  ".join(toks)

    sec_map = _sections_by_bar(sections)
    for m_idx, bar_start in enumerate(range(0, total_steps, steps_per_bar), start=1):
        if (m_idx - 1) in sec_map:
            lines.append(f"--- {sec_map[m_idx - 1]} ---")
        if instrument == "piano":
            lines.append(f"[Battuta {m_idx}]")
            lines.append(f"  Mano DX (Violino): {fmt_bar(treble_slots, bar_start)}")
            lines.append(f"  Mano SX (Basso)  : {fmt_bar(bass_slots, bar_start)}")
        else:
            lines.append(f"[Battuta {m_idx:03d}] {fmt_bar(treble_slots, bar_start)}")
    return "\n".join(lines)


def build_musicxml(
    slots: dict[int, list[tuple[int, int, int]]],
    beats_per_bar: int,
    total_steps: int,
    instrument: str,
    title: str,
    bpm: int,
    tuning_preset: Optional[str] = None,
    display_label: Optional[str] = None,
    sections: Optional[list[dict]] = None,
) -> str:
    sec_map = _sections_by_bar(sections)
    tuning_cfg = get_tuning(instrument, tuning_preset)
    tuning_strings = tuning_cfg["strings"]
    num_strings = len(tuning_strings)
    subdivisions = getattr(slots, "subdivisions", 4)
    steps_per_bar = beats_per_bar * subdivisions
    label = display_label or instrument.capitalize()

    score = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = f"{title} ({label})"

    part_list = ET.SubElement(score, "part-list")
    sp = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = label

    part = ET.SubElement(score, "part", id="P1")

    for m_idx, bar_start in enumerate(range(0, total_steps, steps_per_bar), start=1):
        measure = ET.SubElement(part, "measure", number=str(m_idx))
        if (m_idx - 1) in sec_map:
            s_dir = ET.SubElement(measure, "direction", placement="above")
            s_dt = ET.SubElement(s_dir, "direction-type")
            ET.SubElement(s_dt, "rehearsal").text = sec_map[m_idx - 1]

        if m_idx == 1:
            attrs = ET.SubElement(measure, "attributes")
            ET.SubElement(attrs, "divisions").text = str(subdivisions)
            key = ET.SubElement(attrs, "key")
            ET.SubElement(key, "fifths").text = "0"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(beats_per_bar)
            ET.SubElement(time_el, "beat-type").text = "4"
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "TAB"
            ET.SubElement(clef, "line").text = "5"

            staff_det = ET.SubElement(attrs, "staff-details")
            ET.SubElement(staff_det, "staff-lines").text = str(num_strings)
            for rev_idx, entry in enumerate(reversed(tuning_strings), start=1):
                _, _, step_name, alter, octave = entry
                st = ET.SubElement(staff_det, "staff-tuning", line=str(rev_idx))
                ET.SubElement(st, "tuning-step").text = step_name
                if alter != 0:
                    ET.SubElement(st, "tuning-alter").text = str(alter)
                ET.SubElement(st, "tuning-octave").text = str(octave)

        _append_xml_tempos(measure,slots,bar_start,steps_per_bar,bpm)

        events = _decompose_bar_events(slots, bar_start, steps_per_bar, dur_index=2)
        for ev in events:
            if ev["kind"] == "rest":
                note_el = ET.SubElement(measure, "note")
                ET.SubElement(note_el, "rest")
                ET.SubElement(note_el, "duration").text = str(ev["units"])
                ET.SubElement(note_el, "type").text = ev["xml_type"]
                if ev["dotted"]:
                    ET.SubElement(note_el, "dot")
            else:
                for n_i, n_tup in enumerate(ev["chord"]):
                    tie_stop, tie_start = ev["ties"][n_i]
                    s_num, fret = n_tup[0], n_tup[1]
                    art_start = n_tup[3] if len(n_tup) > 3 else None
                    art_stop = n_tup[4] if len(n_tup) > 4 else None
                    note_el = ET.SubElement(measure, "note")
                    if n_i > 0:
                        ET.SubElement(note_el, "chord")
                    midi_pitch = tuning_strings[s_num - 1][1] + fret
                    step_n, alter_n = PITCH_TO_STEP_ALTER[midi_pitch % 12]
                    oct_n = (midi_pitch // 12) - 1

                    p_el = ET.SubElement(note_el, "pitch")
                    ET.SubElement(p_el, "step").text = step_n
                    if alter_n != 0:
                        ET.SubElement(p_el, "alter").text = str(alter_n)
                    ET.SubElement(p_el, "octave").text = str(oct_n)

                    ET.SubElement(note_el, "duration").text = str(ev["units"])
                    if tie_stop:
                        ET.SubElement(note_el, "tie", type="stop")
                    if tie_start:
                        ET.SubElement(note_el, "tie", type="start")

                    ET.SubElement(note_el, "type").text = ev["xml_type"]
                    if ev["dotted"]:
                        ET.SubElement(note_el, "dot")

                    notations = ET.SubElement(note_el, "notations")
                    if tie_stop:
                        ET.SubElement(notations, "tied", type="stop")
                    if tie_start:
                        ET.SubElement(notations, "tied", type="start")
                    if not tie_start and art_start in ("sl_up", "sl_down"):
                        ET.SubElement(notations, "slide", type="start", number="1")
                    if not tie_stop and art_stop in ("sl_up", "sl_down"):
                        ET.SubElement(notations, "slide", type="stop", number="1")
                    tech = ET.SubElement(notations, "technical")
                    ET.SubElement(tech, "string").text = str(s_num)
                    ET.SubElement(tech, "fret").text = str(fret)
                    if not tie_start and art_start == "h":
                        ET.SubElement(tech, "hammer-on", type="start", number="1").text = "H"
                    elif not tie_start and art_start == "p":
                        ET.SubElement(tech, "pull-off", type="start", number="1").text = "P"
                    if not tie_stop and art_stop == "h":
                        ET.SubElement(tech, "hammer-on", type="stop", number="1")
                    elif not tie_stop and art_stop == "p":
                        ET.SubElement(tech, "pull-off", type="stop", number="1")

    rough = ET.tostring(score, encoding="utf-8")
    parsed = minidom.parseString(rough)
    return parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def build_score_musicxml(
    treble_slots: dict[int, list[tuple[int, int]]],
    bass_slots: dict[int, list[tuple[int, int]]],
    beats_per_bar: int,
    total_steps: int,
    instrument: str,
    title: str,
    bpm: int,
    display_label: str,
    transpose_cfg: Optional[dict] = None,
    sections: Optional[list[dict]] = None,
) -> str:
    """Genera MusicXML 3.1 standard per Piano (doppio pentagramma), Tromba e Sax (con <transpose>)."""
    subdivisions = getattr(treble_slots, "subdivisions", 4)
    steps_per_bar = beats_per_bar * subdivisions
    is_piano = instrument == "piano"
    sec_map = _sections_by_bar(sections)

    score = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = f"{title} ({display_label})"

    part_list = ET.SubElement(score, "part-list")
    sp = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(sp, "part-name").text = display_label

    part = ET.SubElement(score, "part", id="P1")

    def append_staff_events(measure, slot_map, bar_start, staff_num: Optional[int], voice_num: str):
        events = _decompose_bar_events(slot_map, bar_start, steps_per_bar, dur_index=1)
        for ev in events:
            if ev["kind"] == "rest":
                note_el = ET.SubElement(measure, "note")
                ET.SubElement(note_el, "rest")
                ET.SubElement(note_el, "duration").text = str(ev["units"])
                ET.SubElement(note_el, "voice").text = voice_num
                ET.SubElement(note_el, "type").text = ev["xml_type"]
                if ev["dotted"]:
                    ET.SubElement(note_el, "dot")
                if staff_num is not None:
                    ET.SubElement(note_el, "staff").text = str(staff_num)
            else:
                for n_i, (midi_pitch, _) in enumerate(ev["chord"]):
                    tie_stop, tie_start = ev["ties"][n_i]
                    note_el = ET.SubElement(measure, "note")
                    if n_i > 0:
                        ET.SubElement(note_el, "chord")
                    step_n, alter_n = PITCH_TO_STEP_ALTER[midi_pitch % 12]
                    oct_n = (midi_pitch // 12) - 1

                    p_el = ET.SubElement(note_el, "pitch")
                    ET.SubElement(p_el, "step").text = step_n
                    if alter_n != 0:
                        ET.SubElement(p_el, "alter").text = str(alter_n)
                    ET.SubElement(p_el, "octave").text = str(oct_n)

                    ET.SubElement(note_el, "duration").text = str(ev["units"])
                    if tie_stop:
                        ET.SubElement(note_el, "tie", type="stop")
                    if tie_start:
                        ET.SubElement(note_el, "tie", type="start")

                    ET.SubElement(note_el, "voice").text = voice_num
                    ET.SubElement(note_el, "type").text = ev["xml_type"]
                    if ev["dotted"]:
                        ET.SubElement(note_el, "dot")
                    if staff_num is not None:
                        ET.SubElement(note_el, "staff").text = str(staff_num)

                    if tie_stop or tie_start:
                        notations = ET.SubElement(note_el, "notations")
                        if tie_stop:
                            ET.SubElement(notations, "tied", type="stop")
                        if tie_start:
                            ET.SubElement(notations, "tied", type="start")

    for m_idx, bar_start in enumerate(range(0, total_steps, steps_per_bar), start=1):
        measure = ET.SubElement(part, "measure", number=str(m_idx))
        if (m_idx - 1) in sec_map:
            s_dir = ET.SubElement(measure, "direction", placement="above")
            s_dt = ET.SubElement(s_dir, "direction-type")
            ET.SubElement(s_dt, "rehearsal").text = sec_map[m_idx - 1]

        if m_idx == 1:
            attrs = ET.SubElement(measure, "attributes")
            ET.SubElement(attrs, "divisions").text = str(subdivisions)
            key = ET.SubElement(attrs, "key")
            ET.SubElement(key, "fifths").text = "0"
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(beats_per_bar)
            ET.SubElement(time_el, "beat-type").text = "4"

            if is_piano:
                ET.SubElement(attrs, "staves").text = "2"
                c1 = ET.SubElement(attrs, "clef", number="1")
                ET.SubElement(c1, "sign").text = "G"
                ET.SubElement(c1, "line").text = "2"
                c2 = ET.SubElement(attrs, "clef", number="2")
                ET.SubElement(c2, "sign").text = "F"
                ET.SubElement(c2, "line").text = "4"
            else:
                c1 = ET.SubElement(attrs, "clef")
                ET.SubElement(c1, "sign").text = "G"
                ET.SubElement(c1, "line").text = "2"

            if transpose_cfg and (transpose_cfg.get("xml_chromatic", 0) != 0 or transpose_cfg.get("xml_octave", 0) != 0):
                tr = ET.SubElement(attrs, "transpose")
                ET.SubElement(tr, "diatonic").text = str(transpose_cfg.get("xml_diatonic", 0))
                ET.SubElement(tr, "chromatic").text = str(transpose_cfg.get("xml_chromatic", 0))
                if transpose_cfg.get("xml_octave", 0) != 0:
                    ET.SubElement(tr, "octave-change").text = str(transpose_cfg["xml_octave"])

        _append_xml_tempos(measure,treble_slots,bar_start,steps_per_bar,bpm)

        if is_piano:
            append_staff_events(measure, treble_slots, bar_start, staff_num=1, voice_num="1")
            backup = ET.SubElement(measure, "backup")
            ET.SubElement(backup, "duration").text = str(steps_per_bar)
            append_staff_events(measure, bass_slots, bar_start, staff_num=2, voice_num="2")
        else:
            append_staff_events(measure, treble_slots, bar_start, staff_num=None, voice_num="1")

    rough = ET.tostring(score, encoding="utf-8")
    parsed = minidom.parseString(rough)
    return parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")
