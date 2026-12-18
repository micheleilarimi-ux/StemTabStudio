"""Conservative consolidation for a single bass STEM; preserve raw MIDI separately."""
import pretty_midi
from smart_music import distinct_notes

def consolidate(pm):
    tracks=[i for i in pm.instruments if not i.is_drum and 32<=i.program<=39 and i.notes]
    if len(tracks)<2: return False
    notes,_=distinct_notes(tracks,enabled=True)
    merged=pretty_midi.Instrument(33,name='Electric Bass (consolidato)')
    last={}
    for n in sorted(notes,key=lambda n:(n.start,n.pitch,n.end)):
        previous=last.get(n.pitch)
        if previous is not None and previous.end>n.start:
            if n.start-previous.start<.035:
                previous.end=max(previous.end,n.end); continue
            previous.end=n.start
        copy=pretty_midi.Note(n.velocity,n.pitch,n.start,n.end)
        merged.notes.append(copy); last[n.pitch]=copy
    pm.instruments=[merged]
    return True
