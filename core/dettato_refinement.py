"""Conservative notation-only duration repair for monophonic Dettato bass.
No note creation/deletion, pitch changes, onset shifts or audio modification.
"""
def options_for_engine(options, engine):
    out=dict(options or {})
    out['dettato_bass_refinement']=str(engine or '').lower().startswith('dettato') and out.get('dettato_bass_refinement',True)
    out['muscriptor_riff_engine']=str(engine or '').strip().lower()=='muscriptor large'
    return out


def refine_bass_durations(slots, grid, beats_per_bar):
    q=grid.subdivisions
    times=list(grid)+[grid.end_time]
    attacks=sorted(slots)
    attack_index={s:i for i,s in enumerate(attacks)}
    changed=0
    for s,nxt in zip(attacks,attacks[1:]):
        notes=slots[s]
        if len(notes)!=1: continue
        n=notes[0]; end=s+n[2]; interval=nxt-s; gap=nxt-end
        # Only regular eighth/quarter (or dotted eighth) spacing; never bridge
        # longer rests, barlines, fast ornaments or very staccato notes.
        if interval not in (q//2,3*q//4,q): continue
        if not (0<gap<=q//4 and n[2]>=0.65*interval): continue
        if (s//(q*beats_per_bar)) != ((nxt-1)//(q*beats_per_bar)): continue
        if times[nxt]-times[end] > .105: continue
        # Require a nearby attack interval of the same size, an elementary
        # local pattern check rather than enforcing a song-wide template.
        idx=attack_index[s]
        adjacent=[]
        if idx>0: adjacent.append(s-attacks[idx-1])
        if idx+2<len(attacks): adjacent.append(attacks[idx+2]-nxt)
        if interval not in adjacent: continue
        slots[s]=[n[:2]+(interval,)+n[3:]]
        changed+=1
    return changed
