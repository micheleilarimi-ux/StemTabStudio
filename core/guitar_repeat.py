"""Conservative detection of repeated multi-measure phrases in a 4/4 grid.

This is diagnostic only: a similar accompaniment is not permission to copy
notes from another section. Reference direction requires musical confirmation.
Empty measures cannot establish similarity; only overlapping pitched activity
and variation of the bass contour distinguish a phrase from a static chord.
"""
from bisect import bisect_right, bisect_left


def describe(notes, times):
    """One pitch set per eighth; measure pitch occupancy, not MIDI velocities."""
    count=(len(times)-1)//16
    cells=[set() for _ in range(count*8)]
    if not cells:return []
    boundaries=times[:count*16+1:2]
    for s,d,p,_ in notes:
        e=s+d
        i=max(0,bisect_right(boundaries,s)-1)
        while i<len(cells) and boundaries[i]<e:
            a,b=boundaries[i:i+2]
            if min(b,e)-max(a,s)>.22*(b-a):cells[i].add(p)
            i+=1
    return [tuple(frozenset(x) for x in cells[i:i+8]) for i in range(0,len(cells),8)]


def similarity(a,b):
    pairs=[(x,y) for x,y in zip(a,b) if x or y]
    if not pairs:return None
    n=len(pairs)
    root=sum(bool(x and y and min(x)==min(y)) for x,y in pairs)/n
    harmonic=sum(len(x&y)/len(x|y) for x,y in pairs)/n
    cover=sum(bool(x and y) for x,y in pairs)/n
    return root,harmonic,cover


def find_repeated_phrases(notes,times):
    """Find separated matching runs (3–12 bars) with harmonic variation.

    Pairs with an empty measure, a different meter/phase or static harmony do
    not qualify. Only report candidates; never delete/copy an attack here.
    Numbers in output refer to actual grid measures, one-based.
    """
    bars=describe(notes,times); n=len(bars)
    if n<6:return []
    # Attack density distinguishes sustained chords from a rhythmic riff
    # with the same harmonic occupation. Count simultaneous notes once.
    attack_cells=[set() for _ in bars]
    for s,_,_,_ in notes:
        k=max(0,min(len(times)-1,bisect_left(times,s)))
        if k and abs(times[k-1]-s)<abs(times[k]-s):k-=1
        if k//16<n:attack_cells[k//16].add(k%16)
    def density(i,j):
        a,b=len(attack_cells[i]),len(attack_cells[j])
        return min(a,b)/max(a,b) if max(a,b) else 0
    candidates=[]
    # Bound cost on long live performances. No overlapping candidates, and
    # first compare all feasible offsets up to 256 bars (over 15 min at 60 BPM).
    for gap in range(3,min(n,257)):
        run=[]
        def finish():
            if len(run)<3:return
            # Split exceptionally long runs only for display and runtime bounds.
            for k in range(0,len(run),12):
                zone=run[k:k+12]
                if len(zone)<3:continue
                left=zone[0][0];length=len(zone);right=left+gap
                if length>gap:continue
                roots={min(p) for bar in bars[left:left+length] for p in bar if p}
                if len(roots)<3:continue
                # The repeated phrase must include some musical change and a
                # meaningful difference, not just identical material.
                a=[p for bar in bars[left:left+length] for p in bar]
                b=[p for bar in bars[right:right+length] for p in bar]
                root,harm,cover=similarity(a,b)
                if not (root>=.78 and harm>=.58 and cover>=.85):continue
                candidates.append(dict(type='repeat_phrase',first=[left+1,left+length],second=[right+1,right+length],
                    overlap=round(harm,3),root_match=round(root,3),active_match=round(cover,3),
                    different_bars=[left+j+1 for j in range(length) if bars[left+j]!=bars[right+j]],status='review'))
        for i in range(n-gap):
            sim=similarity(bars[i],bars[i+gap])
            if sim and sim[0]>=.65 and sim[1]>=.46 and sim[2]>=.66 and density(i,i+gap)>=.40:
                if len(run)==gap:finish();run=[]
                run.append((i,sim))
            elif run:finish();run=[]
        if run:finish()
    # Prefer long, high-scoring runs over slight shifts of a possible match.
    ranked=sorted(candidates,key=lambda x:(-(x['first'][1]-x['first'][0]+1),-x['root_match'],-x['overlap'],x['first'][0]))
    result=[]
    for x in ranked:
        if not x['different_bars']:continue
        def overlaps(r,s):return max(r[0],s[0])<=min(r[1],s[1])
        if any(overlaps(x['first'],y['first']) and overlaps(x['second'],y['second']) for y in result):continue
        result.append(x)
        if len(result)>=8:break
    return result


def copy_confirmed_phrase(slots, first, second, length, steps_per_bar):
    """Explicitly approved copy in score coordinates, not model inference.

    All arguments are zero-based, apart from length and steps_per_bar.
    Existing notes crossing a destination edge are clipped at that edge;
    preserve their portions outside the approved region. Source notes are
    clipped to the approved source region. No changes to the time grid.
    """
    if min(first,second)<0 or length<1 or steps_per_bar<1:raise ValueError('Intervallo non valido')
    a,b=first*steps_per_bar,(first+length)*steps_per_bar
    x,y=second*steps_per_bar,(second+length)*steps_per_bar
    if max(a,x)<min(b,y):raise ValueError('Frasi sovrapposte')
    if getattr(slots,'grid',None) is not None and max(b,y)>len(slots.grid):raise ValueError('Oltre la griglia')
    rows=[(s,n) for s,ns in slots.items() for n in ns]
    result=[]
    for s,n in rows:
        e=s+n[2]
        if e<=x or s>=y:result.append((s,n))
        else:
            if s<x:result.append((s,(*n[:2],x-s,*n[3:])))
            if e>y:result.append((y,(*n[:2],e-y,*n[3:])))
        if min(e,b)>max(s,a):
            start,end=max(s,a),min(e,b)
            result.append((start-a+x,(*n[:2],end-start,*n[3:])))
    slots.clear()
    if hasattr(slots,"_interval_cache"):del slots._interval_cache
    for s,n in sorted(result,key=lambda row:(row[0],row[1][0])):slots.setdefault(s,[]).append(n)
