"""One-to-one, same-pitch attack matching; diagnostic, not AI accuracy."""
from collections import defaultdict
from bisect import bisect_left,bisect_right
from statistics import median


def match_notes(reference, score, tolerance=.12):
    by_pitch=defaultdict(list)
    for i,(start,end,pitch,vel) in enumerate(reference):
        by_pitch[pitch].append((start,i))
    for rows in by_pitch.values(): rows.sort()
    candidates=[]
    for j,(start,end,pitch,vel) in enumerate(score):
        rows=by_pitch.get(pitch,[])
        lo=bisect_left(rows,(start-tolerance,-1)); hi=bisect_right(rows,(start+tolerance,len(reference)))
        for time,i in rows[lo:hi]: candidates.append((abs(start-time),j,i))
    used=set(); pairs={}
    for _,j,i in sorted(candidates):
        if j not in pairs and i not in used: pairs[j]=i; used.add(i)
    return pairs


def report(reference,score):
    pairs=match_notes(reference,score)
    starts=[abs(score[j][0]-reference[i][0])*1000 for j,i in pairs.items()]
    ends=[abs(score[j][1]-reference[i][1])*1000 for j,i in pairs.items()]
    durations=[abs((score[j][1]-score[j][0])-(reference[i][1]-reference[i][0]))*1000 for j,i in pairs.items()]
    matched=len(pairs)
    missing=sorted(set(range(len(reference)))-set(pairs.values()))
    return dict(corrected_notes=len(reference),score_attacks=len(score),matched=matched,
        unmatched_corrected=len(reference)-matched,unmatched_score=len(score)-matched,
        retention_pct=round(100*matched/max(1,len(reference)),2),
        median_onset_ms=round(median(starts),2) if starts else None,
        max_onset_ms=round(max(starts),2) if starts else None,
        median_end_ms=round(median(ends),2) if ends else None,
        median_duration_error_ms=round(median(durations),2) if durations else None,
        reference_sustain_sec=round(sum(e-s for s,e,_,_ in reference),3),
        score_sustain_sec=round(sum(e-s for s,e,_,_ in score),3),
        match_tolerance_ms=120,
        unmatched_examples=[dict(start_sec=round(reference[i][0],3),pitch=reference[i][2]) for i in missing[:20]])
