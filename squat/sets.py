"""Group a session's reps into sets (new, not in the reference).

Clips can now run 20 minutes, which is several sets with rests between them. A rest of
at least ``rest_s`` seconds between one attempt's end and the next one's start begins a
new set. Per set: attempts, completed reps, median descent and ascent of the completed
reps, and how much the ascent slowed from the set's first to its last completed rep (a
common sign of fatigue). Pure function on the exported rep rows (original-clip seconds).
"""

from __future__ import annotations

from statistics import median


def group_sets(rows: list[dict], *, rest_s: float = 15.0) -> list[dict]:
    """``[set, ...]`` when the reps fall into two or more sets, else ``[]``."""
    timed = sorted((r for r in rows if r.get("start_s") is not None), key=lambda r: r["start_s"])
    groups: list[list[dict]] = []
    for r in timed:
        prev_end = groups[-1][-1].get("end_s") if groups else None
        if not groups or (prev_end is not None and r["start_s"] - prev_end >= rest_s):
            groups.append([r])
        else:
            groups[-1].append(r)
    if len(groups) < 2:
        return []
    out = []
    for i, g in enumerate(groups, 1):
        done = [r for r in g if r.get("status") == "completed"]
        descents = [r["descent_s"] for r in done if r.get("descent_s") is not None]
        ascents = [r["ascent_s"] for r in done if r.get("ascent_s") is not None]
        end = max((r["end_s"] for r in g if r.get("end_s") is not None), default=g[-1]["start_s"])
        prev = groups[i - 2] if i > 1 else None
        prev_end = max((r["end_s"] for r in prev if r.get("end_s") is not None), default=None) if prev else None
        out.append({
            "set": i, "start_s": round(g[0]["start_s"], 2), "end_s": round(end, 2),
            "attempts": len(g), "completed_reps": len(done),
            "rest_before_s": round(g[0]["start_s"] - prev_end, 1) if prev_end is not None else None,
            "median_descent_s": round(median(descents), 2) if descents else None,
            "median_ascent_s": round(median(ascents), 2) if ascents else None,
            "ascent_change_s": round(ascents[-1] - ascents[0], 2) if len(ascents) >= 2 else None,
            "reps": [r.get("rep") for r in done],
        })
    return out
