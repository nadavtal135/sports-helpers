"""The owner's own calls on shots, kept next to the automatic ones.

No model gets every shot right. The owner can mark a shot "make", "miss" or
"not_a_shot" (or clear the mark). Marks are saved with the job (review.json) and
applied when results are served: each shot keeps its automatic call as
``auto_result``/``auto_reason`` and gets ``reviewed`` (the mark, or None); its
``result`` is the mark when there is one. Stats are recomputed from the final
results: a shot marked "not_a_shot" leaves attempts and FG%; unknown shots are
still excluded from FG%, as everywhere else. A shot the analysis did not count
(``counted`` False: "possible non-shot: ball stayed with the player") is counted
once the owner marks it make or miss.

The owner can also add a shot the model missed entirely: a time in the clip and
make/miss, saved in added_shots.json. Added shots appear in the list as "added
by you" (``added`` True, ``added_id``), count in attempts and FG%, and are marked
in shots_reviewed.csv. Pure functions, no I/O except the explicit load/save/CSV
helpers.
"""

from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path

OUTCOMES = ("make", "miss", "not_a_shot")
FILE = "review.json"
ADDED_FILE = "added_shots.json"
ADDED_OUTCOMES = ("make", "miss")
CSV = "shots_reviewed.csv"


def load(job_dir: Path) -> dict[str, str]:
    path = job_dir / FILE
    try:
        data = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError):
        return {}
    return {str(k): v for k, v in data.items() if v in OUTCOMES}


def set_mark(job_dir: Path, shot: int, outcome: str | None, shot_numbers: list[int]) -> dict:
    """Save one mark (None clears it); returns all marks. Raises ValueError if invalid."""
    if shot not in shot_numbers:
        raise ValueError(f"no shot {shot} in this job")
    if outcome is not None and outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES} or empty")
    marks = load(job_dir)
    if outcome is None:
        marks.pop(str(shot), None)
    else:
        marks[str(shot)] = outcome
    tmp = job_dir / (FILE + ".partial")
    tmp.write_text(json.dumps(marks, indent=1, sort_keys=True))
    tmp.replace(job_dir / FILE)
    return marks


def _write(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


def load_added(job_dir: Path) -> list[dict]:
    """The owner's added shots, ``[{"id", "time_s", "outcome"}]`` in time order."""
    path = job_dir / ADDED_FILE
    try:
        data = json.loads(path.read_text()) if path.is_file() else []
    except (OSError, ValueError):
        return []
    out = []
    for d in data if isinstance(data, list) else []:
        try:
            item = {"id": int(d["id"]), "time_s": float(d["time_s"]), "outcome": d["outcome"]}
        except (KeyError, TypeError, ValueError):
            continue
        if item["outcome"] in ADDED_OUTCOMES and math.isfinite(item["time_s"]):
            out.append(item)
    return sorted(out, key=lambda d: (d["time_s"], d["id"]))


def add_shot(job_dir: Path, time_s, outcome: str, *, start_s: float = 0.0,
             end_s: float | None = None) -> list[dict]:
    """Save one shot the model missed; returns all added shots. Raises ValueError if invalid.

    *time_s* is seconds in the original clip; it must lie in ``[start_s, end_s]``
    (the analysed part of the clip) when those are known.
    """
    try:
        time_s = float(time_s)
    except (TypeError, ValueError):
        raise ValueError("time must be a number of seconds") from None
    if not math.isfinite(time_s) or time_s < start_s or (end_s is not None and time_s > end_s):
        span = f"{start_s:g}-{end_s:g} s" if end_s is not None else f"at least {start_s:g} s"
        raise ValueError(f"time must be within the analysed clip ({span})")
    if outcome not in ADDED_OUTCOMES:
        raise ValueError(f"outcome must be one of {ADDED_OUTCOMES}")
    added = load_added(job_dir)
    added.append({"id": max((d["id"] for d in added), default=0) + 1,
                  "time_s": round(time_s, 2), "outcome": outcome})
    _write(job_dir / ADDED_FILE, added)
    return load_added(job_dir)


def remove_added(job_dir: Path, added_id: int) -> list[dict]:
    """Remove one added shot by id; returns the rest. Raises ValueError if there is none."""
    added = load_added(job_dir)
    rest = [d for d in added if d["id"] != added_id]
    if len(rest) == len(added):
        raise ValueError(f"no added shot {added_id} in this job")
    _write(job_dir / ADDED_FILE, rest)
    return rest


def clip_span(result: dict) -> tuple[float, float | None]:
    """``(start_s, end_s)`` of the analysed part of the clip, in original-clip seconds."""
    meta = result.get("meta") or {}
    start = float((meta.get("trim") or {}).get("start_s") or 0.0)
    video = meta.get("analysis_video") or {}
    if video.get("n_frames") and video.get("fps"):
        return start, round(start + video["n_frames"] / video["fps"], 3)
    return start, None


def _counts(s: dict) -> bool:
    if s["result"] == "not_a_shot":
        return False
    return s.get("counted", True) or s.get("reviewed") in ("make", "miss")


def tally(shots: list[dict]) -> dict:
    """Makes, misses, unknown and FG% over the final results (not-a-shot excluded, and
    an uncounted possible non-shot excluded until the owner marks it make or miss)."""
    counted = [s for s in shots if _counts(s)]
    makes = sum(1 for s in counted if s["result"] == "make")
    misses = sum(1 for s in counted if s["result"] == "miss")
    unknown = sum(1 for s in counted if s["result"] == "unknown")
    judged = makes + misses
    return {"attempts": len(counted), "makes": makes, "misses": misses, "unknown": unknown,
            "judged": judged, "fg_pct": round(makes / judged, 4) if judged else None,
            "fg_denominator": "makes + misses (unknown shots excluded)",
            "reviewed": sum(1 for s in shots if s.get("reviewed")),
            "marked_not_a_shot": sum(1 for s in shots if s["result"] == "not_a_shot"),
            "possible_non_shots": sum(1 for s in shots if s["result"] != "not_a_shot"
                                      and not _counts(s)),
            "added_by_you": sum(1 for s in shots if s.get("added"))}


def apply(result: dict, marks: dict[str, str], added: list[dict] | None = None) -> dict:
    """A copy of a basketball *result* with the owner's marks and added shots applied.

    Added shots are merged into ``shots`` by time (``shot`` None, ``added`` True);
    the automatic shots keep their numbers.
    """
    out = copy.deepcopy(result)
    for s in out.get("shots") or []:
        s.setdefault("auto_result", s["result"])
        s.setdefault("auto_reason", s.get("reason", ""))
        mark = marks.get(str(s["shot"]))
        s["reviewed"] = mark
        s["result"] = mark if mark else s["auto_result"]
    if added:
        rows = [{"shot": None, "added": True, "added_id": d["id"], "result": d["outcome"],
                 "auto_result": None, "auto_reason": "", "reviewed": d["outcome"],
                 "reason": "added by you", "release_s": d["time_s"], "hands_up_s": d["time_s"],
                 "evidence": [f"added by you at {d['time_s']:.2f} s: the analysis did not find "
                              "this shot"], "counted": True}
                for d in added]
        auto = out.get("shots") or []
        key = lambda s: (s["release_s"] if s.get("release_s") is not None else float("inf"))
        out["shots"] = sorted(auto + rows, key=key)    # stable: auto order kept on ties
    if marks or added:
        out["auto_stats"] = result.get("stats")
        out["stats"] = tally(out["shots"])
        out["agreement"] = agreement(out["shots"])
    return out


def _auto_call(s: dict) -> str:
    """The automatic call as the owner would name it: make, miss, unknown, or not_a_shot for
    a possible non-shot the analysis did not count."""
    auto = s.get("auto_result", s["result"])
    if auto == "unknown" and s.get("counted") is False:
        return "not_a_shot"
    return auto


def agreement(shots: list[dict]) -> dict:
    """How the automatic calls compare with the owner's marks (applied *shots*).

    ``marked``: shots the owner marked; ``agreed``: the mark equals the automatic call;
    ``wrong``: the app said make, miss or not-a-shot and the owner said otherwise;
    ``unknown_resolved``: the app said unknown and the owner decided; ``added``: shots the
    app did not find at all; ``confusion``: {automatic call: {owner's call: count}}."""
    out = {"marked": 0, "agreed": 0, "wrong": 0, "unknown_resolved": 0, "added": 0, "confusion": {}}
    for s in shots:
        if s.get("added"):
            out["added"] += 1
            continue
        mark = s.get("reviewed")
        if not mark:
            continue
        auto = _auto_call(s)
        out["marked"] += 1
        out["confusion"].setdefault(auto, {}).setdefault(mark, 0)
        out["confusion"][auto][mark] += 1
        if auto == mark:
            out["agreed"] += 1
        elif auto == "unknown":
            out["unknown_resolved"] += 1
        else:
            out["wrong"] += 1
    return out


def write_csv(out_dir: Path, result: dict) -> str:
    """``shots_reviewed.csv``: the automatic and the owner's call side by side. Shots the
    owner added have ``added_by_you`` = yes and no automatic call."""
    with (out_dir / CSV).open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shot", "release_s", "auto_result", "auto_reason", "reviewed_result",
                    "final_result", "added_by_you", "counted"])
        for s in result.get("shots") or []:
            added = bool(s.get("added"))
            w.writerow(["" if added else s["shot"], s.get("release_s"),
                        "" if added else s.get("auto_result", s["result"]),
                        "" if added else s.get("auto_reason", s.get("reason", "")),
                        s.get("reviewed") or "", s["result"], "yes" if added else "",
                        "yes" if _counts(s) else "no"])
    return CSV
