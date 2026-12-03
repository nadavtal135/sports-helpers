"""How the automatic basketball calls compare with your own marks, across all jobs.

    python -m basketball.evaluate            # the app's data folder (data/, or SPORTS_HELPERS_DATA)
    python -m basketball.evaluate path/to/data

Every basketball job you reviewed in the app ("Your call" marks, added shots) is a labelled
clip. This lists, per job and in total, how often the automatic call matched your mark,
which calls were wrong, how many unknowns you resolved and how many shots the app missed,
plus the confusion table (automatic call -> your call). Reads files only; no model calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import review

CALLS = ("make", "miss", "unknown", "not_a_shot")


def jobs_reviewed(data_dir: Path) -> list[dict]:
    """``[{"job", "filename", "agreement"}]`` for every basketball job with a review."""
    out = []
    for folder in sorted((data_dir / "jobs").glob("*")):
        try:
            spec = json.loads((folder / "job.json").read_text())
            result = json.loads((folder / "result.json").read_text())
        except (OSError, ValueError):
            continue
        if spec.get("sport") != "basketball":
            continue
        marks, added = review.load(folder), review.load_added(folder)
        if not marks and not added:
            continue
        applied = review.apply(result, marks, added)
        out.append({"job": folder.name, "filename": (spec.get("upload") or {}).get("filename"),
                    "agreement": applied["agreement"]})
    return out


def total(rows: list[dict]) -> dict:
    keys = ("marked", "agreed", "wrong", "unknown_resolved", "added")
    out = {k: sum(r["agreement"][k] for r in rows) for k in keys}
    confusion: dict = {}
    for r in rows:
        for auto, row in r["agreement"]["confusion"].items():
            for mark, n in row.items():
                confusion.setdefault(auto, {}).setdefault(mark, 0)
                confusion[auto][mark] += n
    out["confusion"] = confusion
    return out


def report(rows: list[dict]) -> str:
    if not rows:
        return ("No reviewed basketball jobs yet. Mark shots with \"Your call\" (or add missed "
                "shots) in the results, then run this again.")
    lines = [f"{'job':<10} {'clip':<28} {'marked':>6} {'agreed':>6} {'wrong':>5} {'unknown':>7} {'missed':>6}"]
    for r in rows:
        a = r["agreement"]
        lines.append(f"{r['job'][:8]:<10} {(r['filename'] or '')[:28]:<28} {a['marked']:>6} {a['agreed']:>6} "
                     f"{a['wrong']:>5} {a['unknown_resolved']:>7} {a['added']:>6}")
    t = total(rows)
    lines.append(f"{'total':<10} {'':<28} {t['marked']:>6} {t['agreed']:>6} {t['wrong']:>5} "
                 f"{t['unknown_resolved']:>7} {t['added']:>6}")
    if t["marked"]:
        lines.append(f"\nThe app agreed with you on {t['agreed']} of {t['marked']} marked shots "
                     f"({100 * t['agreed'] / t['marked']:.0f}%); it called {t['wrong']} wrong, left "
                     f"{t['unknown_resolved']} unknown, and missed {t['added']} shot(s) entirely.")
    lines.append("\nAutomatic call (rows) against your call (columns):")
    lines.append(f"{'':<12}" + "".join(f"{c:>12}" for c in CALLS))
    for auto in CALLS:
        row = t["confusion"].get(auto, {})
        if row:
            lines.append(f"{auto:<12}" + "".join(f"{row.get(c, 0):>12}" for c in CALLS))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default = Path(os.getenv("SPORTS_HELPERS_DATA", Path(__file__).resolve().parent.parent / "data"))
    parser.add_argument("data_dir", nargs="?", type=Path, default=default)
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = parser.parse_args(argv)
    rows = jobs_reviewed(args.data_dir)
    print(json.dumps({"jobs": rows, "total": total(rows)}, indent=2) if args.json else report(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
