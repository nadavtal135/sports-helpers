"""The running pipeline: video -> poses -> gait -> annotated video, charts, exports.

Adapted from jeremyipark/vision-demos ``running/main.py`` (Apache-2.0, commit
c06cfb78ccd8e2c63629222695aac710fe4c199c). Modifications: a function with
explicit settings, provider and cache instead of a script over a mutated
``config``; content-hash cache keys; trimming with source-frame offsets in all
outputs; progress/cancel callbacks; user-facing warnings; no console UI and no
timing/metrics files.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .settings import PIPELINE_VERSION, Gateway, Settings
from .src import gait, pose, render, video
from .src.cache import Cache
from .src.pose_clip import Cancelled, check_cancelled, prepare


def _noop(*_a, **_k):
    return None


def run(source: Path, out_dir: Path, *, settings: Settings, gateway: Gateway, provider,
        cache: Cache, trim_start: float = 0.0, trim_end: float | None = None,
        progress=_noop, cancelled=lambda: False) -> dict:
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_tmp"
    tmp.mkdir(exist_ok=True)

    clip = prepare(source, settings=settings, gateway=gateway, provider=provider, cache=cache,
                   trim_start=trim_start, trim_end=trim_end, subject="runner",
                   progress=progress, cancelled=cancelled)
    info, frames, offset = clip.info, clip.frames, clip.offset
    fps, n = info.fps, info.n_frames

    progress("analyze", 0.0, "Finding foot strikes")
    analysis = gait.analyze(frames, fps, n, settings=settings, aspect=info.width / info.height)
    notices = warnings_for(analysis, n, fps)
    check_cancelled(cancelled)

    progress("render", 0.0, "Rendering the annotated video")
    kp = pose.keypoints(frames, n, info.width, info.height)
    raw_mp4 = tmp / "_raw.mp4"
    render.render(info, kp=kp, analysis=analysis, dst=raw_mp4, settings=settings,
                  progress=lambda f: progress("render", f, "Rendering the annotated video"),
                  cancelled=cancelled)
    check_cancelled(cancelled)
    out_video = out_dir / "running_annotated.mp4"
    video.encode_h264(raw_mp4, out_video, crf=settings.output_crf)
    progress("export", 0.0, "Writing charts and exports")
    render.plot_clearance(analysis, out_dir / "clearance.png", offset=offset)

    meta = {**clip.meta, "sport": "running", "pipeline_version": PIPELINE_VERSION,
            "signal": gait.signal_config(settings), "seconds": round(time.perf_counter() - t_start, 2)}
    files = write_exports(analysis, out_dir, offset=offset, meta=meta, notices=notices,
                          video_seconds=info.duration)
    rows = [_step_row(s, offset, fps) for s in analysis.steps]
    start_s = offset / fps
    windows = cadence_windows(rows, start_s, start_s + n / fps)
    if windows:
        with (out_dir / "cadence_windows.csv").open("w", newline="") as fh:
            out = csv.writer(fh)
            cols = ["start_s", "end_s", "steps", "strides", "cadence_spm", "contact_s",
                    "contact_left_s", "contact_right_s", "contact_asymmetry_pct"]
            out.writerow([{"contact_s": "contact_proxy_s", "contact_left_s": "contact_proxy_left_s",
                           "contact_right_s": "contact_proxy_right_s"}.get(c, c) for c in cols])
            for w in windows:
                out.writerow(["" if w[c] is None else w[c] for c in cols])
        files.append("cadence_windows.csv")
    shutil.rmtree(tmp, ignore_errors=True)
    progress("export", 1.0, "Done")
    summary = analysis.summary()
    summary.pop("steps_detail", None)
    return {"sport": "running", "summary": summary, "warnings": notices,
            "windows": windows, "windows_summary": windows_summary(windows),
            "files": ["running_annotated.mp4", "clearance.png", *files],
            "steps": [_step_row(s, offset, fps) for s in analysis.steps],
            "chart": chart_data(analysis, offset),
            "meta": meta}


def warnings_for(a: gait.GaitAnalysis, n: int, fps: float) -> list[str]:
    q = a.warnings
    out = []
    for foot in q["absent_feet"]:
        out.append(f"The {foot} leg was tracked on only {q['ankle_coverage'][foot]:.0%} of frames "
                   "and is left out. Film from the side with both ankles visible.")
    if a.cadence_confidence == "none":
        out.append("No complete same-foot stride was measured, so there is no cadence. "
                   "Use a longer clip of steady running.")
    elif a.cadence_confidence == "low":
        out.append(f"Cadence rests on only {a.stride_count} stride(s); treat it as low confidence.")
    gaps = sum(q["frames_in_long_gaps"][f] for f in a.present)
    if gaps:
        out.append(f"{gaps / fps:.1f}s of leg tracking was lost (gaps longer than "
                   f"{q['max_interp_gap_frames']} frames are not filled in). Strides across "
                   f"those gaps are not measured ({q['intervals_dropped_for_gaps']} dropped).")
    if q["untimed_strikes"]:
        out.append(f"{q['untimed_strikes']} stance(s) were cut off by a gap or the clip end: "
                   "counted, but not timed.")
    if q.get("irregular_intervals_dropped"):
        out.append(f"{q['irregular_intervals_dropped']} stride/step interval(s) far from the runner's "
                   "usual rhythm were left out (a pause, a walk, or a missed strike). Trimming the clip "
                   "to steady running gives the cleanest numbers.")
    if q["consecutive_same_foot_strikes"]:
        out.append(f"{q['consecutive_same_foot_strikes']} strike(s) on the other foot were missed; "
                   "the affected step intervals are left out.")
    if q["implausible_stance_flexion_frames"]:
        out.append(f"{q['implausible_stance_flexion_frames']} frame(s) show a planted knee bent past "
                   "the plausible limit, often a left/right keypoint swap. Check the knee values.")
    if q["heading_disagrees_with_facing"]:
        out.append("Direction of travel disagrees with the way the body faces; the pose may be "
                   "flipped.")
    if a.count < 4:
        out.append("Very few foot strikes were detected. Is the runner side-on with both ankles visible?")
    return out


def _step_row(s, offset: int, fps: float) -> dict:
    d = s.as_dict()
    shift = offset / fps
    for k in ("time", "mid_stance", "peak_time"):
        if d.get(k) is not None and np.isfinite(d[k]):
            d[k] = round(d[k] + shift, 4)
    d["source_frame"] = s.frame + offset
    for k, v in list(d.items()):
        if isinstance(v, float) and not np.isfinite(v):
            d[k] = None
    return d


def chart_data(a: gait.GaitAnalysis, offset: int, max_points: int = 1500) -> dict:
    step = max(1, a.n_frames // max_points)
    shift = offset / a.fps

    def series(values):
        return [None if not np.isfinite(v) else round(float(v), 4) for v in values[::step]]

    return {"time": [round(t + shift, 3) for t in a.times[::step]],
            "clearance": {f: series(a.clearance[f]) for f in gait.FEET},
            "cadence": series(a.cadence_live),
            "contact_level": round(a.contact_level, 4)}


def window_seconds(duration_s: float) -> float | None:
    """The window for cadence over time: 60 s from a 3-minute clip, 30 s from 90 s,
    none for shorter clips (the overall figures say it all)."""
    if duration_s >= 180:
        return 60.0
    if duration_s >= 90:
        return 30.0
    return None


def cadence_windows(rows: list[dict], start_s: float, end_s: float, *, min_strides: int = 3) -> list[dict]:
    """Cadence and contact per fixed window of a long clip, from the step rows.

    Each same-foot stride counts in the window holding its mid-stance; cadence is
    120 / mean stride there, the same rule as the overall figure, and is left out
    (None) with fewer than *min_strides* strides (a pause, a tracking gap). Times are
    seconds in the original clip."""
    width = window_seconds(end_s - start_s)
    if width is None:
        return []
    out = []
    w0 = start_s
    while w0 < end_s - 1e-6:
        w1 = min(end_s, w0 + width)
        inside = [r for r in rows if r.get("mid_stance") is not None and w0 <= r["mid_stance"] < w1]
        strides = [r["stride_seconds"] for r in inside if r.get("stride_seconds")]
        contact = [r["contact_seconds"] for r in inside if r.get("contact_seconds")]
        cadence = round(120.0 / float(np.mean(strides)), 1) if len(strides) >= min_strides else None
        per_foot = {}
        for foot in ("left", "right"):
            c = [r["contact_seconds"] for r in inside if r.get("foot") == foot and r.get("contact_seconds")]
            per_foot[foot] = round(float(np.mean(c)), 3) if len(c) >= min_strides else None
        left, right = per_foot["left"], per_foot["right"]
        # Contact asymmetry: |L - R| / mean(L, R), in percent; a common fatigue/imbalance cue.
        asym = (round(100 * abs(left - right) / ((left + right) / 2), 1)
                if left and right else None)
        out.append({"start_s": round(w0, 2), "end_s": round(w1, 2), "steps": len(inside),
                    "strides": len(strides), "cadence_spm": cadence,
                    "contact_s": round(float(np.mean(contact)), 3) if contact else None,
                    "contact_left_s": left, "contact_right_s": right, "contact_asymmetry_pct": asym})
        w0 = w1
    # A short tail (under half a window) is too little to compare: it is left out.
    if len(out) >= 2 and out[-1]["end_s"] - out[-1]["start_s"] < width / 2:
        out.pop()
    return out


def windows_summary(windows: list[dict]) -> dict | None:
    """First vs last measured window: how much the cadence drifted over the clip."""
    measured = [w for w in windows if w["cadence_spm"] is not None]
    if len(measured) < 2:
        return None
    first, last = measured[0], measured[-1]
    return {"first_spm": first["cadence_spm"], "last_spm": last["cadence_spm"],
            "change_spm": round(last["cadence_spm"] - first["cadence_spm"], 1),
            "window_s": round(first["end_s"] - first["start_s"], 1)}


def write_exports(a: gait.GaitAnalysis, out_dir: Path, *, offset: int, meta: dict,
                  notices: list[str], video_seconds: float) -> list[str]:
    fps = a.fps
    with (out_dir / "steps.csv").open("w", newline="") as fh:
        rows = [_step_row(s, offset, fps) for s in a.steps]
        cols = ["number", "foot", "time", "source_frame", "mid_stance", "step_interval",
                "stride_seconds", "contact_seconds", "peak_clearance", "knee_flexion_deg",
                "knee_sample_offset_ms"]
        out = csv.writer(fh)
        out.writerow([{"time": "strike_s", "mid_stance": "mid_stance_s",
                       "knee_flexion_deg": "knee_flexion_projected_deg",
                       "contact_seconds": "contact_proxy_s",
                       "peak_clearance": "peak_clearance_leg_lengths"}.get(c, c) for c in cols])
        for r in rows:
            out.writerow(["" if r.get(c) is None else r.get(c) for c in cols])
    with (out_dir / "frames.csv").open("w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["frame", "source_frame", "t_s", "clearance_left", "clearance_right",
                      "observed_left", "observed_right", "knee_left_projected_deg",
                      "knee_right_projected_deg", "cadence_spm"])

        def v(x, d=4):
            return "" if not np.isfinite(x) else round(float(x), d)

        for k in range(a.n_frames):
            out.writerow([k, k + offset, round((k + offset) / fps, 4),
                          v(a.clearance["left"][k]), v(a.clearance["right"][k]),
                          bool(a.observed["left"][k]), bool(a.observed["right"][k]),
                          v(a.knee_flexion["left"][k], 1), v(a.knee_flexion["right"][k], 1),
                          v(a.cadence_live[k], 1)])
    summary = a.summary()
    summary["steps_detail"] = [_step_row(s, offset, fps) for s in a.steps]
    (out_dir / "gait.json").write_text(json.dumps({
        **summary,
        "warnings": notices,
        "notes": {
            "cadence": "120 / mean same-foot stride seconds.",
            "knee": "Projected 2D knee flexion near foot strike; not an anatomical measurement.",
            "contact": "Time the ankle spends under the clearance threshold: a proxy for contact.",
            "not_measured": "COCO-17 has no heel or toe keypoints: no heel/forefoot strike "
                            "classification, pronation, or treadmill speed.",
            "times": "Seconds in the original uploaded clip.",
        },
        "leg_length_frame_heights": round(a.leg_length, 5),
        "frame_aspect": round(a.frame_aspect, 5),
        "contact_level_leg_lengths": round(a.contact_level, 5),
        "meta": meta,
        "series": a.series(),
    }, indent=1, allow_nan=False, default=lambda o: None))
    (out_dir / "summary.txt").write_text(gait.summary_text(
        a, video_seconds=video_seconds))
    return ["steps.csv", "frames.csv", "gait.json", "summary.txt"]
