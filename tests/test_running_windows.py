"""Cadence over time on a long run: per-window cadence from the step rows."""

import pytest

from running.pipeline import cadence_windows, window_seconds, windows_summary


def rows_for(duration_s, stride_at, start_s=0.0):
    """Alternating feet; each step's stride is the same-foot interval *stride_at(t)*."""
    rows, t, foot = [], start_s + 0.2, "left"
    while t < start_s + duration_s:
        stride = stride_at(t)
        rows.append({"foot": foot, "mid_stance": round(t, 3), "stride_seconds": stride,
                     "contact_seconds": 0.25})
        t += stride / 2
        foot = "right" if foot == "left" else "left"
    return rows


def test_window_length_follows_the_clip_length():
    assert window_seconds(60) is None and window_seconds(89.9) is None
    assert window_seconds(90) == 30.0 and window_seconds(179) == 30.0
    assert window_seconds(180) == 60.0 and window_seconds(1200) == 60.0
    assert cadence_windows(rows_for(60, lambda t: 0.7), 0, 60) == []


def test_drifting_cadence_shows_per_window():
    # A runner slowing from 180 to 160 spm over 5 minutes (stride 120/spm seconds).
    spm = lambda t: 180 - 20 * t / 300
    windows = cadence_windows(rows_for(300, lambda t: 120 / spm(t)), 0, 300)
    assert [(w["start_s"], w["end_s"]) for w in windows] == [(0, 60), (60, 120), (120, 180), (180, 240), (240, 300)]
    cad = [w["cadence_spm"] for w in windows]
    assert cad == sorted(cad, reverse=True) and cad[0] == pytest.approx(178, abs=1) and cad[-1] == pytest.approx(162, abs=1)
    s = windows_summary(windows)
    assert s["change_spm"] == pytest.approx(-16, abs=1.5) and s["window_s"] == 60
    assert all(w["contact_s"] == 0.25 for w in windows)


def test_pause_is_not_measured_and_short_tail_is_left_out():
    rows = [r for r in rows_for(200, lambda t: 0.7) if not 60 <= r["mid_stance"] < 120]   # stopped
    windows = cadence_windows(rows, 0, 200)
    assert [w["end_s"] for w in windows] == [60, 120, 180]                 # the 20 s tail is left out
    assert windows[1]["strides"] < 3 and windows[1]["cadence_spm"] is None
    assert windows[0]["cadence_spm"] is not None and windows[2]["cadence_spm"] is not None
    gap = cadence_windows(rows_for(200, lambda t: 0.7), 0, 200)
    assert all(w["cadence_spm"] == pytest.approx(120 / 0.7, abs=0.1) for w in gap)
    assert windows_summary([{**gap[0], "cadence_spm": None}, gap[1]]) is None   # one measured window


def test_trimmed_clip_windows_are_in_original_clip_seconds():
    windows = cadence_windows(rows_for(120, lambda t: 0.7, start_s=30), 30, 150)
    assert windows[0]["start_s"] == 30 and windows[-1]["end_s"] == 150


def test_left_right_contact_and_asymmetry_per_window():
    rows = rows_for(200, lambda t: 0.7)
    for r in rows:   # the right foot spends longer on the ground in the second minute
        r["contact_seconds"] = 0.25 if r["foot"] == "left" or r["mid_stance"] < 60 else 0.30
    windows = cadence_windows(rows, 0, 200)
    assert (windows[0]["contact_left_s"], windows[0]["contact_right_s"]) == (0.25, 0.25)
    assert windows[0]["contact_asymmetry_pct"] == 0.0
    assert windows[1]["contact_right_s"] == 0.30
    assert windows[1]["contact_asymmetry_pct"] == pytest.approx(100 * 0.05 / 0.275, abs=0.1)
    no_left = [r for r in rows if r["foot"] == "right"]
    assert cadence_windows(no_left, 0, 200)[0]["contact_asymmetry_pct"] is None
