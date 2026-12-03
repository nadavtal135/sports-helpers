"""A long squat session is split into sets at rests of 15 s or more."""

import pytest

from squat.sets import group_sets


def rep(n, start, ascent=0.8, status="completed", length=2.5):
    return {"rep": n if status == "completed" else None, "attempt": n, "status": status,
            "start_s": start, "end_s": start + length, "descent_s": 0.9, "ascent_s": ascent}


def test_one_set_is_not_split():
    assert group_sets([rep(i, 3 * i) for i in range(1, 9)]) == []
    assert group_sets([]) == []


def test_three_sets_with_rests():
    rows = ([rep(i, 3.0 * i, ascent=0.8 + 0.05 * i) for i in range(1, 6)]               # 3-17.5 s
            + [rep(6, 60.0), rep(7, 63.0), rep(8, 66.0, status="incomplete"), rep(9, 69.0, ascent=1.1)]
            + [rep(10, 120.0), rep(11, 123.0)])
    sets = group_sets(rows)
    assert [s["set"] for s in sets] == [1, 2, 3]
    assert [s["completed_reps"] for s in sets] == [5, 3, 2]
    assert [s["attempts"] for s in sets] == [5, 4, 2]
    assert sets[0]["rest_before_s"] is None
    assert sets[1]["rest_before_s"] == pytest.approx(60.0 - 17.5) and sets[2]["rest_before_s"] == pytest.approx(48.5)
    assert sets[0]["ascent_change_s"] == pytest.approx(0.2)                  # 0.85 -> 1.05: slowing
    assert sets[1]["ascent_change_s"] == pytest.approx(0.3)
    assert sets[1]["reps"] == [6, 7, 9]
    assert (sets[0]["start_s"], sets[0]["end_s"]) == (3.0, 17.5)


def test_short_pause_stays_in_the_set_and_threshold_is_adjustable():
    rows = [rep(1, 0.0), rep(2, 3.0), rep(3, 15.0)]                          # 9.5 s pause
    assert group_sets(rows) == []
    assert len(group_sets(rows, rest_s=8.0)) == 2


def test_sample_session_is_one_set(tmp_path):
    from running.src.cache import Cache
    from squat import pipeline, sample, settings
    clip = sample.make_sample(tmp_path / "squat.mp4")
    r = pipeline.run(clip, tmp_path / "out", settings=settings.Settings(), gateway=settings.Gateway(),
                     provider=sample.FixtureProvider(), cache=Cache(tmp_path / "cache"))
    assert r["sets"] == [] and r["summary"]["sets"] == 1
