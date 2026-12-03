"""A hands-up with no release is reported as a possible non-shot (not an attempt), and the
owner can add a shot the analysis missed. No network.

Night-court clip (768x432, 30 fps; hoop center (370, 100), 40 px wide), 20.2 s: hands up
at 20.233 s (pose release), ball in the hands at head height 20.1-20.7 s (x 166-199,
y 146-189), not seen at 20.8 s, at the hip at 20.9 s, in the hands at chest height
21.0-21.1 s (x 228-249, y 238-247), then dribbled. The ball never left towards the hoop.
"""

import csv
import io
import time
import zipfile

import numpy as np
import pytest

from basketball import review, settings
from basketball.src.hoop import Hoop
from basketball.src.shots import Shot, ball_stayed, mark_ball_stayed, tally

FPS = 30.0
N = 800
HOOP = Hoop(cx=370.0, cy=100.0, left=350.0, right=390.0, top=94.0, net_bottom=135.0,
            score=0.9, frame=0)


def F(t):
    return int(round(t * FPS))


def night_202(*, back_in_hands=True):
    x, y, d = (np.full(N, np.nan) for _ in range(3))
    held = {20.1: (199, 189), 20.2: (191, 170), 20.3: (181, 155), 20.4: (172, 148),
            20.5: (168, 146), 20.6: (166, 150), 20.7: (170, 160)}
    if back_in_hands:
        held.update({21.0: (229, 247), 21.05: (238, 243), 21.1: (249, 238)})
    for t, (px, py) in held.items():
        f = F(t)
        x[f], y[f], d[f] = px, py, 19.0
    f = F(20.9)
    x[f], y[f], d[f] = 205, 300, 19.0                         # at the hip, away from the wrists
    return x, y, d


def wrists_for(x, y):
    w = np.full((N, 2, 2), np.nan)
    for f in np.flatnonzero(np.isfinite(x)):
        if f != F(20.9):
            w[f] = [(x[f] - 6, y[f] + 8), (x[f] + 6, y[f] + 8)]
    return w


def shot(made=None, method="pose"):
    s = Shot(number=3, start=F(20.233), end=F(20.7), release=F(20.5), set_frame=F(20.1),
             elbow_set=np.nan, elbow_release=np.nan, release_method=method)
    s.made, s.reason = made, "ball lost before it could reach the rim"
    return s


def check(s, x, y, d):
    return ball_stayed(s, x, y, d, wrists_for(x, y), HOOP, FPS, window_s=1.0, reach=1.5)


def test_hands_up_with_the_ball_back_in_the_hands_is_a_possible_non_shot():
    x, y, d = night_202()
    s = shot()
    evidence = check(s, x, y, d)
    assert evidence is not None
    assert any("back in the hands" in e for e in evidence)
    mark_ball_stayed(s, evidence)
    assert s.made is None and not s.counted
    assert s.reason == "possible non-shot: ball stayed with the player"
    assert s.summary(FPS)["counted"] is False
    assert any("judge alone: unknown" in e for e in s.evidence)        # nothing hidden


def test_real_shot_whose_ball_is_not_back_in_the_hands_is_left_alone():
    x, y, d = night_202(back_in_hands=False)
    assert check(shot(), x, y, d) is None


def test_ball_seen_above_the_rim_in_between_is_left_alone():
    x, y, d = night_202()
    f = F(20.8)
    x[f], y[f], d[f] = 300, 60, 19.0                                   # over the rim line
    assert check(shot(), x, y, d) is None


def test_only_unknown_pose_release_shots_are_checked():
    x, y, d = night_202()
    assert check(shot(made=False), x, y, d) is None                    # a judged miss stays
    assert check(shot(made=True), x, y, d) is None
    assert check(shot(method="ball"), x, y, d) is None                 # the ball was seen leaving


def test_possible_non_shot_is_listed_but_not_an_attempt():
    made = Shot(number=1, start=0, end=5, release=3, set_frame=0, elbow_set=np.nan,
                elbow_release=np.nan, made=True)
    stayed = shot()
    mark_ball_stayed(stayed, ["ball back in the hands"])
    st = tally([made, stayed])
    assert (st["attempts"], st["makes"], st["unknown"], st["possible_non_shots"]) == (1, 1, 0, 1)
    assert st["fg_pct"] == 1.0


def test_check_is_a_named_setting_on_by_default():
    s = settings.Settings()
    assert s.pose_hold_check is True and s.pose_hold_window_seconds == pytest.approx(1.0)


# ── review: the owner's marks and added shots ─────────────────────────────────

RESULT = {
    "meta": {"trim": {"start_s": 0.0}, "analysis_video": {"fps": 30.0, "n_frames": 1371}},
    "stats": {"attempts": 4},
    "shots": [
        {"shot": 1, "result": "make", "reason": "through the net", "release_s": 6.2, "counted": True},
        {"shot": 2, "result": "miss", "reason": "off the rim", "release_s": 17.7, "counted": True},
        {"shot": 3, "result": "unknown", "reason": "possible non-shot: ball stayed with the player",
         "release_s": 20.5, "counted": False},
        {"shot": 4, "result": "make", "reason": "through the net", "release_s": 30.6, "counted": True},
    ]}


def test_possible_non_shot_counts_only_once_marked():
    out = review.apply(RESULT, {}, [])
    st = review.tally(out["shots"])
    assert (st["attempts"], st["unknown"], st["possible_non_shots"]) == (3, 0, 1)
    marked = review.tally(review.apply(RESULT, {"3": "miss"})["shots"])
    assert (marked["attempts"], marked["misses"], marked["possible_non_shots"]) == (4, 2, 0)
    not_shot = review.tally(review.apply(RESULT, {"3": "not_a_shot"})["shots"])
    assert (not_shot["attempts"], not_shot["possible_non_shots"]) == (3, 0)


def test_add_and_remove_a_missed_shot(tmp_path):
    start, end = review.clip_span(RESULT)
    assert (start, end) == (0.0, 45.7)
    for bad_time, bad_outcome in ((50.0, "make"), (-1, "make"), ("soon", "make"), (12.0, "unknown")):
        with pytest.raises(ValueError):
            review.add_shot(tmp_path, bad_time, bad_outcome, start_s=start, end_s=end)
    review.add_shot(tmp_path, 25.94, "make", start_s=start, end_s=end)
    added = review.add_shot(tmp_path, 12.0, "miss", start_s=start, end_s=end)
    assert [(a["time_s"], a["outcome"]) for a in added] == [(12.0, "miss"), (25.94, "make")]
    out = review.apply(RESULT, {"3": "make"}, added)
    times = [s["release_s"] for s in out["shots"]]
    assert times == sorted(times) and len(out["shots"]) == 6
    assert [s["shot"] for s in out["shots"] if not s.get("added")] == [1, 2, 3, 4]   # numbers kept
    new = [s for s in out["shots"] if s.get("added")]
    assert all(s["reason"] == "added by you" and s["shot"] is None for s in new)
    st = out["stats"]
    assert (st["attempts"], st["makes"], st["misses"], st["added_by_you"]) == (6, 4, 2, 2)
    assert st["fg_pct"] == round(4 / 6, 4)
    name = review.write_csv(tmp_path, out)
    rows = list(csv.DictReader((tmp_path / name).open()))
    assert [r["added_by_you"] for r in rows] == ["", "yes", "", "", "yes", ""]
    assert rows[1]["final_result"] == "miss" and rows[1]["shot"] == "" and rows[1]["auto_result"] == ""
    assert rows[3]["counted"] == "yes"                                  # shot 3, marked make
    rest = review.remove_added(tmp_path, added[0]["id"])
    assert [a["time_s"] for a in rest] == [25.94]
    with pytest.raises(ValueError):
        review.remove_added(tmp_path, 99)
    assert review.apply(RESULT, {}, None)["shots"] == review.apply(RESULT, {}, [])["shots"]


def test_bad_added_shots_file_is_ignored(tmp_path):
    (tmp_path / review.ADDED_FILE).write_text("not json")
    assert review.load_added(tmp_path) == []
    (tmp_path / review.ADDED_FILE).write_text('[{"id": 1, "time_s": 3, "outcome": "swish"}, {"id": 2}]')
    assert review.load_added(tmp_path) == []


# ── through the web API ───────────────────────────────────────────────────────

def _sample_job(client):
    up = client.post("/api/samples/basketball").json()
    job = client.post("/api/jobs", json={"upload_id": up["id"], "sport": "basketball"}).json()
    for _ in range(360):
        st = client.get(f"/api/jobs/{job['id']}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.5)
    assert st["status"] == "completed", st
    return job["id"]


def test_added_shots_through_the_web_api(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    monkeypatch.setenv("SPORTS_HELPERS_MODE", "fixture")
    from fastapi.testclient import TestClient

    from webapp import server
    with TestClient(server.app) as client:
        job = _sample_job(client)
        before = client.get(f"/api/jobs/{job}/result").json()["stats"]
        res = client.post(f"/api/jobs/{job}/added-shots", json={"time_s": 13.4, "outcome": "make"})
        assert res.status_code == 200, res.text
        after = res.json()
        assert after["stats"]["attempts"] == before["attempts"] + 1
        assert after["stats"]["makes"] == before["makes"] + 1 and after["stats"]["added_by_you"] == 1
        added = next(s for s in after["shots"] if s.get("added"))
        assert added["release_s"] == 13.4 and added["reason"] == "added by you"
        csv_text = client.get(f"/api/jobs/{job}/files/shots_reviewed.csv").text
        assert "added_by_you" in csv_text and ",yes," in csv_text
        z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{job}/bundle.zip").content))
        assert "shots_reviewed.csv" in z.namelist()
        for body in ({"time_s": 999, "outcome": "make"}, {"time_s": 3, "outcome": "unknown"},
                     {"time_s": "x", "outcome": "miss"}, {"outcome": "miss"}):
            assert client.post(f"/api/jobs/{job}/added-shots", json=body).status_code == 400
        # The existing review API is unchanged and works next to added shots.
        assert client.post(f"/api/jobs/{job}/shot-review", json={"shot": 1, "outcome": "miss"}).status_code == 200
        gone = client.delete(f"/api/jobs/{job}/added-shots/{added['added_id']}")
        assert gone.status_code == 200 and not any(s.get("added") for s in gone.json()["shots"])
        assert client.delete(f"/api/jobs/{job}/added-shots/{added['added_id']}").status_code == 404
