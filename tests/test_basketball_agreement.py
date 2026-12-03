"""How the automatic calls compare with the owner's marks: per job and across jobs."""

import json

from basketball import evaluate, review

RESULT = {"stats": {}, "shots": [
    {"shot": 1, "result": "make", "reason": "", "release_s": 2.7},
    {"shot": 2, "result": "miss", "reason": "never came down through the rim", "release_s": 10.6},
    {"shot": 3, "result": "unknown", "reason": "ball lost at the rim", "release_s": 18.3},
    {"shot": 4, "result": "unknown", "reason": "possible non-shot", "release_s": 20.2, "counted": False},
    {"shot": 5, "result": "make", "reason": "", "release_s": 25.9},
]}


def test_agreement_counts_and_confusion():
    marks = {"1": "make", "2": "make", "3": "make", "4": "not_a_shot"}
    added = [{"id": 1, "time_s": 33.4, "outcome": "make"}]
    a = review.apply(RESULT, marks, added)["agreement"]
    assert (a["marked"], a["agreed"], a["wrong"], a["unknown_resolved"], a["added"]) == (4, 2, 1, 1, 1)
    assert a["confusion"] == {"make": {"make": 1}, "miss": {"make": 1}, "unknown": {"make": 1},
                              "not_a_shot": {"not_a_shot": 1}}
    assert "agreement" not in review.apply(RESULT, {}, [])                     # nothing reviewed


def _job(root, name, marks, added=(), sport="basketball"):
    d = root / "jobs" / name
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"sport": sport, "upload": {"filename": f"{name}.mp4"}}))
    (d / "result.json").write_text(json.dumps(RESULT))
    if marks:
        (d / review.FILE).write_text(json.dumps(marks))
    if added:
        (d / review.ADDED_FILE).write_text(json.dumps(list(added)))


def test_report_over_all_reviewed_jobs(tmp_path, capsys):
    _job(tmp_path, "gym", {"1": "make", "2": "make"}, [{"id": 1, "time_s": 40.7, "outcome": "make"}])
    _job(tmp_path, "night", {"3": "miss", "5": "make"})
    _job(tmp_path, "unreviewed", {})
    _job(tmp_path, "squatjob", {"1": "make"}, sport="squat")
    rows = evaluate.jobs_reviewed(tmp_path)
    assert [r["filename"] for r in rows] == ["gym.mp4", "night.mp4"]
    t = evaluate.total(rows)
    assert (t["marked"], t["agreed"], t["wrong"], t["unknown_resolved"], t["added"]) == (4, 2, 1, 1, 1)
    assert evaluate.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "The app agreed with you on 2 of 4 marked shots (50%)" in out and "missed 1 shot(s)" in out
    assert evaluate.main([str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total"]["marked"] == 4


def test_report_without_reviews(tmp_path, capsys):
    assert evaluate.main([str(tmp_path)]) == 0
    assert "No reviewed basketball jobs yet" in capsys.readouterr().out
