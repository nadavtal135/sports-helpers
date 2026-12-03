"""Progress over time: each finished analysis of the owner's own clips leaves its key
numbers in data/history.jsonl (kept after the job folders are swept), and the home
screen shows a trend per analysis. No network."""

import json
import shutil
from pathlib import Path

import pytest

from webapp import jobs


def test_metrics_per_sport():
    assert jobs.history_metrics("basketball", {"stats": {"attempts": 5, "makes": 3, "misses": 1,
                                                         "fg_pct": 0.75}}) == \
        {"attempts": 5, "makes": 3, "misses": 1, "fg_pct": 75.0}
    assert jobs.history_metrics("running", {"summary": {"cadence_spm": 172.0, "mean_step_seconds": 0.349,
                                                        "steps": 28}})["cadence_spm"] == 172.0
    reps = [{"status": "completed", "torso_lean_at_bottom_deg": v, "descent_s": 0.8, "ascent_s": a}
            for v, a in ((30.0, 0.7), (33.0, 0.8), (35.0, 0.9))] + [{"status": "partial"}]
    squat = jobs.history_metrics("squat", {"reps": reps})
    assert squat == {"completed_reps": 3, "torso_lean_deg": 33.0, "descent_s": 0.8, "ascent_s": 0.8}
    jump = jobs.history_metrics("standing_jump", {"attempts": [
        {"metrics": {"flight_time_estimate_s": 0.45, "landing_bend_deg": 50.0}},
        {"metrics": {"flight_time_estimate_s": 0.50, "landing_bend_deg": None}},
        {"metrics": {"flight_time_estimate_s": None, "landing_bend_deg": 60.0}}]})
    assert jump == {"attempts": 3, "flight_time_s": 0.475, "landing_bend_deg": 55.0}
    assert jobs.history_metrics("squat", None) == {}
    assert jobs.history_metrics("squat", {"reps": []})["torso_lean_deg"] is None


def _job(i, sport="basketball", provider="vlmrun", created=1000.0):
    return jobs.Job(id=f"{i:032x}", sport=sport, upload_id="u", provider=provider, status="completed",
                    created=created)


def _bb(fg):
    return {"stats": {"attempts": 10, "makes": round(fg * 10), "misses": 10 - round(fg * 10), "fg_pct": fg}}


def test_record_skips_samples_and_keeps_order(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    jobs.record_history(_job(1, created=300.0), _bb(0.7), "c.mp4")
    jobs.record_history(_job(2, created=100.0), _bb(0.5), "a.mp4")
    jobs.record_history(_job(3, provider="fixture"), _bb(0.9), "basketball_sample.mp4")
    jobs.record_history(_job(4, sport="running"), {"summary": {"cadence_spm": 170.0}}, "run.mp4")
    h = jobs.history()
    assert [r["metrics"]["fg_pct"] for r in h["basketball"]] == [50.0, 70.0]   # oldest first
    assert [r["filename"] for r in h["basketball"]] == ["a.mp4", "c.mp4"]
    assert list(jobs.history("running")) == ["running"]
    jobs.forget_history(f"{1:032x}")
    assert [r["metrics"]["fg_pct"] for r in jobs.history()["basketball"]] == [50.0]
    (tmp_path / jobs.HISTORY_LOG).write_text("not json\n" + (tmp_path / jobs.HISTORY_LOG).read_text())
    assert len(jobs.history()["basketball"]) == 1                          # bad lines are skipped


def test_history_survives_the_sweep_and_goes_with_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    m = jobs.JobManager()
    job = _job(7)
    m.folder(job.id).mkdir(parents=True)
    m.jobs[job.id] = job
    jobs.record_history(job, _bb(0.6), "x.mp4")
    shutil.rmtree(m.folder(job.id))                                         # swept: still in history
    assert jobs.history()["basketball"][0]["job"] == job.id
    other = _job(8)
    m.folder(other.id).mkdir(parents=True)
    m.jobs[other.id] = other
    jobs.record_history(other, _bb(0.8), "y.mp4")
    m.delete(other.id)                                                      # deleted: gone from it too
    assert [r["job"] for r in jobs.history()["basketball"]] == [job.id]


def test_history_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    from fastapi.testclient import TestClient

    from webapp import server
    jobs.record_history(_job(1), _bb(0.4), "a.mp4")
    with TestClient(server.app) as client:
        body = client.get("/api/history").json()
        assert body["trend"]["basketball"] == {"key": "fg_pct", "label": "FG%", "unit": "%", "decimals": 0}
        assert body["history"]["basketball"][0]["metrics"]["fg_pct"] == 40.0
        assert client.get("/api/history?sport=running").json()["history"] == {}
        assert client.get("/api/history?sport=golf").status_code == 404


pw = pytest.importorskip("playwright.sync_api")


def test_progress_card_on_the_home_screen(fixture_url, tmp_path):
    for i, (fg, at) in enumerate(((0.5, 100.0), (0.6, 200.0), (0.7, 300.0)), 1):
        jobs.record_history(_job(i, created=at), _bb(fg), f"session{i}.mp4")
    jobs.record_history(_job(9, sport="running"), {"summary": {"cadence_spm": 170.0}}, "one.mp4")
    with pw.sync_playwright() as playwright:
        executable = shutil.which("chromium") or playwright.chromium.executable_path
        if not Path(executable).is_file():
            pytest.skip("Install Chromium with python -m playwright install chromium")
        browser = playwright.chromium.launch(executable_path=executable, args=["--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1140, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(fixture_url)
        card = page.locator("#progress")
        pw.expect(card).to_be_visible()
        row = card.locator(".progress-row")
        pw.expect(row).to_have_count(1)                     # running has one point: no trend yet
        pw.expect(row).to_contain_text("Basketball · FG%")
        pw.expect(row).to_contain_text("3 analyses · latest 70% · +20 pts since the first")
        pw.expect(row.locator("svg.spark circle")).to_have_count(3)
        assert not errors
        browser.close()
