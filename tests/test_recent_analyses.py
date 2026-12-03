"""Earlier analyses are listed on the home screen, can be opened again and deleted, and
how long they are kept is a setting. No network."""

import os
import shutil
import time
from pathlib import Path

import pytest

from webapp import jobs


def _wait(client, job_id):
    for _ in range(360):
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            return st
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_headlines_summarize_each_sport():
    assert jobs.headline("basketball", {"stats": {"attempts": 5, "makes": 3, "misses": 1, "unknown": 1,
                                                  "fg_pct": 0.75}}) == "5 shots: 3 makes, 1 misses, 1 unknown, 75% FG"
    assert jobs.headline("running", {"summary": {"cadence_spm": 172.04, "steps": 28}}) == "172 spm cadence, 28 foot strikes"
    assert "not measurable" in jobs.headline("running", {"summary": {"cadence_spm": None, "steps": 3}})
    assert jobs.headline("squat", {"reps": [{"status": "completed"}] * 3 + [{"status": "partial"}]}) == \
        "3 completed rep(s) of 4 found"
    assert jobs.headline("standing_jump", {"attempts": [{"status": "confirmed"}, {"status": "partial"}]}) == \
        "2 jump(s), 1 with takeoff and landing seen"
    assert jobs.headline("squat", None) == "" and jobs.headline("basketball", {"stats": None}) == "0 shots: 0 makes, 0 misses"


def test_list_open_and_delete_through_the_api(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    monkeypatch.setenv("SPORTS_HELPERS_MODE", "fixture")
    from fastapi.testclient import TestClient

    from webapp import server
    with TestClient(server.app) as client:
        assert client.get("/api/jobs").json()["jobs"] == []
        ids = []
        for sport in ("running", "squat"):
            up = client.post(f"/api/samples/{sport}").json()
            job = client.post("/api/jobs", json={"upload_id": up["id"], "sport": sport}).json()
            assert _wait(client, job["id"])["status"] == "completed"
            ids.append(job["id"])
        listing = client.get("/api/jobs").json()
        assert listing["keep_days"] == 7
        rows = listing["jobs"]
        assert [r["id"] for r in rows] == ids[::-1]                     # newest first
        assert rows[0]["sport_name"] == "Squat Analysis" and rows[0]["filename"] == "squat_sample.mp4"
        assert "completed rep" in rows[0]["headline"] and "spm" in rows[1]["headline"]
        assert rows[1]["clip_seconds"] > 2
        assert client.get(f"/api/jobs/{ids[0]}/result").status_code == 200   # opening it again
        assert client.delete(f"/api/jobs/{ids[0]}").json() == {"deleted": ids[0]}
        assert [r["id"] for r in client.get("/api/jobs").json()["jobs"]] == [ids[1]]
        assert client.get(f"/api/jobs/{ids[0]}").status_code == 404
        assert not (tmp_path / "jobs" / ids[0]).exists()
        assert client.delete(f"/api/jobs/{ids[0]}").status_code == 404


def test_running_job_cannot_be_deleted(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    m = jobs.JobManager()
    job = jobs.Job(id="a" * 32, sport="running", upload_id="u", provider="fixture", status="running")
    m.jobs[job.id] = job
    with pytest.raises(ValueError, match="Cancel"):
        m.delete(job.id)
    with pytest.raises(KeyError):
        m.delete("b" * 32)


def test_swept_or_removed_folders_drop_out_of_the_list(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    m = jobs.JobManager()
    job = jobs.Job(id="c" * 32, sport="squat", upload_id="u", provider="fixture", status="completed")
    m.folder(job.id).mkdir(parents=True)
    m.jobs[job.id] = job
    assert [r["id"] for r in m.recent()] == [job.id]
    shutil.rmtree(m.folder(job.id))
    assert m.recent() == [] and job.id not in m.jobs


def test_how_long_analyses_are_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    old = tmp_path / "jobs" / "old"
    new = tmp_path / "jobs" / "new"
    for d in (old, new):
        d.mkdir(parents=True)
    ten_days = time.time() - 10 * 86400
    os.utime(old, (ten_days, ten_days))
    monkeypatch.setattr(jobs, "KEEP_DAYS", 0.0)
    jobs.sweep_old()
    assert old.exists() and new.exists()                     # 0: keep everything
    monkeypatch.setattr(jobs, "KEEP_DAYS", 30.0)
    jobs.sweep_old()
    assert old.exists()
    monkeypatch.setattr(jobs, "KEEP_DAYS", 7.0)
    jobs.sweep_old()
    assert not old.exists() and new.exists()


pw = pytest.importorskip("playwright.sync_api")


def test_recent_analyses_on_the_home_screen(fixture_url):
    with pw.sync_playwright() as playwright:
        executable = shutil.which("chromium") or playwright.chromium.executable_path
        if not Path(executable).is_file():
            pytest.skip("Install Chromium with python -m playwright install chromium")
        browser = playwright.chromium.launch(executable_path=executable, args=["--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1140, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(20000)
        page.goto(fixture_url)
        pw.expect(page.locator("#recent")).to_be_hidden()          # nothing analyzed yet
        page.get_by_role("button", name="Running").click()
        page.locator("#use-sample").click()
        pw.expect(page.locator("#clip-info")).to_contain_text("running_sample", timeout=90000)
        page.get_by_role("button", name="Analyze", exact=True).click()
        pw.expect(page.locator("#tiles")).to_contain_text("Cadence", timeout=120000)
        assert page.title() == "✓ Results ready · Sports Helpers"        # seen from another tab
        page.get_by_role("button", name="New analysis").click()
        assert page.title() == "Sports Helpers"
        recent = page.locator("#recent")
        pw.expect(recent).to_be_visible()
        pw.expect(recent).to_contain_text("Running · running_sample.mp4")
        pw.expect(recent).to_contain_text("spm cadence")
        pw.expect(recent).to_contain_text("Kept on this computer for 7 days")
        # A fresh visit (no job in the URL) can open it again.
        page.goto(fixture_url)
        page.locator("#recent").get_by_role("button", name="Open").click()
        pw.expect(page.locator("#tiles")).to_contain_text("Cadence")
        assert "#job=" in page.url
        page.get_by_role("button", name="New analysis").click()
        page.once("dialog", lambda d: d.accept())
        page.locator("#recent").get_by_role("button", name="Delete this analysis").click()
        pw.expect(page.locator("#recent")).to_be_hidden()
        assert not errors
        browser.close()


def test_progress_reports_elapsed_time_and_a_rough_estimate():
    job = jobs.Job(id="e" * 32, sport="running", upload_id="u", provider="fixture")
    assert job.timing() == {"elapsed_s": None, "eta_s": None}            # still queued
    job.status, job.started, job.stage, job.fraction = "running", 1000.0, "pose", 0.5
    # running: convert 0.10 + half of pose (0.40) -> 30% done after 60 s -> 140 s left
    t = job.timing(now=1060.0)
    assert t["elapsed_s"] == 60.0 and t["eta_s"] == pytest.approx(140, abs=1)
    job.stage, job.fraction = "convert", 0.2                              # 2%: too early to say
    assert job.timing(now=1005.0)["eta_s"] is None
    job.status, job.finished = "completed", 1200.0
    assert job.timing(now=5000.0) == {"elapsed_s": 200.0, "eta_s": None}
    assert {"elapsed_s", "eta_s"} <= set(job.public())
    old = {k: v for k, v in jobs.asdict(job).items() if k != "started"}   # status.json from before
    assert jobs.Job(**old).started is None
