"""Model cost: each live run's cost is logged, the setup screen estimates the next run
from those logs, and the results show what a run cost. No network, no model calls."""

import json
import shutil
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from webapp import jobs


def test_result_cost_reads_both_shapes():
    assert jobs.result_cost({"meta": {"cost_usd": 0.0812}}) == pytest.approx(0.0812)
    assert jobs.result_cost({"meta": {"cost_usd": {"pose": 0.05, "ball": 0.03, "total": 0.08}}}) == 0.08
    assert jobs.result_cost({"meta": {}}) is None and jobs.result_cost(None) is None


def test_estimate_learns_from_billed_runs_only(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    assert jobs.cost_estimate("basketball", 60) is None              # nothing learned yet
    jobs.record_cost("basketball", 45.7, 0.08)                        # the night-court clip
    jobs.record_cost("basketball", 42.5, 0.0)                         # cached re-run: not logged
    jobs.record_cost("basketball", None, 0.05)                        # unknown length: not logged
    jobs.record_cost("running", 30.0, 0.03)
    est = jobs.cost_estimate("basketball", 600)
    assert est["runs"] == 1 and est["usd"] == pytest.approx(0.08 / 45.7 * 600, abs=1e-3)
    assert est["per_minute"] == pytest.approx(0.08 / 45.7 * 60, abs=1e-3)
    jobs.record_cost("basketball", 60.0, 0.12)
    jobs.record_cost("basketball", 60.0, 1.20)                        # an outlier
    assert jobs.cost_estimate("basketball", 60)["usd"] == pytest.approx(0.12, abs=1e-3)   # median
    assert jobs.cost_estimate("squat", 60) is None
    (tmp_path / jobs.COST_LOG).write_text("garbage\n")
    assert jobs.cost_estimate("basketball", 60) is None


def test_estimate_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    from fastapi.testclient import TestClient

    from webapp import server
    with TestClient(server.app) as client:
        assert client.get("/api/estimate?sport=running&seconds=60").json() == {"estimate": None}
        jobs.record_cost("running", 30.0, 0.03)
        est = client.get("/api/estimate?sport=running&seconds=600").json()["estimate"]
        assert est["usd"] == pytest.approx(0.6)
        assert client.get("/api/estimate?sport=tennis&seconds=60").status_code == 404


pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def live_url(tmp_path, monkeypatch):
    """The app in live mode with a fake key; nothing is analyzed, so no call is made."""
    import uvicorn
    from webapp import server

    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    monkeypatch.setenv("SPORTS_HELPERS_MODE", "live")
    monkeypatch.setenv("VLMRUN_API_KEY", "test-key-not-real")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
        app = uvicorn.Server(uvicorn.Config(server.app, log_level="error"))
        thread = threading.Thread(target=app.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not app.started and time.monotonic() < deadline:
                time.sleep(0.05)
            yield f"http://{host}:{port}"
        finally:
            app.should_exit = True
            thread.join(timeout=10)


def _clip(path: Path, seconds=4, fps=20):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for k in range(seconds * fps):
        img = np.full((120, 160, 3), 40, np.uint8)
        cv2.circle(img, (20 + k, 60), 8, (30, 85, 205), -1)
        out.write(img)
    out.release()
    return path


def test_setup_screen_shows_the_estimate_in_live_mode(live_url, tmp_path):
    with pw.sync_playwright() as playwright:
        executable = shutil.which("chromium") or playwright.chromium.executable_path
        if not Path(executable).is_file():
            pytest.skip("Install Chromium with python -m playwright install chromium")
        browser = playwright.chromium.launch(executable_path=executable, args=["--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1140, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(20000)
        page.goto(live_url)
        pw.expect(page.locator("#upload-limits")).to_contain_text("limited to 20 minutes")
        page.get_by_role("button", name="Running").click()
        page.locator("#file").set_input_files(_clip(tmp_path / "mine.mp4"))
        estimate = page.locator("#cost-estimate")
        pw.expect(estimate).to_contain_text("No cost estimate yet", timeout=60000)
        jobs.record_cost("running", 30.0, 0.03)                       # one earlier billed run
        page.locator("#trim-start").fill("1")
        pw.expect(estimate).to_contain_text("about $0.00 for 3 s")
        pw.expect(estimate).to_contain_text("$0.06 per minute")
        pw.expect(estimate).to_contain_text("last 1 billed run")
        assert not errors
        browser.close()


def test_completed_live_run_is_logged(tmp_path, monkeypatch):
    """The log line written when a live job completes (jobs.JobManager._run)."""
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    m = jobs.JobManager()
    job = jobs.Job(id="d" * 32, sport="squat", upload_id="u", provider="vlmrun", status="running",
                   trim_start=5.0)
    folder = m.folder(job.id)
    folder.mkdir(parents=True)
    (folder / "job.json").write_text(json.dumps({"upload": {"duration": 65.0}}))
    (folder / "result.json").write_text(json.dumps({"meta": {"cost_usd": 0.04}}))
    jobs.record_cost(job.sport, m._clip_seconds(job), jobs.result_cost(m.result(job.id)))
    line = json.loads((tmp_path / jobs.COST_LOG).read_text())
    assert (line["sport"], line["clip_seconds"], line["cost_usd"]) == ("squat", 60.0, 0.04)
