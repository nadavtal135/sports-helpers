"""Standing Jump Analysis is offered on the home screen, a fresh copy of the UI always
reaches the browser, and the jump results show knee bend at takeoff and landing (or say
why it could not be determined).

A branch that split from main before PR #10 showed Basketball, Running and Squat but no
Standing Jump; a browser could also keep an old copy of the page after an update."""

import shutil
from pathlib import Path

import pytest

import run

pw = pytest.importorskip("playwright.sync_api")


def test_ui_files_are_revalidated_and_api_lists_the_jump(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    monkeypatch.setenv("SPORTS_HELPERS_MODE", "fixture")
    from fastapi.testclient import TestClient

    from webapp import server
    with TestClient(server.app) as client:
        for path in ("/", "/app.js", "/jump-review.js", "/index.html"):
            assert client.get(path).headers.get("cache-control") == "no-cache", path
        assert "cache-control" not in client.get("/api/config").headers
        assert "standing_jump" in client.get("/api/config").json()["sports"]
        assert 'data-sport="standing_jump"' in client.get("/").text


def test_launcher_reports_its_version_and_spots_another_copy():
    assert run.version()                                  # branch @ commit, or "unknown ..."
    assert run.running_elsewhere("127.0.0.1", 9) is None  # nothing listens on the discard port


def test_jump_option_visible_and_results_show_knee_bend(fixture_url):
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
        names = page.locator(".sport strong").all_inner_texts()
        assert names == ["Basketball", "Running", "Squat Analysis", "Standing Jump Analysis"]
        jump = page.get_by_role("button", name="Standing Jump Analysis")
        pw.expect(jump).to_be_visible()
        pw.expect(jump).to_be_enabled()
        jump.click()
        page.locator("#use-sample").click()          # generated on first use: can take a while
        pw.expect(page.locator("#clip-info")).to_contain_text("standing_jump_sample", timeout=90000)
        page.get_by_role("button", name="Analyze", exact=True).click()
        pw.expect(page.get_by_role("heading", name="Standing jump technique review")).to_be_visible(timeout=90000)
        rows = page.locator("#timeline .rep-event")
        pw.expect(rows).to_have_count(4)
        first = rows.nth(0)
        for label in ("Preparation · lowest dip", "Takeoff", "Flight", "Landing · First contact"):
            pw.expect(first.locator(".phase-strip")).to_contain_text(label)
        pw.expect(first.locator("[data-knee]")).to_contain_text("takeoff 12°")
        pw.expect(first.locator("[data-knee]")).to_contain_text("22° at first contact → 82° at the deepest bend (+60°)")
        # Attempt 4: the feet are hidden at landing, so the landing knee bend is flagged.
        last = rows.nth(3)
        pw.expect(last.locator(".missing-phase").filter(has_text="First contact")).to_contain_text("Unavailable")
        pw.expect(last.locator("[data-knee]")).to_contain_text("landing not determined (phase not visible in the clip)")
        pw.expect(last.locator("[data-knee]")).to_have_class("knee-bend quality-note")
        names = [f.inner_text() for f in page.locator("#downloads a").all()]
        assert "standing_jump_annotated.mp4" in names
        assert not errors
        browser.close()
