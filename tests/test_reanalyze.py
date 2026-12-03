"""Change settings and analyze again: the same clip, trim and settings come back on the
setup screen; settings that are not on the form (a rim fixed by hand) are kept."""

import shutil
from pathlib import Path

import pytest

from basketball.src import synthetic

pw = pytest.importorskip("playwright.sync_api")


def test_change_settings_and_analyze_again(fixture_url):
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
        page.get_by_role("button", name="Basketball").click()
        page.locator("#use-sample").click()
        pw.expect(page.locator("#clip-info")).to_contain_text("basketball_sample", timeout=90000)
        page.locator("#settings [name=player_height_m]").fill("1.9")
        page.locator("#trim-start").fill("0.5")
        page.get_by_role("button", name="Analyze", exact=True).click()
        pw.expect(page.locator("#tiles")).to_contain_text("Shots found", timeout=120000)
        first = page.url.split("#job=")[1]
        # Fix the rim by hand through the API (the picker has its own test), then open that job.
        rim = f"{synthetic.RIM_CX},{synthetic.RIM_CY},{synthetic.RIM_W}"
        fixed = page.request.post(f"{fixture_url}/api/jobs/{first}/rerun",
                                  data={"settings": {"rim_override": rim}}).json()
        page.goto(f"{fixture_url}/#job={fixed['id']}")
        page.reload()                                       # a changed #job= alone does not reload
        pw.expect(page.locator("#warnings")).to_contain_text("The rim was set by you", timeout=120000)

        page.get_by_role("button", name="Change settings and analyze again").click()
        pw.expect(page.locator("#step-setup")).to_be_visible()
        pw.expect(page.locator("#step-results")).to_be_hidden()
        pw.expect(page.locator("#clip-info")).to_contain_text("basketball_sample")
        pw.expect(page.locator("#settings [name=player_height_m]")).to_have_value("1.9")
        pw.expect(page.locator("#trim-start")).to_have_value("0.5")
        page.locator("#settings [name=shooting_hand]").select_option("left")
        page.get_by_role("button", name="Analyze", exact=True).click()
        page.wait_for_function("location.hash.startsWith('#job=')")
        pw.expect(page.locator("#step-results")).to_be_visible(timeout=120000)
        new = page.url.split("#job=")[1]
        assert new not in (first, fixed["id"])
        spec = page.request.get(f"{fixture_url}/api/jobs/{new}/spec").json()
        assert spec["settings"]["shooting_hand"] == "left"
        assert spec["settings"]["player_height_m"] == "1.9"
        assert spec["settings"]["rim_override"] == rim                    # carried, not on the form
        assert spec["trim_start"] == 0.5
        assert not errors
        browser.close()


def test_spec_endpoint_says_when_the_upload_is_gone(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    from fastapi.testclient import TestClient

    from webapp import jobs, server
    job = jobs.Job(id="f" * 32, sport="squat", upload_id="gone", provider="fixture", status="completed")
    server.manager.jobs[job.id] = job
    try:
        with TestClient(server.app) as client:
            spec = client.get(f"/api/jobs/{job.id}/spec").json()
            assert spec["upload"] is None and spec["sport"] == "squat"
            assert client.get(f"/api/jobs/{'1' * 32}/spec").status_code == 404
    finally:
        server.manager.jobs.pop(job.id, None)
