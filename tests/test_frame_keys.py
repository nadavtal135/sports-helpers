"""Arrow keys step the result video by one frame."""

import shutil
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")


def _browser(playwright):
    executable = shutil.which("chromium") or playwright.chromium.executable_path
    if not Path(executable).is_file():
        pytest.skip("Install Chromium with python -m playwright install chromium")
    return playwright.chromium.launch(executable_path=executable, args=["--disable-dev-shm-usage"])


def _analyze(page, url, sport, name, ready):
    page.goto(url)
    page.get_by_role("button", name=name).click()
    page.locator("#use-sample").click()
    pw.expect(page.locator("#clip-info")).to_contain_text(f"{sport}_sample", timeout=90000)
    page.get_by_role("button", name="Analyze", exact=True).click()
    pw.expect(ready(page)).to_be_visible(timeout=120000)


def test_arrow_keys_step_the_running_video(fixture_url):
    with pw.sync_playwright() as playwright:
        browser = _browser(playwright)
        page = browser.new_page(viewport={"width": 1140, "height": 900})
        page.set_default_timeout(20000)
        _analyze(page, fixture_url, "running", "Running", lambda p: p.locator("#tiles"))
        page.wait_for_function("document.getElementById('result-video').duration > 0")
        page.evaluate("document.getElementById('result-video').currentTime = 2")
        page.wait_for_function("Math.abs(document.getElementById('result-video').currentTime - 2) < 0.01")
        page.locator("body").press("ArrowRight")
        page.locator("body").press("ArrowRight")
        page.locator("body").press(".")
        t = page.evaluate("document.getElementById('result-video').currentTime")
        assert t == pytest.approx(2 + 3 / 30, abs=0.005)
        page.locator("body").press("ArrowLeft")
        assert page.evaluate("document.getElementById('result-video').currentTime") == pytest.approx(2 + 2 / 30, abs=0.005)
        assert page.evaluate("document.getElementById('result-video').paused")
        browser.close()


def test_arrow_keys_press_the_technique_frame_buttons(fixture_url):
    with pw.sync_playwright() as playwright:
        browser = _browser(playwright)
        page = browser.new_page(viewport={"width": 1140, "height": 900})
        page.set_default_timeout(20000)
        _analyze(page, fixture_url, "standing_jump", "Standing Jump Analysis",
                 lambda p: p.get_by_role("heading", name="Standing jump technique review"))
        pw.expect(page.locator("#frame-steps")).to_be_visible()
        caption = page.locator("#frame-caption")
        before = caption.inner_text()
        page.locator("body").press("ArrowRight")
        pw.expect(caption).not_to_have_text(before)
        page.locator("body").press("ArrowLeft")
        pw.expect(caption).to_have_text(before)
        browser.close()
