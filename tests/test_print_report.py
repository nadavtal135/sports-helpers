"""Results print as a report: summary, timeline and charts; no controls or videos."""

import shutil
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")


def test_basketball_results_print_as_a_report(fixture_url, tmp_path):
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
        page.get_by_role("button", name="Analyze", exact=True).click()
        pw.expect(page.locator("#tiles")).to_contain_text("Shots found5", timeout=120000)
        pw.expect(page.get_by_role("button", name="Print or save as PDF")).to_be_visible()
        page.evaluate("window.print = () => { window.__printed = true; }")
        page.get_by_role("button", name="Print or save as PDF").click()
        assert page.evaluate("window.__printed") is True
        pw.expect(page.locator("#print-footer")).to_contain_text("Sports Helpers · Results · printed")
        page.emulate_media(media="print")
        for shown in ("#tiles", "#timeline", "#charts", "#print-footer"):
            pw.expect(page.locator(shown)).to_be_visible()
        for hidden in ("#result-video", "#add-shot", "#new-analysis", "#print-report", "#downloads",
                       "#step-sport", ".top"):
            pw.expect(page.locator(hidden).first).to_be_hidden()
        pdf = tmp_path / "report.pdf"
        page.pdf(path=str(pdf))
        assert pdf.stat().st_size > 10_000
        assert not errors
        browser.close()
