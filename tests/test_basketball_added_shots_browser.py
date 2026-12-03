"""Add a missed shot from the results page, see it counted, and remove it again."""

import shutil
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")


def test_add_a_missed_shot_in_the_results(fixture_url):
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
        tiles = page.locator("#tiles")
        pw.expect(tiles).to_contain_text("Shots found5", timeout=120000)
        form = page.locator("#add-shot")
        pw.expect(form).to_contain_text("Add a missed shot")
        form.locator("input[name=time]").fill("13.4")
        form.locator("select[name=outcome]").select_option("make")
        form.get_by_role("button", name="Add shot").click()
        pw.expect(tiles).to_contain_text("Shots found6")
        pw.expect(tiles).to_contain_text("1 added by you")
        added = page.locator(".event.added")
        pw.expect(added).to_have_count(1)
        pw.expect(added).to_contain_text("Added by you")
        pw.expect(added).to_contain_text("13.4 s")
        pw.expect(page.locator("#downloads")).to_contain_text("shots_reviewed.csv")
        pw.expect(page.locator("#agreement")).to_contain_text("it missed 1 shot(s) you added")
        # Out of range: refused by the browser's own check, nothing is added.
        form = page.locator("#add-shot")
        form.locator("input[name=time]").fill("99")
        form.get_by_role("button", name="Add shot").click()
        pw.expect(page.locator(".event.added")).to_have_count(1)
        page.locator(".event.added").get_by_role("button", name="Remove").click()
        pw.expect(page.locator(".event.added")).to_have_count(0)
        pw.expect(tiles).to_contain_text("Shots found5")
        assert not errors
        browser.close()
