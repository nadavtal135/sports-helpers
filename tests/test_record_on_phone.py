"""On a touch screen the upload step offers the camera directly; desktops do not."""

import shutil
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")


def test_record_button_only_on_touch_screens(fixture_url):
    with pw.sync_playwright() as playwright:
        executable = shutil.which("chromium") or playwright.chromium.executable_path
        if not Path(executable).is_file():
            pytest.skip("Install Chromium with python -m playwright install chromium")
        browser = playwright.chromium.launch(executable_path=executable, args=["--disable-dev-shm-usage"])
        phone = browser.new_context(**playwright.devices["Pixel 7"]).new_page()
        phone.goto(fixture_url)
        phone.get_by_role("button", name="Running").click()
        pw.expect(phone.locator("#record-row")).to_be_visible()
        record = phone.locator("#record")
        assert record.get_attribute("capture") == "environment" and record.get_attribute("accept") == "video/*"
        assert phone.evaluate("document.documentElement.scrollWidth <= innerWidth")
        desktop = browser.new_page(viewport={"width": 1140, "height": 900})
        desktop.goto(fixture_url)
        desktop.get_by_role("button", name="Running").click()
        pw.expect(desktop.locator("#record-row")).to_be_hidden()
        browser.close()
