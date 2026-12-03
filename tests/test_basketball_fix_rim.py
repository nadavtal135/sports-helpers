"""Fix the rim: the owner sets the rim on the frame, and the clip is analyzed again with it
(no SAM hoop call; cached pose and ball replies are reused). No network."""

import shutil
import time
from pathlib import Path

import pytest

from basketball import pipeline, sample, settings
from basketball.src import synthetic
from basketball.src.cache import Cache
from basketball.src.providers.fixture import FixtureProvider


class Counting(FixtureProvider):
    def __init__(self):
        super().__init__()
        self.segment_calls = 0

    def segment(self, *a, **k):
        self.segment_calls += 1
        return super().segment(*a, **k)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    d = tmp_path_factory.mktemp("rim")
    return sample.make_sample(d / "clip.mp4"), d


def _run(clip, name, **kw):
    path, d = clip
    provider = Counting()
    r = pipeline.run(path, d / name, settings=settings.from_user(kw), gateway=settings.Gateway(),
                     provider=provider, cache=Cache(d / "cache"))
    return r, provider


def test_rim_text_is_validated():
    assert settings.parse_rim("900, 260, 71") == (900.0, 260.0, 71.0)
    for bad in ("900,260", "a,b,c", "900,260,2", "-5,10,40"):
        with pytest.raises(ValueError):
            settings.from_user({"rim_override": bad})
    assert settings.from_user({"rim_override": ""}).rim_override == ""
    assert settings.USER_SETTINGS["rim_override"]["hidden"] is True


def test_the_true_rim_gives_the_same_calls_without_asking_sam(clip):
    auto, p_auto = _run(clip, "auto")
    assert p_auto.segment_calls >= 1 and "hoop_frame.jpg" in auto["files"]
    assert (Path(clip[1]) / "auto" / "hoop_frame.jpg").is_file()
    rim = f"{synthetic.RIM_CX},{synthetic.RIM_CY},{synthetic.RIM_W}"
    own, p_own = _run(clip, "own", rim_override=rim)
    assert p_own.segment_calls == 0                                   # SAM not asked for the hoop
    assert [s["result"] for s in own["shots"]] == [s["result"] for s in auto["shots"]] == synthetic.EXPECTED
    assert any("The rim was set by you" in w for w in own["warnings"])
    h = own["meta"]["hoops"][0]["hoop"]
    assert (h["cx"], h["cy"], h["right"] - h["left"]) == (synthetic.RIM_CX, synthetic.RIM_CY, synthetic.RIM_W)


def test_a_wrong_rim_changes_the_calls(clip):
    wrong, _ = _run(clip, "wrong", rim_override=f"{synthetic.RIM_CX - 300},{synthetic.RIM_CY + 150},70")
    assert sum(s["result"] == "make" for s in wrong["shots"]) == 0


def _wait(client, job_id):
    for _ in range(360):
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            return st
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_rerun_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    monkeypatch.setenv("SPORTS_HELPERS_MODE", "fixture")
    from fastapi.testclient import TestClient

    from webapp import server
    with TestClient(server.app) as client:
        up = client.post("/api/samples/basketball").json()
        job = client.post("/api/jobs", json={"upload_id": up["id"], "sport": "basketball",
                                             "settings": {"player_height_m": "1.9"}}).json()
        assert _wait(client, job["id"])["status"] == "completed"
        rim = f"{synthetic.RIM_CX},{synthetic.RIM_CY},{synthetic.RIM_W}"
        new = client.post(f"/api/jobs/{job['id']}/rerun", json={"settings": {"rim_override": rim}}).json()
        assert new["id"] != job["id"] and new["sport"] == "basketball"
        assert _wait(client, new["id"])["status"] == "completed"
        res = client.get(f"/api/jobs/{new['id']}/result").json()
        assert res["meta"]["settings"]["rim_override"] == rim
        assert res["meta"]["settings"]["player_height_m"] == 1.9           # earlier settings kept
        assert client.post(f"/api/jobs/{job['id']}/rerun", json={"settings": {"rim_override": "x"}}).status_code == 400
        assert client.post(f"/api/jobs/{'0' * 32}/rerun", json={}).status_code == 404


pw = pytest.importorskip("playwright.sync_api")


def test_fix_the_rim_in_the_results(fixture_url):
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
        first_job = page.url.split("#job=")[1]
        page.get_by_role("button", name="Fix the rim").click()
        img = page.locator("#rim-frame")
        pw.expect(img).to_be_visible()
        page.wait_for_function("document.getElementById('rim-frame').naturalWidth > 0")
        box = img.bounding_box()
        nat = page.evaluate("[document.getElementById('rim-frame').naturalWidth, document.getElementById('rim-frame').naturalHeight]")
        k = box["width"] / nat[0]
        left = synthetic.RIM_CX - synthetic.RIM_W / 2
        right = synthetic.RIM_CX + synthetic.RIM_W / 2
        img.click(position={"x": left * k, "y": synthetic.RIM_CY * k})
        pw.expect(page.locator("#rim-readout")).to_contain_text("right edge")
        img.click(position={"x": right * k, "y": synthetic.RIM_CY * k})
        pw.expect(page.locator("#rim-readout")).to_contain_text("px wide")
        # The marks are drawn over the frame, which must stay visible under them.
        assert page.evaluate("getComputedStyle(document.getElementById('rim-marks')).backgroundColor") in (
            "rgba(0, 0, 0, 0)", "transparent")
        page.get_by_role("button", name="Re-analyze with this rim").click()
        page.wait_for_function(f"location.hash.startsWith('#job=') && location.hash !== '#job={first_job}'")
        pw.expect(page.locator("#step-results")).to_be_hidden()        # the new analysis runs
        pw.expect(page.locator("#step-results")).to_be_visible(timeout=120000)
        pw.expect(page.locator("#tiles")).to_contain_text("Shots found5")
        pw.expect(page.locator("#warnings")).to_contain_text("The rim was set by you")
        pw.expect(page.locator("#tiles")).to_contain_text("Makes3")
        page.get_by_role("button", name="Fix the rim").click()
        pw.expect(page.get_by_role("button", name="Use the automatic rim again")).to_be_visible()
        assert not errors
        browser.close()
