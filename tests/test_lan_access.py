"""LAN mode: phones on the same Wi-Fi can use the app with an access code; this computer
never needs it; without LAN mode nothing changes."""

import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def lan(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    monkeypatch.setenv("SPORTS_HELPERS_ACCESS_CODE", "A1B2C3")
    monkeypatch.setenv("SPORTS_HELPERS_LAN_URL", "http://192.168.1.20:8000/?code=A1B2C3")
    from webapp import server
    return server


def test_other_devices_need_the_code_once(lan):
    with TestClient(lan.app, client=("192.168.1.31", 51000)) as phone:
        page = phone.get("/")
        assert page.status_code == 403 and "access code" in page.text
        assert phone.get("/api/config").status_code == 403
        wrong = phone.get("/?code=ZZZZZZ")
        assert wrong.status_code == 403 and "not right" in wrong.text
        ok = phone.get("/?code=a1b2c3", follow_redirects=False)          # case does not matter
        assert ok.status_code == 303 and ok.headers["location"] == "/"
        assert phone.get("/").status_code == 200                          # remembered (cookie)
        config = phone.get("/api/config").json()
        assert config["lan_url"] is None                                  # only shown on the computer


def test_this_computer_never_needs_it(lan):
    with TestClient(lan.app, client=("127.0.0.1", 51001)) as local:
        assert local.get("/").status_code == 200
        assert local.get("/api/config").json()["lan_url"] == "http://192.168.1.20:8000/?code=A1B2C3"


def test_without_lan_mode_nothing_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    monkeypatch.delenv("SPORTS_HELPERS_ACCESS_CODE", raising=False)
    monkeypatch.delenv("SPORTS_HELPERS_LAN_URL", raising=False)
    from webapp import server
    with TestClient(server.app, client=("192.168.1.31", 51000)) as other:
        assert other.get("/").status_code == 200
        assert other.get("/api/config").json()["lan_url"] is None


def test_launcher_lan_mode_prints_the_phone_address_and_code(tmp_path):
    env = {**os.environ, "SPORTS_HELPERS_DATA": str(tmp_path), "SPORTS_HELPERS_ACCESS_CODE": "Q7Q7Q7"}
    env.pop("VLMRUN_API_KEY", None)
    proc = subprocess.Popen([sys.executable, "run.py", "--lan", "--no-browser", "--no-update-check",
                             "--port", "8935"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        lines = []
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            lines.append(line)
            if "Press Ctrl+C" in line:
                break
        out = "".join(lines)
        assert "access code Q7Q7Q7" in out
        assert re.search(r"On your phone \(same Wi-Fi\): (http://[\d.]+:\d+/\?code=Q7Q7Q7|no network address found)", out)
        port = int(re.search(r"starting at http://127\.0\.0\.1:(\d+)/", out).group(1))
        for _ in range(40):                                              # this computer: no code needed
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/config", timeout=1) as r:
                    assert r.status == 200
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise AssertionError("server did not answer")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
