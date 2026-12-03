"""The launcher says when main has moved on, and update.sh brings a copy up to date.

Running an out-of-date copy hid Standing Jump Analysis from a user; the launcher now
checks origin/main on start (silently skipped offline) and update.bat / update.sh
switch the folder to the latest main."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

import run

ROOT = Path(__file__).resolve().parent.parent


def test_notice_only_when_main_has_changes_this_copy_lacks():
    assert run.update_notice(None, None, "main") is None
    assert run.update_notice(0, False, "main") is None
    assert run.update_notice(4, True, "feature") is None          # already contains main
    on_main = run.update_notice(4, False, "main")
    assert "4 change(s) on main" in on_main and "not main" not in on_main
    elsewhere = run.update_notice(27, False, "claude/old-branch")
    assert "'claude/old-branch', not main" in elsewhere and "update" in elsewhere


def test_check_is_silent_when_git_or_the_network_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(run, "_git", lambda *a, **k: None)
    run.check_for_updates()
    assert capsys.readouterr().out == ""


def test_check_prints_the_notice(monkeypatch, capsys):
    answers = {"fetch": "", "rev-list": "3", "merge-base": None, "rev-parse": "main"}
    monkeypatch.setattr(run, "_git", lambda *a, **k: answers[a[0]])
    run.check_for_updates()
    assert "[!!] A newer version is available: 3 change(s)" in capsys.readouterr().out


def test_windows_update_script_is_crlf_and_refuses_local_changes():
    text = (ROOT / "update.bat").read_bytes()
    assert b"\r\n" in text and b"git status --porcelain" in text and b"--ff-only" in text


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_update_sh_switches_an_old_copy_to_the_latest_main(tmp_path):
    def git(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout

    env_id = ["-c", "user.email=t@example.invalid", "-c", "user.name=t"]
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    seed = tmp_path / "seed"
    git(tmp_path, "clone", "-q", str(origin), str(seed))
    (seed / "app.txt").write_text("v1\n")
    git(seed, "add", "app.txt")
    git(seed, *env_id, "commit", "-q", "-m", "v1")
    git(seed, "push", "-q", "origin", "HEAD:main")
    user = tmp_path / "user"
    git(tmp_path, "clone", "-q", str(origin), str(user))
    git(user, "checkout", "-q", "-b", "old-branch")              # the user sits on an old branch
    shutil.copy(ROOT / "update.sh", user / "update.sh")
    (seed / "app.txt").write_text("v2 with standing jump\n")
    git(seed, *env_id, "commit", "-q", "-am", "v2")
    git(seed, "push", "-q", "origin", "HEAD:main")

    dirty = subprocess.run(["sh", "update.sh"], cwd=user, capture_output=True, text=True)
    assert dirty.returncode == 1 and "local changes" in dirty.stdout   # update.sh itself is new
    git(user, "add", "update.sh")
    git(user, *env_id, "commit", "-q", "-m", "add updater")
    done = subprocess.run(["sh", "update.sh"], cwd=user, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(user, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
    assert (user / "app.txt").read_text() == "v2 with standing jump\n"
    assert "Updated. Now on:" in done.stdout


# ── FFmpeg on Windows: offer the winget install instead of only printing it ───

def _windows(monkeypatch, tmp_path, *, winget=True):
    monkeypatch.setattr(run.platform, "system", lambda: "Windows")
    real_which = shutil.which
    monkeypatch.setattr(run.shutil, "which", lambda name, *a, **k: (
        "C:/winget.exe" if name == "winget" and winget else None if name == "winget" else real_which(name, *a, **k)))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))   # restored after the test


def test_ffmpeg_install_is_offered_and_used_without_reopening(monkeypatch, tmp_path):
    _windows(monkeypatch, tmp_path)
    links = tmp_path / "Microsoft" / "WinGet" / "Links"
    calls = []

    def fake_winget(cmd):
        calls.append(cmd)
        links.mkdir(parents=True)
        (links / "ffmpeg.exe").write_text("")
        return 0

    monkeypatch.setattr(run, "_ffmpeg_missing", lambda: [] if links.is_dir() else ["ffmpeg"])
    assert run.offer_ffmpeg_install(ask=lambda _q: "", run=fake_winget) is True
    assert calls and calls[0][:4] == ["winget", "install", "--id", "Gyan.FFmpeg"]
    assert str(links) in os.environ["PATH"].split(os.pathsep)


def test_ffmpeg_install_needs_a_yes(monkeypatch, tmp_path):
    _windows(monkeypatch, tmp_path)
    ran = []
    assert run.offer_ffmpeg_install(ask=lambda _q: "n", run=ran.append) is False and ran == []

    def closed(_q):
        raise EOFError
    assert run.offer_ffmpeg_install(ask=closed, run=ran.append) is False and ran == []


def test_no_offer_without_winget_or_off_windows(monkeypatch, tmp_path):
    asked = []
    assert run.offer_ffmpeg_install(ask=asked.append) is False and asked == []   # this is Linux
    _windows(monkeypatch, tmp_path, winget=False)
    assert run.offer_ffmpeg_install(ask=asked.append) is False and asked == []
