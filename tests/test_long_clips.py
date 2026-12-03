"""Clips longer than 180 s: the live limit, the job timeout, and the pose model called in
pieces. Splitting must not change any result: every sport's sample, sent in 4 s
pieces, gives exactly what the whole clip gives. No network."""

import dataclasses

import pytest

from running.src import pose_chunks
from webapp import jobs


# ── pieces ────────────────────────────────────────────────────────────────────

def test_short_clip_is_one_piece_long_clip_is_split():
    assert pose_chunks.chunks(3000, 3600) == [(0, 3000)]                # 100 s at 30 fps
    assert pose_chunks.chunks(3600, 3600) == [(0, 3600)]
    parts = pose_chunks.chunks(36000, 3600)                             # 20 minutes
    assert len(parts) == 10 and parts[-1] == (32400, 3600)
    assert pose_chunks.chunks(7300, 3600) == [(0, 3600), (3600, 3700)]  # no 100-frame stub
    covered = [f for s, n in pose_chunks.chunks(12345, 1000) for f in range(s, s + n)]
    assert covered == list(range(12345))
    assert pose_chunks.chunks(500, 0) == [(0, 500)]                     # 0: never split


def _piece(n, people):
    """A pose reply for *n* frames: *people* = {track id: (x, y)} boxes, same every frame."""
    items = [{"frame_id": f, "track_id": tid, "bbox_xywh": [x, y, 0.1, 0.3], "kpts_xy": [[0, 0]] * 17}
             for f in range(n) for tid, (x, y) in people.items()]
    return {"content": {"object": "vid.pose.kpts", "kpts_labels": None,
                        "frames": [{"frame_id": f} for f in range(n)], "items": items}}


def test_merge_shifts_frames_and_keeps_one_id_per_person():
    a = _piece(10, {7: (0.2, 0.2), 8: (0.7, 0.2)})
    b = _piece(5, {0: (0.71, 0.2), 1: (0.2, 0.21), 2: (0.45, 0.6)})   # ids restart in a new call
    merged = pose_chunks.merge([(0, a), (10, b)])["content"]
    assert [f["frame_id"] for f in merged["frames"]] == list(range(15))
    ids = {(p["frame_id"], round(p["bbox_xywh"][0], 1)): p["track_id"] for p in merged["items"]}
    assert ids[(12, 0.2)] == ids[(3, 0.2)]          # the person on the left keeps their id
    assert ids[(12, 0.7)] == ids[(3, 0.7)]          # and the one on the right theirs
    assert ids[(12, 0.5)] not in {ids[(3, 0.2)], ids[(3, 0.7)]}   # a newcomer gets a new id
    assert len({p["track_id"] for p in merged["items"]}) == 3


def test_run_sends_a_short_clip_whole_and_a_long_one_in_cached_pieces(tmp_path):
    calls, cuts = [], []

    def fetch(video, start, length):
        calls.append((start, length))
        if start is not None and start == 0:
            return _piece(length, {1: (0.3, 0.3)}), 0.0, True     # cached: nothing to cut
        video()
        return _piece(length or 50, {1: (0.3, 0.3)}), 0.01, False

    def segment(dst, start, length):
        cuts.append((start, length))
        dst.write_bytes(b"x")

    _, cost, hit = pose_chunks.run(tmp_path / "clip.mp4", 50, chunk_frames=100, fetch=fetch,
                                   segment=segment, tmp_dir=tmp_path)
    assert calls == [(None, None)] and cuts == [] and cost == 0.01 and not hit
    calls.clear()
    payload, cost, hit = pose_chunks.run(tmp_path / "clip.mp4", 250, chunk_frames=100, fetch=fetch,
                                         segment=segment, tmp_dir=tmp_path)
    assert calls == [(0, 100), (100, 100), (200, 50)]
    assert cuts == [(100, 100), (200, 50)]                            # the cached piece is not cut
    assert len(payload["content"]["frames"]) == 250 and cost == pytest.approx(0.02) and not hit
    assert not list(tmp_path.glob("pose_*.mp4"))                      # pieces are cleaned up


# ── every sport: pieces give the same results as one call ─────────────────────

class Counting:
    """Wrap a fixture provider and count pose calls."""

    def __init__(self, inner, noise_free=False):
        self.inner, self.pose_calls, self.noise_free = inner, [], noise_free

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def pose(self, video, *, model, extra_body, ctx):
        self.pose_calls.append((ctx["source_offset"], ctx["n_frames"]))
        if self.noise_free:
            # The running fixture seeds its keypoint noise per request (by its first frame),
            # so pieces would get different random noise than the whole clip. Without the
            # noise both see the same poses, and any difference would be the merge's.
            from running.src import synthetic
            return synthetic.pose_payload(ctx["source_offset"], ctx["n_frames"], ctx["fps"],
                                          noise=0.0), {"cost": 0}
        return self.inner.pose(video, model=model, extra_body=extra_body, ctx=ctx)


def _run(sport, tmp_path, name, chunk_seconds):
    if sport == "basketball":
        from basketball import pipeline, sample, settings
        from basketball.src.cache import Cache
        from basketball.src.providers.fixture import FixtureProvider
    elif sport == "running":
        from running import pipeline, sample, settings
        from running.src.cache import Cache
        from running.src.providers.fixture import FixtureProvider
    elif sport == "squat":
        from running.src.cache import Cache
        from squat import pipeline, sample, settings
        from squat.sample import FixtureProvider
    else:
        from running.src.cache import Cache
        from standing_jump import pipeline, sample, settings
        from standing_jump.sample import FixtureProvider
    clip = tmp_path / f"{sport}.mp4"
    if not clip.is_file():
        sample.make_sample(clip)
    provider = Counting(FixtureProvider(), noise_free=sport == "running")
    s = dataclasses.replace(settings.Settings(), pose_chunk_seconds=chunk_seconds)
    result = pipeline.run(clip, tmp_path / name, settings=s, gateway=settings.Gateway(),
                          provider=provider, cache=Cache(tmp_path / f"cache_{name}"))
    return result, provider.pose_calls


def _core(sport, r):
    if sport == "basketball":
        return [(s["hands_up_s"], s["result"], s["reason"]) for s in r["shots"]], r["stats"]
    if sport == "running":
        return r["summary"]
    if sport == "squat":
        keys = ("rep", "status", "depth_2d", "torso_lean_at_bottom_deg", "descent_s", "ascent_s",
                "bottom_hip_minus_knee_leg_lengths")
        rows = [tuple(a[k] for k in keys) for a in r["reps"]]
        assert rows and all(row[3] is not None for row in rows if row[1] == "completed")
        return rows
    return [(a["attempt"], a["frames"], a["metrics"]) for a in r["attempts"]]


@pytest.mark.parametrize("sport", ["running", "squat", "standing_jump", "basketball"])
def test_pose_in_pieces_gives_the_same_results(sport, tmp_path):
    whole, calls_whole = _run(sport, tmp_path, "whole", 120.0)
    pieces, calls_pieces = _run(sport, tmp_path, "pieces", 4.0)
    assert len(calls_whole) == 1 and len(calls_pieces) >= 2
    assert calls_pieces[0][0] == 0 and sum(n for _, n in calls_pieces) == calls_whole[0][1]
    assert _core(sport, pieces) == _core(sport, whole)


# ── the live limit and the job timeout ────────────────────────────────────────

def _upload(duration):
    return {"id": "u1", "duration": duration, "source": "/nonexistent/clip.mp4", "filename": "clip.mp4",
            "sha256": "0" * 64, "fps": 30.0, "width": 640, "height": 360}


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    monkeypatch.setenv("SPORTS_HELPERS_MODE", "live")
    monkeypatch.setenv("VLMRUN_API_KEY", "test-key-not-real")
    monkeypatch.setattr(jobs.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})())
    return jobs.JobManager()


def test_clips_longer_than_180_s_are_accepted_live(live):
    assert jobs.MAX_SECONDS_LIVE == 1200
    for seconds in (181, 600, 1199):
        job = live.create(sport="running", upload=_upload(seconds), settings={}, trim_start=0,
                          trim_end=None, consent=True)
        assert job.provider == "vlmrun"


def test_live_limit_still_applies_and_can_be_lifted(live, monkeypatch):
    with pytest.raises(ValueError, match="at most 1200 seconds"):
        live.create(sport="squat", upload=_upload(1500), settings={}, trim_start=0, trim_end=None,
                    consent=True)
    live.create(sport="squat", upload=_upload(1500), settings={}, trim_start=200, trim_end=1300,
                consent=True)                                  # trimmed to 1100 s: fine
    monkeypatch.setattr(jobs, "MAX_SECONDS_LIVE", 0.0)
    assert jobs.live_limit() is None
    live.create(sport="basketball", upload=_upload(5000), settings={}, trim_start=0, trim_end=None,
                consent=True)


def test_job_timeout_grows_with_the_clip(live):
    assert jobs.job_timeout(None) == jobs.JOB_TIMEOUT == 3600
    assert jobs.job_timeout(120) == 3600
    assert jobs.job_timeout(1200) == 1200 * jobs.JOB_SECONDS_PER_CLIP_SECOND
    job = live.create(sport="running", upload=_upload(900), settings={}, trim_start=100,
                      trim_end=None, consent=True)
    assert live._clip_seconds(job) == 800


def test_config_reports_the_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("SPORTS_HELPERS_DATA", str(tmp_path))
    from fastapi.testclient import TestClient

    from webapp import server
    with TestClient(server.app) as client:
        assert client.get("/api/config").json()["max_live_seconds"] == 1200
        monkeypatch.setattr(jobs, "MAX_SECONDS_LIVE", 0.0)
        assert client.get("/api/config").json()["max_live_seconds"] is None
