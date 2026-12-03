"""HTTP API and static UI.

    python -m webapp.server            # http://127.0.0.1:8000
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import jobs

STATIC = Path(__file__).resolve().parent / "static"
manager = jobs.JobManager()


@asynccontextmanager
async def lifespan(_app):
    jobs.sweep_old()
    yield
    manager.shutdown()


app = FastAPI(title="Sports Helpers", lifespan=lifespan)


LOOPBACK = {"127.0.0.1", "::1", "localhost"}
ACCESS_COOKIE = "sh_access"


def _from_this_computer(request: Request) -> bool:
    return bool(request.client) and request.client.host in LOOPBACK


@app.middleware("http")
async def lan_access_code(request: Request, call_next):
    """LAN mode (run.py --lan sets SPORTS_HELPERS_ACCESS_CODE): other devices on the network
    must show the access code once (?code=..., then a cookie). This computer never needs it.
    Without a code set, nothing changes (the server only listens on 127.0.0.1)."""
    import secrets

    from fastapi.responses import HTMLResponse, RedirectResponse

    code = os.getenv("SPORTS_HELPERS_ACCESS_CODE", "")
    if not code or _from_this_computer(request):
        return await call_next(request)
    given = request.query_params.get("code", "")
    if given and secrets.compare_digest(given.strip().upper(), code.upper()):
        response = RedirectResponse(request.url.path, status_code=303)
        response.set_cookie(ACCESS_COOKIE, code, httponly=True, samesite="lax", max_age=12 * 3600)
        return response
    if secrets.compare_digest(request.cookies.get(ACCESS_COOKIE, ""), code):
        return await call_next(request)
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": "Enter the access code shown in the Sports Helpers window."},
                            status_code=403)
    wrong = "<p style='color:#c92a2a'>That code is not right.</p>" if given else ""
    return HTMLResponse(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sports Helpers</title><body style="font:16px system-ui;max-width:420px;margin:40px auto;padding:0 16px">
<h2>Sports Helpers</h2><p>Enter the access code shown in the Sports Helpers window on the computer.</p>{wrong}
<form><input name="code" autocomplete="off" autocapitalize="characters" style="font-size:20px;padding:6px;width:9em" autofocus>
<button style="font-size:18px">Open</button></form></body>""", status_code=403)


@app.middleware("http")
async def revalidate_ui(request: Request, call_next):
    """The UI files (index.html, app.js, ...) carry no Cache-Control from StaticFiles, so a
    browser may reuse an old copy for days by heuristic caching: after an update it kept
    showing the old activity list (no Standing Jump Analysis). "no-cache" makes it ask
    the server every time; an unchanged file still comes back as a quick 304."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _settings_schema():
    return {sport: {"fields": cfg.USER_SETTINGS, "guidance": cfg.GUIDANCE}
            for sport, cfg in jobs.SPORT_SETTINGS.items()}


@app.get("/api/config")
def config(request: Request):
    from basketball.src import video

    status = video.ffmpeg_status()
    return {"mode": jobs.mode(), "key_configured": bool(jobs.api_key()),
            "provider": "VLM Run Gateway (gateway.vlm.run)",
            "ffmpeg": {"ok": status["ok"], "version": (status["ffmpeg"] or {}).get("version")},
            "max_upload_mb": jobs.MAX_UPLOAD_BYTES // 2**20,
            "max_live_seconds": jobs.live_limit(),
            "sports": _settings_schema(),
            "lan_url": (os.getenv("SPORTS_HELPERS_LAN_URL") or None) if _from_this_computer(request) else None}


@app.post("/api/uploads")
async def upload(file: UploadFile = File(...)):
    try:
        record = await run_in_threadpool(jobs.new_upload, file.filename or "clip.mp4", file.file)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(400, "Could not read this file as a video. Try an MP4 or MOV "
                                 "straight from the camera.") from exc
    return _public_upload(record)


@app.post("/api/samples/{sport}")
async def use_sample(sport: str):
    if sport not in jobs.STAGES:
        raise HTTPException(404, "unknown sport")
    path, _ = await run_in_threadpool(jobs.sample, sport)
    with path.open("rb") as fh:
        record = await run_in_threadpool(jobs.new_upload, path.name, fh)
    return _public_upload(record)


def _public_upload(record: dict) -> dict:
    return {k: v for k, v in record.items() if k != "source"}


@app.get("/api/uploads/{upload_id}/preview")
def preview(upload_id: str):
    record = jobs.get_upload(upload_id)
    if record is None:
        raise HTTPException(404, "upload not found")
    return FileResponse(Path(record["source"]).parent / "preview.mp4", media_type="video/mp4")


@app.post("/api/jobs")
async def create_job(request: Request):
    body = await request.json()
    record = jobs.get_upload(str(body.get("upload_id", "")))
    if record is None:
        raise HTTPException(404, "Upload not found; upload the clip again.")
    try:
        job = manager.create(sport=body.get("sport"), upload=record,
                             settings=body.get("settings") or {},
                             trim_start=body.get("trim_start") or 0.0, trim_end=body.get("trim_end"),
                             consent=bool(body.get("consent")))
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return job.public()


@app.get("/api/jobs/{job_id}/spec")
def job_spec(job_id: str):
    """What a job was asked: its upload (None once swept), settings and trim, so the setup
    screen can be filled in again to analyze the same clip with other settings."""
    import json as _json

    job = _job(job_id)
    try:
        spec = _json.loads((manager.folder(job_id) / "job.json").read_text())
    except (OSError, ValueError):
        spec = {}
    record = jobs.get_upload(job.upload_id)
    return {"sport": job.sport, "upload": _public_upload(record) if record else None,
            "settings": spec.get("settings") or {}, "trim_start": job.trim_start,
            "trim_end": job.trim_end}


@app.post("/api/jobs/{job_id}/rerun")
async def rerun_job(job_id: str, request: Request):
    """Analyze the same upload again, with the same trim and settings plus *settings* from
    the body (e.g. the owner's rim). Replies already cached are reused, so it is cheap."""
    import json as _json

    job = _job(job_id)
    if job.status in ("queued", "running"):
        raise HTTPException(409, "Wait for this analysis to finish first.")
    body = await request.json()
    record = jobs.get_upload(job.upload_id)
    if record is None:
        raise HTTPException(404, "The original upload is gone (uploads are kept for a limited time); "
                                 "upload the clip again.")
    try:
        spec = _json.loads((manager.folder(job_id) / "job.json").read_text())
    except (OSError, ValueError):
        spec = {}
    settings = {**(spec.get("settings") or {}), **(body.get("settings") or {})}
    try:
        new = manager.create(sport=job.sport, upload=record, settings=settings,
                             trim_start=job.trim_start, trim_end=job.trim_end,
                             consent=bool(body.get("consent")))
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return new.public()


def _job(job_id: str):
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@app.get("/api/history")
def progress_history(sport: str | None = None):
    """Each analysis's key numbers over time (never swept), with the trend shown per sport."""
    if sport is not None and sport not in jobs.STAGES:
        raise HTTPException(404, "unknown sport")
    return {"history": jobs.history(sport),
            "trend": {s: {"key": k, "label": label, "unit": unit, "decimals": d}
                      for s, (k, label, unit, d) in jobs.TREND.items()},
            "names": jobs.SPORT_NAMES}


@app.get("/api/estimate")
def estimate(sport: str, seconds: float):
    """A rough model-cost estimate for a live run, from this computer's earlier billed runs."""
    if sport not in jobs.STAGES:
        raise HTTPException(404, "unknown sport")
    return {"estimate": jobs.cost_estimate(sport, seconds)}


@app.get("/api/jobs")
def recent_jobs(limit: int = 30):
    """The latest analyses, newest first, so a finished one can be opened again."""
    return {"jobs": manager.recent(max(1, min(limit, 200))), "keep_days": jobs.KEEP_DAYS}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    _job(job_id)
    try:
        manager.delete(job_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return _job(job_id).public()


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    _job(job_id)
    return manager.cancel(job_id).public()


@app.get("/api/jobs/{job_id}/result")
def result(job_id: str):
    job = _job(job_id)
    data = manager.result(job_id) if job.status == "completed" else None
    if data is None:
        raise HTTPException(409, f"job is {job.status}")
    if job.sport == "squat":
        from squat import review

        if "review" not in data:
            review.legacy_landmarks(data)
            data["review"] = review.for_set(data)
        if "squat_clean.mp4" not in data["files"] and jobs.get_upload(job.upload_id):
            data["original_preview_url"] = f"/api/uploads/{job.upload_id}/preview"
    if job.sport == "basketball":
        from basketball import review as bb_review

        marks = bb_review.load(manager.folder(job_id))
        added = bb_review.load_added(manager.folder(job_id))
        data = bb_review.apply(data, marks, added)
        if (marks or added) and bb_review.CSV not in data["files"]:
            data["files"].append(bb_review.CSV)
    data["files"] = [{"name": n, "url": f"/api/jobs/{job_id}/files/{n}",
                      "bytes": (manager.folder(job_id) / "output" / n).stat().st_size}
                     for n in data["files"] if (manager.folder(job_id) / "output" / n).is_file()]
    return JSONResponse(data)


@app.post("/api/jobs/{job_id}/shot-review")
async def shot_review(job_id: str, request: Request):
    """Mark one basketball shot's true outcome (make / miss / not_a_shot, or null to clear).
    The automatic call is kept next to it; results, FG% and shots_reviewed.csv use the mark."""
    from basketball import review as bb_review

    job = _job(job_id)
    if job.sport != "basketball":
        raise HTTPException(404, "Shot review is available for basketball jobs.")
    if job.status != "completed":
        raise HTTPException(409, f"job is {job.status}")
    data = manager.result(job_id)
    body = await request.json()
    try:
        shot = int(body.get("shot"))
        outcome = body.get("outcome") or None
        bb_review.set_mark(manager.folder(job_id), shot, outcome,
                                   [s["shot"] for s in data.get("shots") or []])
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    _rewrite_review_csv(job_id, data)
    return result(job_id)


def _basketball_job(job_id: str):
    job = _job(job_id)
    if job.sport != "basketball":
        raise HTTPException(404, "Shot review is available for basketball jobs.")
    if job.status != "completed":
        raise HTTPException(409, f"job is {job.status}")
    return job


def _rewrite_review_csv(job_id: str, data: dict) -> None:
    from basketball import review as bb_review

    folder = manager.folder(job_id)
    applied = bb_review.apply(data, bb_review.load(folder), bb_review.load_added(folder))
    bb_review.write_csv(folder / "output", applied)
    (folder / "basketball_analysis.zip").unlink(missing_ok=True)   # rebuilt on download


@app.post("/api/jobs/{job_id}/added-shots")
async def add_missed_shot(job_id: str, request: Request):
    """Add a shot the analysis did not find: ``{"time_s": seconds in the clip, "outcome":
    "make" | "miss"}``. It is listed as "added by you" and counts in attempts and FG%."""
    from basketball import review as bb_review

    _basketball_job(job_id)
    data = manager.result(job_id)
    body = await request.json()
    start, end = bb_review.clip_span(data)
    try:
        bb_review.add_shot(manager.folder(job_id), body.get("time_s"), body.get("outcome"),
                           start_s=start, end_s=end)
    except (TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    _rewrite_review_csv(job_id, data)
    return result(job_id)


@app.delete("/api/jobs/{job_id}/added-shots/{added_id}")
def remove_missed_shot(job_id: str, added_id: int):
    from basketball import review as bb_review

    _basketball_job(job_id)
    try:
        bb_review.remove_added(manager.folder(job_id), added_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    _rewrite_review_csv(job_id, manager.result(job_id))
    return result(job_id)


@app.get("/api/jobs/{job_id}/jump-review")
def jump_review(job_id: str, metric: str | None = None, low: float | None = None, high: float | None = None):
    from standing_jump import review

    job = _job(job_id)
    if job.sport != "standing_jump":
        raise HTTPException(404, "Jump review is available for standing jump jobs.")
    data = manager.result(job_id) if job.status == "completed" else None
    if data is None:
        raise HTTPException(409, f"Job is {job.status}.")
    try:
        return review.for_set(data["attempts"], metric, low, high)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/jobs/{job_id}/squat-review")
def squat_review(job_id: str, depth: str | None = None, descent: float | None = None,
                 ascent: float | None = None, tolerance: float = 0.2):
    from squat import review

    job = _job(job_id)
    if job.sport != "squat":
        raise HTTPException(404, "Squat review is available for squat jobs.")
    if job.status != "completed":
        raise HTTPException(409, f"job is {job.status}")
    data = manager.result(job_id)
    if data is None:
        raise HTTPException(404, "Saved measurements are unavailable.")
    review.legacy_landmarks(data)
    try:
        return review.for_set(data, depth=depth, descent=descent, ascent=ascent, tolerance=tolerance)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/jobs/{job_id}/files/{name}")
def download(job_id: str, name: str, inline: bool = False):
    job = _job(job_id)
    data = manager.result(job_id) if job.status == "completed" else None
    if data is None or name not in _output_names(job_id, data):
        raise HTTPException(404, "file not found")
    path = manager.folder(job_id) / "output" / name
    if inline:
        return FileResponse(path)
    return FileResponse(path, filename=name)


@app.get("/api/jobs/{job_id}/bundle.zip")
def bundle(job_id: str):
    """Every output file of a completed job, in one zip (built once, then reused)."""
    job = _job(job_id)
    data = manager.result(job_id) if job.status == "completed" else None
    if data is None:
        raise HTTPException(404, "no results to download")
    out = manager.folder(job_id) / "output"
    path = manager.folder(job_id) / f"{job.sport}_analysis.zip"
    if not path.is_file():
        import zipfile

        tmp = path.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in _output_names(job_id, data):
                if (out / name).is_file():
                    # Video is already compressed; storing it is much faster.
                    zf.write(out / name, name, compress_type=zipfile.ZIP_STORED
                             if name.endswith(".mp4") else zipfile.ZIP_DEFLATED)
        tmp.replace(path)
    return FileResponse(path, filename=path.name)


def _output_names(job_id: str, data: dict) -> list[str]:
    """The job's output files, plus the owner's shot review once there is one."""
    names = list(data["files"])
    from basketball import review as bb_review

    if (manager.folder(job_id) / "output" / bb_review.CSV).is_file() and bb_review.CSV not in names:
        names.append(bb_review.CSV)
    return names


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")


def main():
    import uvicorn

    from basketball.src import video

    if not video.ffmpeg_status()["ok"]:
        print("WARNING: ffmpeg/ffprobe not found on PATH; uploads and analysis will fail.")
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"Sports Helpers: http://{host}:{port}  (mode: {jobs.mode()})")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
