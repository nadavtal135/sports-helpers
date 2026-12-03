"""Uploads, samples and analysis jobs: storage, validation, process management."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from basketball import settings as basketball_settings
from running import settings as running_settings
from squat import settings as squat_settings
from standing_jump import settings as jump_settings

REPO_DIR = Path(__file__).resolve().parent.parent
SPORT_SETTINGS = {"basketball": basketball_settings, "running": running_settings,
                 "squat": squat_settings, "standing_jump": jump_settings}
STAGES = {
    "basketball": [("convert", "Convert video", 0.08), ("pose", "Pose (ViTPose)", 0.22),
                   ("hoop", "Hoop (SAM 3.1)", 0.05), ("ball", "Ball tracking (SAM 3.1)", 0.30),
                   ("analyze", "Judge shots", 0.03), ("render", "Render video", 0.29),
                   ("export", "Charts & exports", 0.03)],
    "running": [("convert", "Convert video", 0.10), ("pose", "Pose (ViTPose)", 0.40),
                ("analyze", "Foot strikes & cadence", 0.05), ("render", "Render video", 0.40),
                ("export", "Charts & exports", 0.05)],
    "standing_jump": [("convert", "Convert video", 0.10), ("pose", "Pose (ViTPose)", 0.40),
                      ("analyze", "Review jump phases", 0.05), ("render", "Render video", 0.40),
                      ("export", "Jump exports", 0.05)],
    "squat": [("convert", "Convert video", 0.10), ("pose", "Pose (ViTPose)", 0.40),
              ("analyze", "Find squat reps", 0.05), ("render", "Render video", 0.40),
              ("export", "Rep exports", 0.05)],
}
# 4 GB: a 20-minute phone clip at 1080p is often 2-4 GB. Uploads stream to disk in 1 MB blocks.
MAX_UPLOAD_BYTES = int(os.getenv("SPORTS_HELPERS_MAX_UPLOAD_MB", "4096")) * 1024 * 1024
# Longest clip (after trimming) sent for live analysis: a cost guard, since calls are
# billed per frame. Was 180 s; long clips now go to the pose model in pieces
# (running.src.pose_chunks). 0 or less: no limit.
MAX_SECONDS_LIVE = float(os.getenv("SPORTS_HELPERS_MAX_SECONDS", "1200"))
MAX_CONCURRENT = int(os.getenv("SPORTS_HELPERS_MAX_JOBS", "2"))
# A job is killed after JOB_TIMEOUT seconds, or JOB_SECONDS_PER_CLIP_SECOND x the clip's
# length if that is longer (a 20-minute clip gets up to 4 hours).
JOB_TIMEOUT = float(os.getenv("SPORTS_HELPERS_JOB_TIMEOUT", "3600"))
JOB_SECONDS_PER_CLIP_SECOND = 12.0
# Uploads and analyses are deleted this many days after they were last touched, when
# the server starts. 0 or less keeps them for good. (Model replies in data/cache stay.)
KEEP_DAYS = float(os.getenv("SPORTS_HELPERS_KEEP_DAYS", "7"))
SPORT_NAMES = {"basketball": "Basketball", "running": "Running", "squat": "Squat Analysis",
               "standing_jump": "Standing Jump Analysis"}


COST_LOG = "costs.jsonl"


def result_cost(result: dict | None) -> float | None:
    """The model cost of one analysis in USD, from its result (None if not recorded)."""
    cost = ((result or {}).get("meta") or {}).get("cost_usd")
    if isinstance(cost, dict):
        cost = cost.get("total")
    try:
        return float(cost) if cost is not None else None
    except (TypeError, ValueError):
        return None


def record_cost(sport: str, clip_seconds: float | None, cost: float | None) -> None:
    """Log a live run's cost (data/costs.jsonl) for later estimates. Runs answered from
    the cache cost nothing and say nothing about price, so they are not logged."""
    if not cost or cost <= 0 or not clip_seconds or clip_seconds <= 0:
        return
    line = json.dumps({"sport": sport, "clip_seconds": round(clip_seconds, 2),
                       "cost_usd": round(cost, 6), "at": time.time()})
    try:
        with (data_dir() / COST_LOG).open("a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def cost_estimate(sport: str, clip_seconds: float, *, recent: int = 10) -> dict | None:
    """``{"usd", "runs", "per_minute"}`` for a live run of *clip_seconds*, from the median cost
    per clip-second of this computer's last *recent* billed runs of *sport*; None without any.
    Pose cost grows with the clip's frames; basketball adds a few calls per shot, so it is
    a rough guide, not a quote."""
    path = data_dir() / COST_LOG
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return None
    rates = [r["cost_usd"] / r["clip_seconds"] for r in rows
             if r.get("sport") == sport and r.get("clip_seconds", 0) > 0 and r.get("cost_usd", 0) > 0]
    rates = rates[-recent:]
    if not rates or clip_seconds <= 0:
        return None
    rate = sorted(rates)[len(rates) // 2] if len(rates) % 2 else sum(sorted(rates)[len(rates) // 2 - 1:len(rates) // 2 + 1]) / 2
    return {"usd": round(rate * clip_seconds, 3), "runs": len(rates), "per_minute": round(rate * 60, 3)}


HISTORY_LOG = "history.jsonl"
# The trend line shown per analysis: (key in the metrics, label, unit, decimals).
TREND = {"basketball": ("fg_pct", "FG%", "%", 0), "running": ("cadence_spm", "Cadence", " spm", 0),
         "squat": ("completed_reps", "Completed reps", "", 0),
         "standing_jump": ("flight_time_s", "Flight time (median)", " s", 2)}


def _median(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def history_metrics(sport: str, result: dict | None) -> dict:
    """The few numbers kept per analysis to show progress over time (values may be None)."""
    if not result:
        return {}
    if sport == "basketball":
        s = result.get("stats") or {}
        fg = s.get("fg_pct")
        return {"attempts": s.get("attempts"), "makes": s.get("makes"), "misses": s.get("misses"),
                "fg_pct": round(fg * 100, 1) if fg is not None else None}
    if sport == "running":
        s = result.get("summary") or {}
        return {"cadence_spm": s.get("cadence_spm"), "mean_step_s": s.get("mean_step_seconds"),
                "steps": s.get("steps")}
    if sport == "squat":
        done = [r for r in result.get("reps") or [] if r.get("status") == "completed"]
        lean = _median(r.get("torso_lean_at_bottom_deg") for r in done)
        return {"completed_reps": len(done),
                "torso_lean_deg": round(lean, 1) if lean is not None else None,
                "descent_s": _median(r.get("descent_s") for r in done),
                "ascent_s": _median(r.get("ascent_s") for r in done)}
    if sport == "standing_jump":
        attempts = result.get("attempts") or []
        flight = _median((a.get("metrics") or {}).get("flight_time_estimate_s") for a in attempts)
        bend = _median((a.get("metrics") or {}).get("landing_bend_deg") for a in attempts)
        return {"attempts": len(attempts),
                "flight_time_s": round(flight, 3) if flight is not None else None,
                "landing_bend_deg": round(bend, 1) if bend is not None else None}
    return {}


def record_history(job: "Job", result: dict | None, filename: str | None) -> None:
    """Remember a finished analysis's key numbers in data/history.jsonl. Unlike the job
    folders this is never swept, so progress stays visible after the clips are gone.
    Fixture runs (the synthetic samples) are not real sessions and are not recorded."""
    if job.provider == "fixture":
        return
    metrics = history_metrics(job.sport, result)
    if not metrics:
        return
    line = json.dumps({"job": job.id, "sport": job.sport, "at": job.created, "filename": filename,
                       "metrics": metrics})
    try:
        with (data_dir() / HISTORY_LOG).open("a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def forget_history(job_id: str) -> None:
    """Remove one analysis from the progress history (when the owner deletes it)."""
    path = data_dir() / HISTORY_LOG
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    keep = [line for line in lines if f'"job": "{job_id}"' not in line]
    if len(keep) != len(lines):
        tmp = path.with_name(path.name + ".partial")
        tmp.write_text("".join(line + "\n" for line in keep))
        tmp.replace(path)


def history(sport: str | None = None, limit: int = 50) -> dict:
    """``{sport: [rows oldest first]}`` from data/history.jsonl, at most *limit* per sport."""
    try:
        lines = (data_dir() / HISTORY_LOG).read_text().splitlines()
    except OSError:
        return {}
    out: dict[str, list] = {}
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if sport and row.get("sport") != sport:
            continue
        out.setdefault(row.get("sport"), []).append(row)
    return {s: sorted(rows, key=lambda r: r.get("at") or 0)[-limit:] for s, rows in out.items()}


def headline(sport: str, result: dict | None) -> str:
    """A one-line summary of a finished analysis, for the list of recent analyses."""
    if not result:
        return ""
    try:
        if sport == "basketball":
            s = result.get("stats") or {}
            fg = f", {round(s['fg_pct'] * 100)}% FG" if s.get("fg_pct") is not None else ""
            unknown = f", {s['unknown']} unknown" if s.get("unknown") else ""
            return f"{s.get('attempts', 0)} shots: {s.get('makes', 0)} makes, {s.get('misses', 0)} misses{unknown}{fg}"
        if sport == "running":
            s = result.get("summary") or {}
            cadence = s.get("cadence_spm")
            return (f"{cadence:.0f} spm cadence, {s.get('steps', 0)} foot strikes" if cadence
                    else f"{s.get('steps', 0)} foot strikes; cadence not measurable")
        if sport == "squat":
            reps = result.get("reps") or []
            done = sum(1 for r in reps if r.get("status") == "completed")
            return f"{done} completed rep(s)" + (f" of {len(reps)} found" if len(reps) != done else "")
        if sport == "standing_jump":
            attempts = result.get("attempts") or []
            confirmed = sum(1 for a in attempts if a.get("status") == "confirmed")
            return f"{len(attempts)} jump(s), {confirmed} with takeoff and landing seen"
    except (TypeError, ValueError, KeyError):
        return ""
    return ""


def live_limit() -> float | None:
    """The live clip-length limit in seconds, or None when there is none."""
    return MAX_SECONDS_LIVE if MAX_SECONDS_LIVE > 0 else None


def job_timeout(clip_seconds: float | None) -> float:
    return max(JOB_TIMEOUT, JOB_SECONDS_PER_CLIP_SECOND * (clip_seconds or 0.0))


def data_dir() -> Path:
    path = Path(os.getenv("SPORTS_HELPERS_DATA", REPO_DIR / "data")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def api_key() -> str:
    """The server's key: the environment, else ``.env`` at the repo root. Never sent to the browser."""
    key = os.getenv("VLMRUN_API_KEY", "").strip()
    if key:
        return key
    env = REPO_DIR / ".env"
    if env.is_file():
        try:
            from dotenv import dotenv_values

            return (dotenv_values(env).get("VLMRUN_API_KEY") or "").strip()
        except ImportError:
            pass
    return ""


def mode() -> str:
    """"fixture" or "live". SPORTS_HELPERS_MODE forces one; otherwise live iff a key is set."""
    forced = os.getenv("SPORTS_HELPERS_MODE", "").lower()
    if forced in ("fixture", "live"):
        return forced
    return "live" if api_key() else "fixture"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


# ── samples ──────────────────────────────────────────────────────────────────

_sample_lock = threading.Lock()


def sample(sport: str) -> tuple[Path, str]:
    """The synthetic fixture clip for *sport* (generated once) and its sha256."""
    with _sample_lock:
        path = data_dir() / "samples" / f"{sport}_sample.mp4"
        digest = path.with_suffix(".sha256")
        if not path.is_file() or not digest.is_file():
            if sport == "basketball":
                from basketball.sample import make_sample
            elif sport == "running":
                from running.sample import make_sample
            elif sport == "squat":
                from squat.sample import make_sample
            elif sport == "standing_jump":
                from standing_jump.sample import make_sample
            else:
                raise ValueError("Unknown sport")
            make_sample(path)
            digest.write_text(_sha256(path))
        return path, digest.read_text().strip()


def sample_hashes() -> dict[str, str]:
    out = {}
    for sport in STAGES:
        digest = data_dir() / "samples" / f"{sport}_sample.sha256"
        if digest.is_file():
            out[sport] = digest.read_text().strip()
    return out


# ── uploads ──────────────────────────────────────────────────────────────────

def uploads_dir() -> Path:
    return data_dir() / "uploads"


def new_upload(filename: str, stream, *, sample_of: str | None = None) -> dict:
    from basketball.src import video

    upload_id = uuid.uuid4().hex
    folder = uploads_dir() / upload_id
    folder.mkdir(parents=True)
    suffix = Path(filename).suffix.lower()[:8] or ".mp4"
    dst = folder / f"source{suffix}"
    size = 0
    h = hashlib.sha256()
    try:
        with dst.open("wb") as fh:
            while block := stream.read(1 << 20):
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    raise ValueError(f"The file is larger than {MAX_UPLOAD_BYTES // 2**20} MB.")
                h.update(block)
                fh.write(block)
        meta = video.probe(dst)
        if meta["duration"] <= 0 or not meta["width"]:
            raise ValueError("Could not read a duration or frame size from this file.")
        video.preview(dst, folder / "preview.mp4")
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    digest = h.hexdigest()
    samples = sample_hashes()
    record = {"id": upload_id, "filename": Path(filename).name[:120], "size": size, "sha256": digest,
              "source": str(dst), **{k: meta[k] for k in ("duration", "fps", "width", "height", "codec")},
              "sample_of": next((s for s, d in samples.items() if d == digest), None)}
    (folder / "upload.json").write_text(json.dumps(record))
    return record


def get_upload(upload_id: str) -> dict | None:
    if not upload_id.isalnum():
        return None
    path = uploads_dir() / upload_id / "upload.json"
    return json.loads(path.read_text()) if path.is_file() else None


# ── jobs ─────────────────────────────────────────────────────────────────────

@dataclass
class Job:
    id: str
    sport: str
    upload_id: str
    provider: str
    status: str = "queued"          # queued, running, completed, failed, cancelled
    stage: str | None = None
    fraction: float = 0.0
    message: str = "Waiting for a free worker"
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    trim_start: float = 0.0
    trim_end: float | None = None
    started: float | None = None    # when a worker took it (queue time excluded)

    def public(self) -> dict:
        d = asdict(self)
        d.update(self.timing())
        d["progress"] = self.progress()
        d["stages"] = [{"id": s, "label": label} for s, label, _ in STAGES[self.sport]]
        return d

    def timing(self, now: float | None = None) -> dict:
        """``elapsed_s`` since a worker took the job, and while it runs a rough ``eta_s``
        (time left at the pace so far, once 5% is done); None where unknown."""
        if self.started is None:
            return {"elapsed_s": None, "eta_s": None}
        end = self.finished if self.finished is not None else (now or time.time())
        elapsed = max(0.0, end - self.started)
        p = self.progress()
        eta = elapsed * (1 - p) / p if self.status == "running" and p >= 0.05 else None
        return {"elapsed_s": round(elapsed, 1), "eta_s": round(eta) if eta is not None else None}

    def progress(self) -> float:
        if self.status == "completed":
            return 1.0
        done = 0.0
        for stage, _, weight in STAGES[self.sport]:
            if stage == self.stage:
                return round(done + weight * self.fraction, 3)
            done += weight
        return 0.0


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.procs: dict[str, subprocess.Popen] = {}
        self.cancelled: set[str] = set()
        self.lock = threading.Lock()
        self.slots = threading.Semaphore(MAX_CONCURRENT)
        self.load()

    def load(self) -> None:
        """Jobs from earlier server runs, from each job folder's status.json. A job
        that was still queued or running when the server stopped is marked failed:
        its worker died with the server."""
        root = self.jobs_dir()
        if not root.is_dir():
            return
        for folder in root.iterdir():
            path = folder / "status.json"
            try:
                job = Job(**json.loads(path.read_text()))
            except (OSError, ValueError, TypeError):
                continue
            if job.sport not in STAGES:
                continue
            if job.status in ("queued", "running"):
                job.status, job.message = "failed", "Analysis failed"
                job.error = "The server stopped while this analysis was running. Start it again."
                job.finished = job.finished or time.time()
                self._save(job)
            self.jobs[job.id] = job

    def _save(self, job: Job) -> None:
        folder = self.folder(job.id)
        if not folder.is_dir():
            return
        tmp = folder / "status.partial.json"
        tmp.write_text(json.dumps(asdict(job)))
        tmp.replace(folder / "status.json")

    def jobs_dir(self) -> Path:
        return data_dir() / "jobs"

    def create(self, *, sport: str, upload: dict, settings: dict, trim_start: float,
               trim_end: float | None, consent: bool) -> Job:
        if sport not in STAGES:
            raise ValueError("Choose Basketball, Running, Squat Analysis or Standing Jump Analysis.")
        # Validate settings early, in this process, so the user sees the error now.
        SPORT_SETTINGS[sport].from_user(settings)

        duration = upload["duration"]
        trim_start = max(0.0, float(trim_start or 0.0))
        trim_end = None if trim_end in (None, "") else float(trim_end)
        if trim_end is not None and trim_end >= duration - 1e-3:
            trim_end = None
        if trim_start >= (trim_end or duration) - 2.0:
            raise ValueError("The trimmed clip must be at least 2 seconds long.")

        if upload.get("sample_of"):
            if upload["sample_of"] != sport:
                raise ValueError(f"This is the {upload['sample_of']} sample clip; choose "
                                 f"{upload['sample_of'].title()} to analyze it.")
            provider = "fixture"
        elif mode() == "fixture":
            raise PermissionError(
                "Fixture mode can only analyze the bundled synthetic sample clip. Its results are "
                "simulated and would say nothing about your video. Set VLMRUN_API_KEY on the "
                "server to analyze your own clips.")
        else:
            if not api_key():
                raise PermissionError("Live analysis needs VLMRUN_API_KEY set on the server.")
            if not consent:
                raise PermissionError("Confirm that the clip may be uploaded to the model provider.")
            limit = live_limit()
            if limit is not None and (trim_end or duration) - trim_start > limit:
                raise ValueError(f"Trim the clip to at most {limit:.0f} seconds for live analysis "
                                 "(model calls are billed per frame; the limit is "
                                 "SPORTS_HELPERS_MAX_SECONDS on the server).")
            provider = "vlmrun"

        job = Job(id=uuid.uuid4().hex, sport=sport, upload_id=upload["id"], provider=provider,
                  trim_start=trim_start, trim_end=trim_end)
        folder = self.jobs_dir() / job.id
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps({
            "sport": sport, "source": upload["source"], "provider": provider,
            "settings": settings, "trim_start": trim_start, "trim_end": trim_end,
            "cache_dir": str(data_dir() / "cache"), "upload": {k: upload[k] for k in (
                "filename", "sha256", "duration", "fps", "width", "height")},
        }))
        with self.lock:
            self.jobs[job.id] = job
        self._save(job)
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def recent(self, limit: int = 30) -> list[dict]:
        """The latest analyses, newest first, with their clip and a one-line summary."""
        out = []
        with self.lock:   # forget jobs whose folder is gone (swept at startup, or deleted by hand)
            for job_id in [i for i, j in self.jobs.items()
                           if j.status not in ("queued", "running") and not self.folder(i).is_dir()]:
                self.jobs.pop(job_id, None)
        for job in sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)[:limit]:
            try:
                spec = json.loads((self.folder(job.id) / "job.json").read_text())
            except (OSError, ValueError):
                spec = {}
            upload = spec.get("upload") or {}
            seconds = None
            if upload.get("duration"):
                seconds = round((job.trim_end or upload["duration"]) - (job.trim_start or 0.0), 1)
            out.append({"id": job.id, "sport": job.sport, "sport_name": SPORT_NAMES.get(job.sport, job.sport),
                        "status": job.status, "created": job.created, "finished": job.finished,
                        "provider": job.provider, "filename": upload.get("filename"),
                        "clip_seconds": seconds, "error": job.error,
                        "headline": headline(job.sport, self.result(job.id)) if job.status == "completed" else ""})
        return out

    def delete(self, job_id: str) -> None:
        """Remove a finished analysis and its files. Raises ValueError while it still runs."""
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job.status in ("queued", "running"):
            raise ValueError("Cancel the analysis before deleting it.")
        with self.lock:
            self.jobs.pop(job_id, None)
        shutil.rmtree(self.folder(job_id), ignore_errors=True)
        forget_history(job_id)

    def folder(self, job_id: str) -> Path:
        return self.jobs_dir() / job_id

    def result(self, job_id: str) -> dict | None:
        path = self.folder(job_id) / "result.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def cancel(self, job_id: str) -> Job | None:
        job = self.jobs.get(job_id)
        if job is None or job.status not in ("queued", "running"):
            return job
        self.cancelled.add(job_id)
        proc = self.procs.get(job_id)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if job.status == "queued":
            self._finish(job, "cancelled", "Cancelled before it started.")
        return job

    def _finish(self, job: Job, status: str, message: str, error: str | None = None) -> None:
        job.status, job.message, job.error, job.finished = status, message, error, time.time()
        self._save(job)
        out = self.folder(job.id) / "output"
        if status != "completed":
            shutil.rmtree(out, ignore_errors=True)   # nothing half-written is offered for download

    def _filename(self, job: Job) -> str | None:
        try:
            return json.loads((self.folder(job.id) / "job.json").read_text())["upload"]["filename"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _clip_seconds(self, job: Job) -> float | None:
        try:
            spec = json.loads((self.folder(job.id) / "job.json").read_text())
            duration = float(spec["upload"]["duration"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return (job.trim_end or duration) - (job.trim_start or 0.0)

    def _run(self, job: Job) -> None:
        with self.slots:
            if job.id in self.cancelled:
                if job.status == "queued":
                    self._finish(job, "cancelled", "Cancelled before it started.")
                return
            job.status, job.message, job.started = "running", "Starting", time.time()
            self._save(job)
            env = {k: v for k, v in os.environ.items() if k != "VLMRUN_API_KEY"}
            env.update({"PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg",
                        "PYTHONPATH": str(REPO_DIR)})
            key = api_key()
            if job.provider == "vlmrun":
                env["VLMRUN_API_KEY"] = key
            log = (self.folder(job.id) / "worker.log").open("w")
            proc = subprocess.Popen([sys.executable, "-m", "webapp.worker", str(self.folder(job.id))],
                                    stdout=subprocess.PIPE, stderr=log, text=True, cwd=str(REPO_DIR),
                                    env=env)
            self.procs[job.id] = proc
            timer = threading.Timer(job_timeout(self._clip_seconds(job)), proc.kill)
            timer.daemon = True
            timer.start()
            final = None
            try:
                for line in proc.stdout:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get("type") == "progress":
                        job.stage, job.fraction = event["stage"], event["fraction"]
                        job.message = event.get("message", "")
                    else:
                        final = event
                proc.wait()
            finally:
                timer.cancel()
                log.close()
                self.procs.pop(job.id, None)
            if key:   # belt and braces: the worker never prints the key, but scrub its log anyway
                path = self.folder(job.id) / "worker.log"
                path.write_text(path.read_text().replace(key, "[redacted]"))
            if job.id in self.cancelled:
                self._finish(job, "cancelled", "Cancelled. Partial outputs were deleted.")
            elif final and final.get("type") == "done" and proc.returncode == 0:
                self._finish(job, "completed", "Analysis complete")
                result = self.result(job.id)
                if job.provider == "vlmrun":
                    record_cost(job.sport, self._clip_seconds(job), result_cost(result))
                record_history(job, result, self._filename(job))
            elif final and final.get("type") == "error":
                msg = final.get("message", "Analysis failed")
                self._finish(job, "failed", "Analysis failed", msg.replace(key, "[redacted]") if key else msg)
            else:
                self._finish(job, "failed", "Analysis failed",
                             "The analysis process stopped unexpectedly (timeout or crash).")

    def shutdown(self) -> None:
        for proc in list(self.procs.values()):
            if proc.poll() is None:
                proc.kill()


def sweep_old(days: float | None = None) -> None:
    """Delete uploads and jobs older than *days* (default KEEP_DAYS; the cache is kept).
    0 or less keeps everything."""
    days = KEEP_DAYS if days is None else days
    if days <= 0:
        return
    cutoff = time.time() - days * 86400
    for root in (uploads_dir(), data_dir() / "jobs"):
        if not root.is_dir():
            continue
        for item in root.iterdir():
            try:
                if item.is_dir() and item.stat().st_mtime < cutoff:
                    shutil.rmtree(item, ignore_errors=True)
            except OSError:
                pass
