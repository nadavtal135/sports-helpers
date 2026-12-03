# What's new

Changes since the Standing Jump fixes (PR #16), newest last. Each one has its own tests;
`python -m pytest -q` runs them all.

## Longer clips

- **Up to 20 minutes live** (was 180 s). `SPORTS_HELPERS_MAX_SECONDS` sets the cap; `0`
  removes it. A job may run for up to 12 × the clip's length (at least an hour).
- **Pose in pieces.** A clip over 2 minutes goes to the pose model in 2-minute pieces, each
  cached on its own. The replies are joined with clip-wide frame numbers and one track
  per person. Clips of 2 minutes or less are sent exactly as before (same cache entries).
- **Uploads up to 4 GB** (was 1 GB), so a 20-minute phone clip fits.
- **Steadier long runs.** Gateway calls are also retried on rate limits and dropped
  connections; if a job still fails, Try again continues from the replies already received.
- **Cost before and after.** In live mode the setup screen estimates the model cost from
  your own earlier billed runs (`data/costs.jsonl`); each live result states what it cost.

## Over time

- **Running:** cadence and contact per 30 s window (clips of 90 s or more), or per minute
  (3 minutes or more), with the drift from the first to the last window and the left/right
  contact asymmetry (`cadence_windows.csv`).
- **Squat:** a long session is split into sets at rests of 15 s or more, with reps, rest,
  median tempo and how much the ascent slowed within each set.
- **Standing jump:** flight time and added landing bend by attempt, from 6 attempts.
- **Basketball:** FG% per block of 10 shots, from 20 shots; makes and FG% by estimated
  distance; form consistency (projected elbow at set and release, motion-to-release time)
  for makes against misses.
- **Your progress** on the home screen: one trend per analysis across your own clips
  (`data/history.jsonl`, kept after the clips are cleared).

## Basketball review

- **Hands up, no release.** A pose-only hands-up whose ball is back in the hands within
  1 s is listed as "possible non-shot: ball stayed with the player" and not counted
  unless you mark it.
- **Add a missed shot.** Enter a time and make/miss; it is listed as "added by you",
  counted, and marked in `shots_reviewed.csv`.
- **Agreement with your review.** The results say how often the automatic call matched your marks; `python -m basketball.evaluate` totals it over all your reviewed clips (a running accuracy measure from your own labels).
- **Fix the rim.** Click the rim's two edges on the frame and analyze again with that rim
  (cached replies are reused; SAM is not asked for the hoop).
- **Portrait clips** are welcome; the camera field of view is automatic from the frame's
  shape (70° across the long side), so portrait court distances are no longer too wide.

## Everyday use

- **Recent analyses** on the home screen: open or delete earlier results.
  `SPORTS_HELPERS_KEEP_DAYS` (default 7; `0` keeps them) sets how long they are kept.
- **Change settings and analyze again:** back to the setup screen with the same clip, trim
  and settings (a rim fixed by hand is kept); cached replies are reused.
- **Print or save as PDF:** the results as a report, without controls or videos.
- **On your phone:** `start.bat --lan` serves phones on the same Wi-Fi, behind an access
  code, so you can film, upload and read results on the phone; "Record a clip" opens the
  phone's camera.
- **Arrow keys** step the result video one frame.
- **Progress** shows the time so far and a rough time left, also in the browser tab's title
  ("✓ Results ready" when done), so a long job can run in a background tab.
- **Updates:** the launcher says when `main` has newer changes than this folder;
  `update.bat` / `update.sh` switch the folder to the latest `main` (they stop if you
  have local edits).
- **FFmpeg on Windows:** if it is missing, the launcher offers to install it with winget and
  uses it straight away.
- **Troubleshooting** in the README for the problems seen so far.
