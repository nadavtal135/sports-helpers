"""ViTPose on a long clip, in pieces (new, not in the reference).

Live analysis used to stop at 180 s per clip, and every clip went to the pose model
as one request. A longer clip is now split into pieces of at most *chunk_frames*
frames (``pose_chunk_seconds``; 120 s by default, inside the length that was always
sent in one call). Each piece is its own cached request; the replies are merged
into one payload with clip-wide frame numbers, and a person keeps one track id
across the joins (matched by box overlap at the boundary), so shooter selection
and every later step see the same data as from one call. A clip that fits in one
piece is sent exactly as before (same request, same cache entry).
"""

from __future__ import annotations

from pathlib import Path

CONTENT_OBJECT = "vid.pose.kpts"


def chunks(n_frames: int, chunk_frames: int) -> list[tuple[int, int]]:
    """``[(start, length)]`` covering ``[0, n_frames)``; one piece when it fits. The last
    piece absorbs a tail shorter than a quarter piece instead of being sent alone."""
    if chunk_frames <= 0 or n_frames <= chunk_frames:
        return [(0, n_frames)]
    out, start = [], 0
    while start < n_frames:
        length = min(chunk_frames, n_frames - start)
        if n_frames - (start + length) < chunk_frames // 4:
            length = n_frames - start
        out.append((start, length))
        start += length
    return out


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter = (max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
             * max(0.0, min(ay + ah, by + bh) - max(ay, by)))
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def merge(replies: list[tuple[int, dict]], *, link_iou: float = 0.3) -> dict:
    """One pose payload from ``[(start_frame, payload), ...]`` in clip order.

    Frame ids are shifted by each piece's start. Track ids are renumbered clip-wide:
    a track in a new piece takes the id of the track in the previous piece whose box,
    on the last posed frame before the join, overlaps its box on the first posed
    frame after it by at least *link_iou* (best match first); other tracks get new ids.
    """
    frames: list[dict] = []
    items: list[dict] = []
    labels = None
    next_id = 0
    last_boxes: dict = {}          # clip-wide id -> box on the last posed frame so far
    for start, payload in replies:
        content = payload.get("content") or {}
        if content.get("object") != CONTENT_OBJECT:
            raise RuntimeError(f"Expected a video pose payload ({CONTENT_OBJECT}), "
                               f"got {content.get('object')!r}.")
        labels = labels if labels is not None else content.get("kpts_labels")
        piece = [dict(p) for p in content.get("items") or [] if p.get("frame_id") is not None]
        first = min((int(p["frame_id"]) for p in piece), default=None)
        opening = {p.get("track_id"): p.get("bbox_xywh") for p in piece
                   if first is not None and int(p["frame_id"]) == first and p.get("bbox_xywh")}
        pairs = sorted(((_iou(box, last_boxes[old]), tid, old) for tid, box in opening.items()
                        for old in last_boxes), reverse=True)
        mapping, taken = {}, set()
        for score, tid, old in pairs:
            if score >= link_iou and tid not in mapping and old not in taken:
                mapping[tid] = old
                taken.add(old)
        for p in piece:
            tid = p.get("track_id")
            if tid not in mapping:
                mapping[tid] = next_id
                next_id += 1
            p["track_id"] = mapping[tid]
            p["frame_id"] = int(p["frame_id"]) + start
            items.append(p)
        frames.extend({**f, "frame_id": int(f["frame_id"]) + start}
                      for f in content.get("frames") or [] if f.get("frame_id") is not None)
        last = max((p["frame_id"] for p in items if p.get("bbox_xywh")), default=None)
        if last is not None:
            last_boxes = {p["track_id"]: p["bbox_xywh"] for p in items
                          if p["frame_id"] == last and p.get("bbox_xywh")}
        next_id = max([next_id] + [i + 1 for i in mapping.values() if isinstance(i, int)])
    out = {"object": CONTENT_OBJECT, "frames": frames, "items": items}
    if labels is not None:
        out["kpts_labels"] = labels
    return {"content": out}


def run(mp4: Path, n_frames: int, *, chunk_frames: int, fetch, segment, tmp_dir: Path,
        progress=None, check=None) -> tuple[dict, float, bool]:
    """``(payload, cost, all_cached)`` for the whole clip.

    *fetch(video, start, length)* returns ``(payload, cost, cached)`` for one piece. The
    caller owns the request and its cache key. *video* is a no-argument function that
    returns the file to send; for a piece it cuts that piece first, so nothing is cut
    when the reply is cached. *start*/*length* are None for a clip that fits in one
    piece, which keeps its old request and key. *segment(dst, start, length)* writes
    frames ``[start, start + length)`` of *mp4* to *dst*.
    """
    pieces = chunks(n_frames, chunk_frames)
    if len(pieces) == 1:
        return fetch(lambda: mp4, None, None)
    replies, cost, all_cached = [], 0.0, True
    for k, (start, length) in enumerate(pieces):
        if progress:
            progress(k / len(pieces), f"Estimating poses, part {k + 1} of {len(pieces)}")
        seg = Path(tmp_dir) / f"pose_{start}_{length}.mp4"

        def video(seg=seg, start=start, length=length):
            segment(seg, start, length)
            return seg

        try:
            payload, c, hit = fetch(video, start, length)
        finally:
            seg.unlink(missing_ok=True)
        replies.append((start, payload))
        cost += c
        all_cached = all_cached and hit
        if check:
            check()
    return merge(replies), cost, all_cached
