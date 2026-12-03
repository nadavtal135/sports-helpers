"""Explicit per-run settings for the basketball pipeline.

The reference (jeremyipark/vision-demos ``basketball/config.py``, Apache-2.0,
commit c06cfb78ccd8e2c63629222695aac710fe4c199c) keeps these as module
constants mutated per run. Here they are a frozen dataclass passed into the
pipeline, so nothing global changes between runs. Defaults are the reference's
unless a comment says otherwise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

# Bump when the analysis can produce different output for the same inputs.
# Part of the analysis cache key and recorded in every result.
PIPELINE_VERSION = "basketball-1.0.0"


@dataclass(frozen=True)
class Gateway:
    base_url: str = "https://gateway.vlm.run/v1/openai"
    request_timeout: float = 1800.0
    pose_model: str = "usyd-community/vitpose-plus-large"
    sam_model: str = "facebook/sam3.1"
    precision: int = 4


@dataclass(frozen=True)
class Settings:
    # Video
    inference_height: int = 720     # reference: 1080; coordinates are normalized either way
    export_height: int = 720
    convert_crf: int = 23
    output_crf: int = 20
    # Pose
    pose_fps: float = 15.0          # detector cadence; pose still runs on every frame
    max_persons: int = 1
    # New: clips longer than this go to the pose model in pieces of at most this length
    # (running.src.pose_chunks), each its own cached request; shorter clips are sent whole.
    pose_chunk_seconds: float = 120.0
    person_iou: float = 0.6
    # Hoop
    hoop_prompt: str = "basketball hoop"
    hoop_frame_seconds: float | None = None   # set: one hoop from this frame for the whole clip
    rim_diameter_m: float = 0.49
    # New: which hoop when SAM finds several (see src/hoop.py CHOICES). "auto" takes
    # the largest rim, then switches to another if the ball is seen dropping through it.
    hoop_choice: str = "auto"
    # New: the owner's own rim, "cx,cy,width" in pixels of the analysis frame (set by the
    # "Fix the rim" tool in the results). When set, SAM is not asked for the hoop and this
    # rim is used for the whole clip. Empty: located by SAM as usual.
    rim_override: str = ""
    # New: camera cuts (src/scenes.py). The hoop is located once per camera segment,
    # and again every hoop_resample_seconds within a long one (a moving camera).
    scene_cut_threshold: float = 12.0    # mean abs frame difference (0-255) for a cut
    hoop_resample_seconds: float = 20.0
    min_hoop_segment_seconds: float = 1.0   # shorter segments get no hoop (no shot fits)
    max_hoop_segments: int = 16             # SAM calls per clip, at most
    hoop_disagree_rims: float = 0.75        # warn when one camera segment's hoops differ this much
    # New: a smaller move of the rim estimate within one camera segment means the rim
    # itself is read unreliably (a contaminated mask): warn and point at hoop_check.png.
    hoop_rim_unstable_rims: float = 0.3
    # Ball
    ball_prompt: str = "basketball"
    ball_before_seconds: float = 0.6
    ball_after_seconds: float = 2.4
    ball_stride: int = 1
    ball_min_score: float = 0.5
    ball_size_tolerance: float = 0.35
    ball_draw_size_tolerance: float = 0.6
    ball_extend_seconds: float = 1.5
    ball_max_extensions: int = 2
    # New: each shot's ball window starts ball_before_seconds before its hands-up even
    # when that overlaps the previous shot's window (a quick second shot used to start
    # where the last window ended, at or after its own release). Overlapping frames
    # are tracked twice, at most this long; their detections are merged, not replaced.
    ball_max_overlap_seconds: float = 0.6
    # New: motion-blur rescue (ball.select). In a frame with no accepted ball, a box
    # stretched along the ball's motion is accepted if its SHORT side is ball-sized,
    # it lies on the path predicted from the sightings just before, and the ball was
    # moving fast enough to blur. Such boxes may score as low as ball_rescue_min_score.
    ball_blur_rescue: bool = True
    ball_rescue_min_score: float = 0.3
    ball_rescue_max_stretch: float = 2.5    # long side / diameter, at most
    # New: a ball that stays put longer than this (within 0.3 diameters: on a chair, a
    # rack, a bag) is never the shot ball (ball.static_boxes). 0 turns it off.
    ball_static_seconds: float = 0.5
    # New: continuity gate (ball.select): within 0.3 s of the last sighting, a box must
    # be reachable at this speed and near the path the recent motion predicts.
    ball_max_speed_mps: float = 12.0
    # New: when a shot's track ends at the rim, look for the ball in the net with a
    # colour/motion search in a crop around the hoop (net_search; no model calls).
    # New: a ball box on a person's head (within ball_head_reach head sizes of the
    # head keypoints, head-sized), that neither moves on its own (ball_head_min_speed
    # box sizes per frame relative to the head) nor looks orange, is a head: SAM's
    # "basketball" matched a coach's bald head on a real clip (ball.head_boxes).
    ball_head_filter: bool = True
    ball_head_reach: float = 0.7
    ball_head_min_speed: float = 0.25
    ball_net_search: bool = True
    net_search_seconds: float = 1.5
    # Shots
    shot_armed_below: str = "shoulder"
    # Two hands-up spans closer than this are one shot. Lowered from the reference's
    # 1.5 s: a second span only starts after the wrists drop below the shoulders
    # again (armed), so this only needs to absorb detection jitter, and 1.5 s merged
    # real back-to-back shots ~2-2.5 s apart into one.
    shot_min_gap_seconds: float = 0.75
    shooting_hand: str = "auto"
    held_reach: float = 1.5
    # Make / miss
    rim_inner_fraction: float = 0.80
    net_min_seconds: float = 0.15   # no longer a hard floor; still counts as net drag (see judge)
    net_side_tolerance: float = 0.35
    rebound_margin_rims: float = 0.15
    rim_gap_seconds: float = 0.5
    # New: the longest gap in ball observations a verdict may bridge after the
    # rim crossing (through the net). Longer, or no observation at all = unknown.
    evidence_gap_seconds: float = 0.3
    # New: a "never above the rim" miss needs the ball tracked this long after release.
    min_flight_seconds: float = 0.8
    # New: net timing scales with the clip (see shots.judge): a ball falling through
    # the net faster than free fall from its entry speed (by this fraction) is not
    # in it; slower than net_slow_factor × free fall counts as net drag (evidence).
    fall_speed_tolerance: float = 0.25
    net_slow_factor: float = 1.3
    # New: shot-attempt check (see shots.not_a_shot). OFF by default: on a real clip it
    # dropped a real shot, and a wrongly dropped shot is worse than an extra UNKNOWN
    # (unknowns are excluded from FG% and stay visible). When on, a pose-only candidate
    # whose ball is seen moving away from the hoop below the rim is kept as UNKNOWN
    # ("possible non-shot"); it is dropped only if the stricter clearly_not_a_shot
    # test also passes.
    shot_attempt_check: bool = False
    attempt_window_seconds: float = 1.0      # after the release
    attempt_min_observations: int = 5        # ball sightings needed to decide at all
    attempt_recede_rims: float = 0.5         # moved this many rim widths away from the hoop
    # How soon after the release the ball must have receded (shots.not_a_shot): only
    # its first moves count, so a later bounce back towards the hoop can't cancel them.
    attempt_early_seconds: float = 0.5
    # New: a pose-only hands-up whose ball is seen in the hands before it and again
    # within this long after it (once the hands are down), never above the rim in
    # between, had no release (shots.ball_stayed). It stays listed as "possible
    # non-shot: ball stayed with the player" but is not counted in attempts unless
    # the owner marks it. Only UNKNOWN shots are checked; nothing is removed.
    pose_hold_check: bool = True
    pose_hold_window_seconds: float = 1.0
    ball_diameter_m: float = 0.239
    front_of_rim_size: float = 1.2
    # Elbow (projected 2D angle, side-on shots only)
    side_on_max_shoulder_ratio: float = 0.55
    elbow_min_projected: float = 0.5
    set_window_seconds: float = 0.3
    # Court (an estimate from one camera)
    # Horizontal field of view of the camera. None = auto: 70° (a phone's main lens) across
    # the long side of the frame, so a portrait clip gets the narrower angle across its
    # width (about 43° for 9:16). See court.auto_hfov.
    camera_hfov_degrees: float | None = None
    player_height_m: float = 1.75
    court_yaw_degrees: float = 0.0
    three_point_radius_m: float = 6.75
    free_throw_distance_m: float = 4.19
    # Video overlay
    verdict_seconds: float = 1.2
    ball_trail_seconds: float = 0.5
    ball_fill_seconds: float = 0.33
    hot_streak: int = 3

    def as_dict(self) -> dict:
        return asdict(self)


# What the browser may change, with bounds. Everything else keeps its default.
USER_SETTINGS = {
    "shooting_hand": {"type": "choice", "choices": ["auto", "left", "right"],
                      "label": "Shooting hand"},
    "shot_attempt_check": {"type": "choice", "choices": [False, True], "labels": ["Off", "On"],
                           "label": "Flag possible non-shots",
                           "help": "Hands up but the ball went away from the hoop: shown as unknown. "
                                   "Off by default."},
    "rim_override": {"type": "text", "hidden": True, "label": "Rim position (from Fix the rim)"},
    "hoop_choice": {"type": "choice", "choices": ["auto", "largest", "highest_score", "left", "right"],
                    "labels": ["Auto (largest rim, or the one the ball goes through)",
                               "Largest rim", "Highest detection score",
                               "Leftmost hoop in frame", "Rightmost hoop in frame"],
                    "label": "Hoop", "help": "When more than one hoop is visible."},
    "player_height_m": {"type": "float", "min": 1.2, "max": 2.3, "default": 1.75,
                        "label": "Shooter height (m)", "help": "Scales estimated court distances."},
    "camera_hfov_degrees": {"type": "float", "min": 25, "max": 120, "default": None, "optional": True,
                            "label": "Camera horizontal field of view (°)",
                            "help": "Empty = auto: about 70° for a phone's main lens in landscape, "
                                    "about 43° in portrait (9:16)."},
    "court_yaw_degrees": {"type": "float", "min": -45, "max": 45, "default": 0,
                          "label": "Camera yaw (°)",
                          "help": "Turns the court if the camera is not square to the backboard."},
    "three_point_radius_m": {"type": "choice", "choices": [6.75, 7.24, 6.02],
                             "labels": ["FIBA (6.75 m)", "NBA (7.24 m)", "US high school (6.02 m)"],
                             "label": "Three-point line"},
}

GUIDANCE = [
    "One shooter and one ball; keep other players out of frame.",
    "Phone on a tripod or set down: the camera must not move.",
    "Landscape or portrait, with the whole hoop (rim and net) and the shooter's full body in shot.",
    "Good light; avoid shooting straight into the sun or a bright window.",
    "Side-on views give the most useful (projected) elbow angles.",
]


def parse_rim(text: str) -> tuple[float, float, float]:
    """``(cx, cy, width)`` from "cx,cy,width" (analysis-frame pixels). Raises ValueError."""
    try:
        cx, cy, width = (float(v) for v in str(text).split(","))
    except ValueError:
        raise ValueError("Rim position must be three numbers: center x, center y, width") from None
    if not (width >= 4 and cx >= 0 and cy >= 0):
        raise ValueError("Rim position: the rim must be at least 4 px wide, inside the frame")
    return cx, cy, width


def from_user(overrides: dict | None) -> Settings:
    clean = {}
    for key, value in (overrides or {}).items():
        spec = USER_SETTINGS.get(key)
        if spec is None:
            raise ValueError(f"unknown basketball setting {key!r}")
        if spec["type"] == "choice":
            match = [c for c in spec["choices"] if str(c).lower() == str(value).lower()]
            if not match:
                raise ValueError(f"{spec['label']} must be one of {spec['choices']}")
            value = match[0]
        elif spec["type"] == "text":
            value = "" if value is None else str(value).strip()
            if key == "rim_override" and value:
                parse_rim(value)               # raises ValueError when malformed
        elif spec.get("optional") and (value is None or str(value).strip() == ""):
            value = None                       # empty: the automatic value
        else:
            value = float(value)
            if not spec["min"] <= value <= spec["max"]:
                raise ValueError(f"{spec['label']} must be between {spec['min']} and {spec['max']}")
        clean[key] = value
    return Settings(**clean)
