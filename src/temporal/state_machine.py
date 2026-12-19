"""Safety-biased N-frame temporal filter and state machine for WalkWithMe (Milestone 1.6).

Turns noisy per-frame detector boxes (which include 1-3 frame false-walk spikes,
motion-blur boxes, and ~1 Hz countdown blinks) into stable WALK / COUNTDOWN /
DONT_WALK / NONE decisions and one-shot announcement events.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import yaml


class SignalState(str, Enum):
    NONE = "none"
    DONT_WALK = "dont_walk"
    COUNTDOWN = "countdown"
    WALK = "walk"


@dataclass
class TemporalConfig:
    conf_walk: float = 0.35
    conf_dont_walk: float = 0.25
    conf_countdown: float = 0.25
    max_box_frac: float = 0.40
    min_box_px: float = 8.0

    block_walk_on_conflict: bool = True
    conf_conflict_stop: float = 0.25

    track_iou_min: float = 0.20
    max_center_jump_frac: float = 0.15

    walk_k: int = 6
    walk_m: int = 7
    walk_min_consec: int = 4
    stop_k: int = 3
    stop_m: int = 4

    walk_hold_frames: int = 4
    stop_hold_frames: int = 12
    countdown_hold_frames: int = 20
    countdown_sticky_on_dont: int = 18

    announce_cooldown_sec: float = 2.5

    @classmethod
    def from_yaml(cls, path: Path | str) -> "TemporalConfig":
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class FrameDecision:
    state: SignalState
    announce: SignalState | None
    raw_obs: str
    primary_box: list[float] | None
    primary_conf: float
    walk_streak: int
    conflict: bool


def _iou_xyxy(a: list[float], b: list[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def _center_dist(a: list[float], b: list[float]) -> float:
    ax, ay = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
    bx, by = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
    return math.hypot(ax - bx, ay - by)


class SignalStateMachine:
    """Tracks the primary signal across frames and enforces safety hysteresis."""

    def __init__(self, cfg: TemporalConfig | None = None, fps: float = 30.0) -> None:
        self.cfg = cfg or TemporalConfig()
        self.fps = fps
        self.state = SignalState.NONE
        self.frame_idx = 0
        self.missed = 0
        self.cd_since_seen = 999
        self.track_box: list[float] | None = None
        self.walk_hist: deque[bool] = deque(maxlen=self.cfg.walk_m)
        self.dont_hist: deque[bool] = deque(maxlen=self.cfg.stop_m)
        self.cd_hist: deque[bool] = deque(maxlen=self.cfg.stop_m)
        self.walk_consec = 0
        self.last_announced_state: SignalState = SignalState.NONE
        self.last_announced_t: dict[SignalState, float] = {}

    def _valid_dets(self, dets: list[dict], w: int, h: int) -> list[dict]:
        floors = {
            "walk": self.cfg.conf_walk,
            "dont_walk": self.cfg.conf_dont_walk,
            "countdown": self.cfg.conf_countdown,
        }
        out = []
        for d in dets:
            cls = d["cls"]
            if cls not in floors or d["conf"] < floors[cls]:
                continue
            x0, y0, x1, y1 = d["xyxy"]
            bw, bh = x1 - x0, y1 - y0
            if bw < self.cfg.min_box_px or bh < self.cfg.min_box_px:
                continue
            if bw / max(w, 1) > self.cfg.max_box_frac or bh / max(h, 1) > self.cfg.max_box_frac:
                continue
            out.append(d)
        return out

    def _pick_primary(self, valid: list[dict], w: int, h: int) -> dict | None:
        if not valid:
            return None
        if self.track_box is not None:
            diag = math.hypot(w, h)
            matched = []
            for d in valid:
                iou = _iou_xyxy(self.track_box, d["xyxy"])
                dist = _center_dist(self.track_box, d["xyxy"]) / max(diag, 1.0)
                if iou >= self.cfg.track_iou_min or dist <= self.cfg.max_center_jump_frac:
                    matched.append((iou - dist, d["conf"], d))
            if matched:
                return max(matched, key=lambda x: (x[0], x[1]))[2]
        # Otherwise pick highest confidence (tie-break: closer to image center)
        cx_mid, cy_mid = w * 0.5, h * 0.45
        return max(
            valid,
            key=lambda d: (
                d["conf"],
                -math.hypot((d["xyxy"][0] + d["xyxy"][2]) * 0.5 - cx_mid,
                            (d["xyxy"][1] + d["xyxy"][3]) * 0.5 - cy_mid),
            ),
        )

    def update(self, dets: list[dict], frame_w: int, frame_h: int,
               t_sec: float | None = None) -> FrameDecision:
        t = self.frame_idx / self.fps if t_sec is None else t_sec
        self.frame_idx += 1

        valid = self._valid_dets(dets, frame_w, frame_h)
        primary = self._pick_primary(valid, frame_w, frame_h)

        # Safety conflict check: if a stop/countdown signal is simultaneously active
        # (e.g. perpendicular crossing), never allow a walk transition.
        has_stop = any(
            d["cls"] in ("dont_walk", "countdown") and d["conf"] >= self.cfg.conf_conflict_stop
            for d in valid
        )
        has_walk = any(d["cls"] == "walk" for d in valid)
        conflict = bool(has_walk and has_stop and self.cfg.block_walk_on_conflict)

        obs = "none"
        if primary is not None:
            self.missed = 0
            self.track_box = list(primary["xyxy"])
            obs = primary["cls"]
            if obs == "walk" and conflict:
                # Prefer the conflicting stop observation instead of walk
                stops = [d for d in valid if d["cls"] in ("dont_walk", "countdown")]
                primary = max(stops, key=lambda d: d["conf"])
                obs = primary["cls"]
                self.track_box = list(primary["xyxy"])
        else:
            self.missed += 1

        # While in COUNTDOWN, a brief dont_walk frame is usually the hand-blink transition;
        # map it to countdown within countdown_sticky_on_dont so state doesn't chatter.
        effective_obs = obs
        if obs == "countdown":
            self.cd_since_seen = 0
        else:
            self.cd_since_seen += 1
            if (obs == "dont_walk" and self.state == SignalState.COUNTDOWN
                    and self.cd_since_seen <= self.cfg.countdown_sticky_on_dont):
                effective_obs = "countdown"

        self.walk_hist.append(effective_obs == "walk")
        self.dont_hist.append(effective_obs == "dont_walk")
        self.cd_hist.append(effective_obs == "countdown")
        self.walk_consec = self.walk_consec + 1 if effective_obs == "walk" else 0

        walk_confirmed = (
            sum(self.walk_hist) >= self.cfg.walk_k
            and self.walk_consec >= self.cfg.walk_min_consec
            and not conflict
        )
        cd_confirmed = sum(self.cd_hist) >= self.cfg.stop_k
        dont_confirmed = sum(self.dont_hist) >= self.cfg.stop_k

        prev_state = self.state
        if walk_confirmed:
            self.state = SignalState.WALK
        elif prev_state == SignalState.WALK and effective_obs in ("dont_walk", "countdown"):
            # Safety: WALK must never outlive contrary evidence. Without this, alternating
            # walk/stop frames confirm neither state, and since a signal is seen every frame
            # the miss-hold never expires, so WALK stuck forever. Any unconfirmed stop
            # observation drops WALK at once; re-entering WALK needs full confirmation.
            self.state = SignalState(effective_obs)
        elif cd_confirmed:
            self.state = SignalState.COUNTDOWN
        elif dont_confirmed:
            self.state = SignalState.DONT_WALK
        elif primary is None:
            hold = {
                SignalState.WALK: self.cfg.walk_hold_frames,
                SignalState.COUNTDOWN: self.cfg.countdown_hold_frames,
                SignalState.DONT_WALK: self.cfg.stop_hold_frames,
                SignalState.NONE: 0,
            }[self.state]
            if self.missed > hold:
                self.state = SignalState.NONE
                self.track_box = None

        announce: SignalState | None = None
        if self.state != SignalState.NONE and self.state != prev_state:
            last_t = self.last_announced_t.get(self.state, -1e9)
            if self.state != self.last_announced_state or (t - last_t) >= self.cfg.announce_cooldown_sec:
                announce = self.state
                self.last_announced_state = self.state
                self.last_announced_t[self.state] = t

        return FrameDecision(
            state=self.state,
            announce=announce,
            raw_obs="conflict" if conflict else obs,
            primary_box=list(primary["xyxy"]) if primary is not None else None,
            primary_conf=float(primary["conf"]) if primary is not None else 0.0,
            walk_streak=self.walk_consec,
            conflict=conflict,
        )
