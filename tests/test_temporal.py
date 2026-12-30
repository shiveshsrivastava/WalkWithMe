"""Unit tests for Milestone 1.6 temporal filtering and announcement state machine."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from temporal.state_machine import SignalState, SignalStateMachine, TemporalConfig

W, H = 2160, 3840
BOX = [800.0, 1200.0, 900.0, 1300.0]


def _det(cls: str, conf: float = 0.70, box: list[float] | None = None) -> dict:
    return {"cls": cls, "conf": conf, "xyxy": box or BOX}


def test_rejects_isolated_walk_spikes() -> None:
    sm = SignalStateMachine(TemporalConfig())
    decisions = []
    # 3-frame high-confidence false-walk burst
    for i in range(3):
        decisions.append(sm.update([_det("walk", 0.90)], W, H, t_sec=i / 30.0))
    for i in range(3, 15):
        decisions.append(sm.update([], W, H, t_sec=i / 30.0))
    assert all(d.state == SignalState.NONE for d in decisions)
    assert all(d.announce is None for d in decisions)


def test_rejects_oversized_blur_glitch_box() -> None:
    sm = SignalStateMachine(TemporalConfig())
    huge = [0.0, 0.0, float(W), float(H) * 0.65]
    for i in range(12):
        d = sm.update([_det("walk", 0.85, huge)], W, H, t_sec=i / 30.0)
        assert d.state == SignalState.NONE


def test_confirms_sustained_walk_and_announces_once() -> None:
    sm = SignalStateMachine(TemporalConfig())
    announced = []
    for i in range(20):
        d = sm.update([_det("walk", 0.65)], W, H, t_sec=i / 30.0)
        if d.announce is not None:
            announced.append((i, d.announce))
    assert len(announced) == 1
    assert announced[0][1] == SignalState.WALK
    assert announced[0][0] >= 5  # requires walk_k=6 of walk_m=7


def test_blocks_walk_on_simultaneous_stop_conflict() -> None:
    sm = SignalStateMachine(TemporalConfig())
    other_box = [100.0, 1200.0, 200.0, 1300.0]
    for i in range(10):
        d = sm.update([_det("walk", 0.80, BOX), _det("dont_walk", 0.50, other_box)], W, H, t_sec=i / 30.0)
        assert d.conflict is True
        assert d.state != SignalState.WALK


def test_countdown_bridges_half_second_blink_and_dont_flicker() -> None:
    cfg = TemporalConfig()
    sm = SignalStateMachine(cfg)
    states = []
    # Enter COUNTDOWN cleanly
    for i in range(6):
        states.append(sm.update([_det("countdown", 0.70)], W, H, t_sec=i / 30.0).state)
    assert states[-1] == SignalState.COUNTDOWN
    # Brief dont_walk flicker + 15-frame (0.5s) miss during hand blink -> stay in COUNTDOWN
    for i in range(6, 9):
        states.append(sm.update([_det("dont_walk", 0.65)], W, H, t_sec=i / 30.0).state)
    for i in range(9, 24):
        states.append(sm.update([], W, H, t_sec=i / 30.0).state)
    assert all(s == SignalState.COUNTDOWN for s in states[3:])
    # Sustained miss past hold window clears to NONE
    for i in range(24, 50):
        d = sm.update([], W, H, t_sec=i / 30.0)
    assert d.state == SignalState.NONE


def _enter_walk(sm: SignalStateMachine, n: int = 10) -> int:
    for i in range(n):
        d = sm.update([_det("walk", 0.80)], W, H, t_sec=i / 30.0)
    assert d.state == SignalState.WALK
    return n


def test_walk_never_survives_flickering_stop_evidence() -> None:
    # Regression: alternating walk/dont_walk confirmed neither state, so WALK stuck forever.
    for pattern in (["dont_walk", "walk"], ["dont_walk", "dont_walk", "walk", "walk"]):
        sm = SignalStateMachine(TemporalConfig())
        i = _enter_walk(sm)
        for k in range(60):
            d = sm.update([_det(pattern[k % len(pattern)], 0.80)], W, H, t_sec=(i + k) / 30.0)
            if pattern[k % len(pattern)] != "walk":
                assert d.state != SignalState.WALK, (pattern, k)
        # Flicker never sustains 4 consecutive walk frames, so WALK must not come back either
        assert d.state != SignalState.WALK, pattern


def test_single_stop_frame_ends_walk_and_is_announced() -> None:
    sm = SignalStateMachine(TemporalConfig())
    i = _enter_walk(sm)
    d = sm.update([_det("dont_walk", 0.80)], W, H, t_sec=i / 30.0)
    assert d.state == SignalState.DONT_WALK
    assert d.announce == SignalState.DONT_WALK
    # Walk -> countdown is the normal phase change and is immediate too
    sm2 = SignalStateMachine(TemporalConfig())
    i = _enter_walk(sm2)
    d = sm2.update([_det("countdown", 0.80)], W, H, t_sec=i / 30.0)
    assert d.state == SignalState.COUNTDOWN


def test_brief_miss_during_walk_still_holds() -> None:
    # A missed frame (no detection) is not contrary evidence: WALK holds within walk_hold_frames.
    sm = SignalStateMachine(TemporalConfig())
    i = _enter_walk(sm)
    for k in range(2):
        d = sm.update([], W, H, t_sec=(i + k) / 30.0)
        assert d.state == SignalState.WALK


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("ALL TESTS PASSED")
