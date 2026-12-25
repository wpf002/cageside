"""Punch, kick, landed and target rules.

A strike is one continuous movement of a hand or foot towards the opponent. All lengths are
divided by the attacker's torso length, so zoom and distance from the camera cancel out.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from cageside.config import StrikeSettings
from cageside.identity import Fighters
from cageside.keypoints import (
    Joint,
    confident_points,
    hip_centre,
    median_ignoring_gaps,
    shoulder_centre,
    torso_length,
)

MAX_GAP_SECONDS = 0.15
SMOOTHING_SECONDS = 0.07
SCALE_WINDOW_SECONDS = 1.0

FIST_REACH = 0.25
FOOT_REACH = 0.25
SHIN_POSITIONS = (0.6, 1.0, 1.0 + FOOT_REACH)

HEAD_ABOVE_SHOULDERS = 0.45
HEAD_RADIUS = 0.28
BODY_RADIUS = 0.3
LEG_RADIUS = 0.18
GUARD_RADIUS = 0.12


class Kind(StrEnum):
    PUNCH = "punch"
    KICK = "kick"


class Outcome(StrEnum):
    LANDED = "landed"
    BLOCKED = "blocked"
    MISSED = "missed"


class Target(StrEnum):
    HEAD = "head"
    BODY = "body"
    LEG = "leg"


class Side(StrEnum):
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class Strike:
    fighter: str
    time: float
    kind: Kind
    side: Side
    outcome: Outcome
    target: Target


@dataclass(frozen=True)
class Limb:
    kind: Kind
    side: Side
    root: Joint
    middle: Joint
    tip: Joint


LIMBS = (
    Limb(Kind.PUNCH, Side.LEFT, Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW, Joint.LEFT_WRIST),
    Limb(Kind.PUNCH, Side.RIGHT, Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST),
    Limb(Kind.KICK, Side.LEFT, Joint.LEFT_HIP, Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
    Limb(Kind.KICK, Side.RIGHT, Joint.RIGHT_HIP, Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
)
OTHER_ANKLE = {
    Joint.LEFT_ANKLE: Joint.RIGHT_ANKLE,
    Joint.RIGHT_ANKLE: Joint.LEFT_ANKLE,
}
ARMS = LIMBS[:2]


@dataclass(frozen=True)
class Stroke:
    """A strike with the frames it covers. The last frame is the point of full reach."""

    first: int
    last: int
    strike: Strike


@dataclass(frozen=True)
class _Exchange:
    """One attacker against one defender.

    Smoothed joints are for speed. Contact is judged on the unsmoothed ones, because averaging
    across the point of full reach pulls the fist back from the target.
    """

    name: str
    attacker: np.ndarray
    defender: np.ndarray
    sharp_attacker: np.ndarray
    sharp_defender: np.ndarray
    scale: np.ndarray
    times: np.ndarray


def detect_strikes(fighters: Fighters, rules: StrikeSettings) -> list[Strike]:
    sharp = [_fill_gaps(person, fighters.times) for person in confident_points(fighters.keypoints)]
    points = [_smooth(person, fighters.times) for person in sharp]
    strikes = []
    for attacker, name in enumerate(fighters.names):
        exchange = _Exchange(
            name=name,
            attacker=points[attacker],
            defender=points[1 - attacker],
            sharp_attacker=sharp[attacker],
            sharp_defender=sharp[1 - attacker],
            scale=_rolling_scale(points[attacker], fighters.times),
            times=fighters.times,
        )
        strikes.extend(stroke.strike for stroke in _strokes(exchange, rules))
    return sorted(strikes, key=lambda strike: strike.time)


def _strokes(exchange: _Exchange, rules: StrikeSettings) -> list[Stroke]:
    limbs = ARMS if rules.boxing else LIMBS
    strokes = [stroke for limb in limbs for stroke in _limb_strokes(exchange, limb, rules)]
    if rules.boxing:
        return [stroke for stroke in strokes if stroke.strike.target is not Target.LEG]
    kicks = [stroke for stroke in strokes if stroke.strike.kind is Kind.KICK]
    # Arms swing for balance during a kick and would otherwise count as punches.
    return [
        stroke
        for stroke in strokes
        if stroke.strike.kind is Kind.KICK
        or not any(stroke.first <= kick.last and kick.first <= stroke.last for kick in kicks)
    ]


def _limb_strokes(exchange: _Exchange, limb: Limb, rules: StrikeSettings) -> list[Stroke]:
    kicking = limb.kind is Kind.KICK
    min_speed = rules.kick_min_speed if kicking else rules.punch_min_speed
    min_travel = rules.kick_min_travel if kicking else rules.punch_min_travel
    steps = _approach_steps(exchange, limb)
    durations = np.diff(exchange.times)

    strokes = []
    for first, last in _runs(steps > 0):
        moved = steps[first:last]
        if moved.sum() < min_travel or (moved / durations[first:last]).max() < min_speed:
            continue
        if kicking and _lift(exchange, limb, first, last) < rules.kick_min_lift:
            continue
        outcome = _judge(exchange, limb, last, rules)
        if outcome is not None:
            time = round(float(exchange.times[last]), 3)
            strike = Strike(exchange.name, time, limb.kind, limb.side, *outcome)
            strokes.append(Stroke(first, last, strike))
    return strokes


def _approach_steps(exchange: _Exchange, limb: Limb) -> np.ndarray:
    """Torso lengths the limb tip moves towards the opponent between consecutive frames.

    Movement is measured from the attacker's hips, so walking and camera pans don't count.
    """
    tip = exchange.attacker[:, limb.tip]
    root = exchange.attacker[:, limb.root]
    moved = np.diff(tip - hip_centre(exchange.attacker), axis=0)
    direction = _nearest_target_point(exchange.defender, tip) - root
    length = np.linalg.norm(direction, axis=1, keepdims=True)
    unit = np.divide(direction, length, out=np.full_like(direction, np.nan), where=length > 0)
    return (moved * unit[1:]).sum(axis=1) / exchange.scale[1:]


def _lift(exchange: _Exchange, limb: Limb, first: int, last: int) -> float:
    """How far the kicking foot rose above the standing foot, in torso lengths."""
    stretch = slice(first, last + 1)
    standing = exchange.attacker[stretch, OTHER_ANKLE[limb.tip], 1]
    kicking = exchange.attacker[stretch, limb.tip, 1]
    lift = (standing - kicking) / exchange.scale[stretch]
    return float(lift.max()) if np.isfinite(lift).all() else 0.0


def _judge(
    exchange: _Exchange, limb: Limb, frame: int, rules: StrikeSettings
) -> tuple[Outcome, Target] | None:
    """Decide where the strike went, or None if it was nowhere near the opponent."""
    nearby = range(max(0, frame - 1), min(len(exchange.times), frame + 2))
    contacts = [_contact(exchange, limb, moment) for moment in nearby]
    gap, target, guard_gap = min(contacts)
    if not gap <= rules.max_miss_distance:
        return None
    if gap <= rules.contact_margin:
        return Outcome.LANDED, target
    return (Outcome.BLOCKED if guard_gap <= rules.contact_margin else Outcome.MISSED), target


def _contact(exchange: _Exchange, limb: Limb, frame: int) -> tuple[float, Target, float]:
    """Return the gap to the nearest target, that target, and the gap to the guard."""
    scale = exchange.scale[frame]
    defender = exchange.sharp_defender[frame]
    fist_or_shin = _striking_points(exchange.sharp_attacker[frame], limb)
    gap, target = min(
        (_closest(fist_or_shin, shapes) / scale - radius, target)
        for target, (shapes, radius) in _target_shapes(defender).items()
    )
    guard = [(defender[arm.middle], _striking_points(defender, arm)[0]) for arm in ARMS]
    return gap, target, _closest(fist_or_shin, guard) / scale - GUARD_RADIUS


def _striking_points(attacker: np.ndarray, limb: Limb) -> list[np.ndarray]:
    """Points on the fist, or along the shin and foot, extended past the last joint."""
    middle, tip = attacker[limb.middle], attacker[limb.tip]
    positions = SHIN_POSITIONS if limb.kind is Kind.KICK else (1.0 + FIST_REACH,)
    return [middle + (tip - middle) * position for position in positions]


Segment = tuple[np.ndarray, np.ndarray]


def _target_shapes(defender: np.ndarray) -> dict[Target, tuple[list[Segment], float]]:
    head = _head_centre(defender)
    legs = [
        (defender[upper], defender[lower])
        for limb in LIMBS
        if limb.kind is Kind.KICK
        for upper, lower in ((limb.root, limb.middle), (limb.middle, limb.tip))
    ]
    return {
        Target.HEAD: ([(head, head)], HEAD_RADIUS),
        Target.BODY: ([(shoulder_centre(defender), hip_centre(defender))], BODY_RADIUS),
        Target.LEG: (legs, LEG_RADIUS),
    }


def _head_centre(points: np.ndarray) -> np.ndarray:
    """Middle of the visible face joints, or a point above the shoulders when none are."""
    face = median_ignoring_gaps(points[..., Joint.NOSE : Joint.LEFT_SHOULDER, :], axis=-2)
    shoulders, hips = shoulder_centre(points), hip_centre(points)
    estimate = shoulders + (shoulders - hips) * HEAD_ABOVE_SHOULDERS
    return np.where(np.isfinite(face), face, estimate)


def _closest(contacts: list[np.ndarray], segments: list[Segment]) -> float:
    distances = [
        _segment_distance(contact, segment) for contact in contacts for segment in segments
    ]
    finite = [value for value in distances if np.isfinite(value)]
    return min(finite, default=float("inf"))


def _segment_distance(point: np.ndarray, segment: Segment) -> float:
    start, end = segment
    along = end - start
    length_squared = float(along @ along)
    position = 0.0
    if length_squared > 0:
        position = float(np.clip((point - start) @ along / length_squared, 0, 1))
    return float(np.linalg.norm(point - start - along * position))


def _nearest_target_point(defender: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Per frame, whichever of head, body centre and knees is nearest the limb tip."""
    candidates = np.stack(
        [
            _head_centre(defender),
            (shoulder_centre(defender) + hip_centre(defender)) / 2,
            defender[:, Joint.LEFT_KNEE],
            defender[:, Joint.RIGHT_KNEE],
        ],
        axis=1,
    )
    distances = np.linalg.norm(candidates - tip[:, None], axis=2)
    nearest = np.where(np.isfinite(distances), distances, np.inf).argmin(axis=1)
    return candidates[np.arange(len(tip)), nearest]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) of each stretch of True values, end exclusive."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    return [(int(start), int(end)) for start, end in edges.reshape(-1, 2)]


def _fill_gaps(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    return _per_coordinate(points, lambda values: _fill_short_gaps(values, times))


def _smooth(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    window = _odd_frames(times, SMOOTHING_SECONDS)
    return _per_coordinate(points, lambda values: _rolling_mean(values, window))


def _per_coordinate(points: np.ndarray, change: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply a change to the x and y series of every joint in (frames, 17, 2) points."""
    return np.apply_along_axis(change, 0, points)


def _fill_short_gaps(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    filled = values.copy()
    for first, end in _runs(np.isnan(values)):
        if first == 0 or end == len(values):
            continue
        if times[end] - times[first - 1] <= MAX_GAP_SECONDS:
            known = [first - 1, end]
            filled[first:end] = np.interp(times[first:end], times[known], values[known])
    return filled


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    padded = np.pad(values, half, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, window).mean(axis=1)


def _rolling_scale(points: np.ndarray, times: np.ndarray) -> np.ndarray:
    window = _odd_frames(times, SCALE_WINDOW_SECONDS)
    lengths = torso_length(points)
    lengths[~(lengths >= 1)] = np.nan
    padded = np.pad(lengths, window // 2, constant_values=np.nan)
    return median_ignoring_gaps(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)


def _odd_frames(times: np.ndarray, seconds: float) -> int:
    if len(times) < 2:
        return 1
    return round(seconds / float(np.median(np.diff(times)))) // 2 * 2 + 1
