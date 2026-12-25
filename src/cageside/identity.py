"""Decides which body is which fighter."""

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from cageside.appearance import (
    Region,
    ShirtVerdict,
    colour_features,
    shirt_verdict,
    signature,
    signature_distance,
)
from cageside.config import Config
from cageside.extract import Tracks
from cageside.keypoints import KEYPOINT_COUNT, median_ignoring_gaps

FIGHTER_COUNT = 2

# Distances are in body heights.
ENGAGED_DISTANCE = 2.0
MIN_RELATIVE_HEIGHT = 0.5
MAX_OVERLAP = 0.1
MAX_JOIN_COST = 0.6
MOVE_COST = 0.3
FREE_MOVE_PER_SECOND = 1.0
UNKNOWN_COLOUR_COST = 0.3

# A tracker can move from one fighter to the other when they cross, and the colours change with it.
MIN_COLOUR_CHANGE = 0.6
COLOUR_STEP_SECONDS = 0.2
# Keeps a frame that falls exactly on a step from rounding down into the one before.
TIME_ROUNDING = 1e-6
MIN_PIECE_STEPS = 5


class IdentityError(Exception):
    """Two fighters could not be found."""


@dataclass(frozen=True)
class Tracklet:
    """One person followed without a break. A fighter is usually several of these.

    Pieces split from the same tracker identity share its `track_id`.
    """

    track_id: int
    rows: np.ndarray
    frames: np.ndarray
    centres: np.ndarray
    heights: np.ndarray
    verdict: ShirtVerdict
    colours: np.ndarray

    @property
    def height(self) -> float:
        return float(np.median(self.heights))


@dataclass(frozen=True)
class Fighters:
    """Joints of both fighters per frame, shape (2, frames, 17, 3), NaN where not seen."""

    names: tuple[str, str]
    keypoints: np.ndarray
    times: np.ndarray

    @property
    def lost_share(self) -> tuple[float, float]:
        """Share of frames in which each fighter was not found."""
        missing = np.isnan(self.keypoints[:, :, 0, 0]).mean(axis=1)
        return float(missing[0]), float(missing[1])


def identify_fighters(tracks: Tracks, config: Config) -> Fighters:
    tracklets = _full_size(_tracklets(tracks, config.shirt_check))
    anchors = _closest_pair(_without_shirts(tracklets))
    members = _join_fragments(anchors, _without_shirts(tracklets), tracks)

    keypoints = np.full((FIGHTER_COUNT, tracks.frame_count, KEYPOINT_COUNT, 3), np.nan)
    for fighter, joined in enumerate(members):
        # Longest first in `joined`, so a short overlapping fragment never overwrites it.
        for tracklet in reversed(joined):
            keypoints[fighter, tracklet.frames] = tracks.keypoints[tracklet.rows]
    if _names_are_swapped(members, config):
        keypoints = keypoints[::-1].copy()
    return Fighters((config.fighter_a.name, config.fighter_b.name), keypoints, tracks.times)


def _tracklets(tracks: Tracks, shirt_check: bool) -> list[Tracklet]:
    tracklets = []
    for track_id in np.unique(tracks.track_ids):
        track_rows = np.flatnonzero(tracks.track_ids == track_id)
        for rows in _split_where_colours_change(track_rows, tracks):
            boxes = tracks.boxes[rows]
            colours = tracks.region_colours[rows]
            tracklets.append(
                Tracklet(
                    track_id=int(track_id),
                    rows=rows,
                    frames=tracks.frame_of[rows],
                    centres=(boxes[:, :2] + boxes[:, 2:]) / 2,
                    heights=np.maximum(boxes[:, 3] - boxes[:, 1], 1.0),
                    verdict=shirt_verdict(colours) if shirt_check else ShirtVerdict.BARE,
                    colours=signature(colours),
                )
            )
    return tracklets


def _split_where_colours_change(rows: np.ndarray, tracks: Tracks) -> list[np.ndarray]:
    """Cut one track's rows wherever it moves to a differently coloured person and stays there."""
    times = tracks.times[tracks.frame_of[rows]]
    elapsed_steps = np.floor((times - times[0]) / COLOUR_STEP_SECONDS + TIME_ROUNDING)
    steps = np.unique(elapsed_steps, return_index=True)[1]
    colours = np.array(
        [signature(part) for part in np.split(tracks.region_colours[rows], steps)[1:]]
    )
    return np.split(rows, steps[_colour_changes(colours)])


def _colour_changes(colours: np.ndarray) -> list[int]:
    """Return the steps at which the colours settle on something new, in order."""
    candidates = range(MIN_PIECE_STEPS, len(colours) - MIN_PIECE_STEPS + 1)
    if not candidates:
        return []
    change = min(candidates, key=lambda at: _spread(colours[:at]) + _spread(colours[at:]))
    before, after = colours[:change], colours[change:]
    distance = signature_distance(
        median_ignoring_gaps(before, axis=0), median_ignoring_gaps(after, axis=0)
    )
    if np.isnan(distance) or distance < MIN_COLOUR_CHANGE:
        return []
    return [*_colour_changes(before), change, *(change + at for at in _colour_changes(after))]


def _spread(colours: np.ndarray) -> float:
    return float(np.nansum(np.abs(colours - median_ignoring_gaps(colours, axis=0))))


def _full_size(tracklets: list[Tracklet]) -> list[Tracklet]:
    """Drop people much smaller than the largest long-lived one: spectators and judges."""
    if not tracklets:
        return []
    longest = max(len(tracklet.frames) for tracklet in tracklets)
    tallest = max(t.height for t in tracklets if len(t.frames) >= longest / 2)
    return [t for t in tracklets if t.height >= MIN_RELATIVE_HEIGHT * tallest]


def _without_shirts(tracklets: list[Tracklet]) -> list[Tracklet]:
    return [t for t in tracklets if t.verdict is not ShirtVerdict.CLOTHED]


def _closest_pair(tracklets: list[Tracklet]) -> tuple[Tracklet, Tracklet]:
    """Find the two people who stay closest to each other for longest.

    This also settles UNCERTAIN shirts: a referee circles the fight, so the fighters score
    higher with each other than either does with him.
    """
    scored = [(_closeness(a, b), a, b) for a, b in combinations(tracklets, FIGHTER_COUNT)]
    best = max(scored, key=lambda pair: pair[0], default=None)
    if best is None or best[0] <= 0:
        raise IdentityError(
            "Could not find two fighters near each other. If they wear shirts, "
            "set shirt_check = false in cageside.toml."
        )
    return best[1], best[2]


def _closeness(first: Tracklet, second: Tracklet) -> float:
    _, a, b = np.intersect1d(first.frames, second.frames, return_indices=True)
    if len(a) == 0:
        return 0.0
    gaps = np.linalg.norm(first.centres[a] - second.centres[b], axis=1)
    heights = (first.heights[a] + second.heights[b]) / 2
    return float(np.maximum(0, 1 - gaps / heights / ENGAGED_DISTANCE).sum())


def _join_fragments(
    anchors: tuple[Tracklet, Tracklet], tracklets: list[Tracklet], tracks: Tracks
) -> tuple[list[Tracklet], list[Tracklet]]:
    """Give the remaining tracklets to whichever fighter they match, or to nobody."""
    members = ([anchors[0]], [anchors[1]])
    rest = [t for t in tracklets if all(t is not anchor for anchor in anchors)]
    unmatched = []
    for tracklet in sorted(rest, key=lambda t: len(t.frames), reverse=True):
        costs = [_join_cost(tracklet, joined, tracks.times) for joined in members]
        cheapest = int(np.argmin(costs))
        if costs[cheapest] <= MAX_JOIN_COST:
            members[cheapest].append(tracklet)
        else:
            unmatched.append(tracklet)
    for tracklet in unmatched:
        _rejoin_own_track(tracklet, members)
    return members


def _rejoin_own_track(tracklet: Tracklet, members: tuple[list[Tracklet], list[Tracklet]]) -> None:
    """Give a leftover piece of a fighter's track to whichever fighter is missing at the time.

    Gloves over a shirt can hide where the track changed fighter, or make one fighter look like
    two people. When both are missing, the piece stays with the fighter its track belongs to.
    """
    owners = [any(m.track_id == tracklet.track_id for m in joined) for joined in members]
    if not any(owners):
        return
    owner = owners.index(True)
    missing = [~_taken(tracklet, joined) for joined in members]
    for fighter, joined in enumerate(members):
        other_present = ~missing[1 - fighter]
        wanted = missing[fighter] & (other_present | (fighter == owner))
        if wanted.mean() > MAX_OVERLAP:
            joined.append(_part(tracklet, wanted))


def _part(tracklet: Tracklet, wanted: np.ndarray) -> Tracklet:
    return replace(
        tracklet,
        rows=tracklet.rows[wanted],
        frames=tracklet.frames[wanted],
        centres=tracklet.centres[wanted],
        heights=tracklet.heights[wanted],
    )


def _join_cost(tracklet: Tracklet, joined: list[Tracklet], times: np.ndarray) -> float:
    if _taken(tracklet, joined).mean() > MAX_OVERLAP:
        return float("inf")
    colour = signature_distance(tracklet.colours, joined[0].colours)
    if np.isnan(colour):
        colour = UNKNOWN_COLOUR_COST
    return colour + MOVE_COST * min(_excess_move(tracklet, member, times) for member in joined)


def _taken(tracklet: Tracklet, joined: list[Tracklet]) -> np.ndarray:
    """Mark the tracklet's frames in which the fighter has already been found."""
    return np.isin(tracklet.frames, np.concatenate([member.frames for member in joined]))


def _excess_move(first: Tracklet, second: Tracklet, times: np.ndarray) -> float:
    """Body heights moved between two tracklets beyond what the time between them allows."""
    earlier, later = sorted((first, second), key=lambda t: t.frames[0])
    distance = np.linalg.norm(later.centres[0] - earlier.centres[-1])
    seconds = max(0.0, times[later.frames[0]] - times[earlier.frames[-1]])
    heights = float(distance) / ((first.height + second.height) / 2)
    return max(0.0, heights - FREE_MOVE_PER_SECOND * seconds)


def _names_are_swapped(members: tuple[list[Tracklet], list[Tracklet]], config: Config) -> bool:
    """Match names by shorts colour, or by who starts on the left when no colours are set."""
    a_rgb, b_rgb = config.fighter_a.shorts_rgb, config.fighter_b.shorts_rgb
    if a_rgb is None or b_rgb is None:
        first_x, second_x = (_horizontal_positions(joined) for joined in members)
        start = min(first_x.keys() & second_x.keys())
        return first_x[start] > second_x[start]

    first, second = members[0][0], members[1][0]

    def mismatch(tracklet: Tracklet, rgb: tuple[int, int, int]) -> float:
        wanted = colour_features(np.array([rgb]))
        distance = signature_distance(tracklet.colours[[Region.SHORTS - 1]], wanted)
        return UNKNOWN_COLOUR_COST if np.isnan(distance) else distance

    kept = mismatch(first, a_rgb) + mismatch(second, b_rgb)
    swapped = mismatch(first, b_rgb) + mismatch(second, a_rgb)
    return swapped < kept


def _horizontal_positions(joined: list[Tracklet]) -> dict[int, float]:
    """Return the fighter's x position in each frame, preferring the longest tracklet."""
    return {
        int(frame): float(x)
        for tracklet in reversed(joined)
        for frame, x in zip(tracklet.frames, tracklet.centres[:, 0], strict=True)
    }
