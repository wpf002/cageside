"""Cage positions, from four floor points marked by hand. The camera must not move."""

from dataclasses import dataclass

import cv2
import numpy as np

from cageside.config import CageSettings
from cageside.identity import Fighters
from cageside.keypoints import Joint, confident_points, median_ignoring_gaps

CENTRE_SHARE_OF_RADIUS = 0.5
MAP_SIZE = 600
MAP_MARGIN = 30
FENCE_SIDES = 8
FENCE_BGR = (90, 90, 90)
CENTRE_BGR = (190, 190, 190)


@dataclass(frozen=True)
class CageSummary:
    """Shares are of the frames in which the fighter's feet were visible."""

    centre_share: float
    fence_share: float
    metres_moved_per_minute: float


def floor_positions(fighters: Fighters, cage: CageSettings) -> np.ndarray:
    """Return each fighter's position in metres from the cage centre, shape (2, frames, 2)."""
    transform = cv2.getPerspectiveTransform(
        np.array(cage.image_points, dtype=np.float32),
        np.array(cage.floor_points, dtype=np.float32),
    )
    points = confident_points(fighters.keypoints)
    feet = median_ignoring_gaps(points[:, :, [Joint.LEFT_ANKLE, Joint.RIGHT_ANKLE]], axis=2)
    seen = np.isfinite(feet).all(axis=2)
    positions = np.full(feet.shape, np.nan)
    if seen.any():
        positions[seen] = cv2.perspectiveTransform(feet[seen][:, None], transform)[:, 0]
    return positions


def summarise(positions: np.ndarray, times: np.ndarray, cage: CageSettings) -> CageSummary:
    """Summarise one fighter's (frames, 2) positions."""
    seen = np.isfinite(positions).all(axis=1)
    if not seen.any():
        return CageSummary(0.0, 0.0, 0.0)
    in_centre = np.linalg.norm(positions[seen], axis=1) <= CENTRE_SHARE_OF_RADIUS * cage.radius
    centre_share = float(in_centre.mean())
    return CageSummary(centre_share, 1 - centre_share, _pace(positions[seen], times[seen]))


def _pace(positions: np.ndarray, times: np.ndarray) -> float:
    """Metres per minute, from one position per second so joint jitter isn't counted."""
    seconds = np.floor(times).astype(int)
    per_second = np.array(
        [np.median(positions[seconds == second], axis=0) for second in np.unique(seconds)]
    )
    if len(per_second) < 2:
        return 0.0
    metres = np.linalg.norm(np.diff(per_second, axis=0), axis=1).sum()
    return float(metres / (times[-1] - times[0]) * 60)


def draw_cage_map(
    positions: np.ndarray, colours: tuple[tuple[int, int, int], ...], cage: CageSettings
) -> np.ndarray:
    """Draw both fighters' positions on a top-down view of the cage."""
    picture = np.full((MAP_SIZE, MAP_SIZE, 3), 255, dtype=np.uint8)
    centre = MAP_SIZE // 2
    pixels_per_metre = (centre - MAP_MARGIN) / cage.radius
    angles = np.pi / FENCE_SIDES + np.arange(FENCE_SIDES) * 2 * np.pi / FENCE_SIDES
    fence = centre + (centre - MAP_MARGIN) * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    cv2.polylines(picture, [np.rint(fence).astype(np.int32)], True, FENCE_BGR, 2, cv2.LINE_AA)
    middle = round(CENTRE_SHARE_OF_RADIUS * cage.radius * pixels_per_metre)
    cv2.circle(picture, (centre, centre), middle, CENTRE_BGR, 1, cv2.LINE_AA)
    for fighter, colour in zip(positions, colours, strict=True):
        for position in fighter[np.isfinite(fighter).all(axis=1)]:
            x, y = np.rint(centre + position * pixels_per_metre).astype(int)
            cv2.circle(picture, (int(x), int(y)), 3, colour, -1, cv2.LINE_AA)
    return picture
