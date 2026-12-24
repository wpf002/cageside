"""Colour signatures and the shirt check.

Colours are compared as log ratios between channels in linear light. The colour of the arena
light multiplies every surface on a person equally, so it cancels when the torso is compared
with the same person's face. Absolute colour is never used to decide what is fabric: dark skin
under cool light is as close to neutral as a black shirt is.
"""

from enum import Enum, IntEnum

import numpy as np

from cageside.keypoints import (
    Joint,
    confident_points,
    hip_centre,
    median_ignoring_gaps,
    shoulder_centre,
    torso_length,
)


class Region(IntEnum):
    FACE = 0
    TORSO = 1
    SHORTS = 2


class ShirtVerdict(Enum):
    BARE = "bare"
    CLOTHED = "clothed"
    UNCERTAIN = "uncertain"


FACE_PATCH_RADIUS = 0.07
TORSO_PATCH_RADIUS = 0.08
SHORTS_PATCH_RADIUS = 0.06
TORSO_PATCH_POSITIONS = (0.25, 0.4, 0.55)
SHORTS_PATCH_POSITIONS = (0.2, 0.35)
MIN_FACE_JOINTS = 2

# Added to linear intensity so sensor noise in near-black pixels cannot look like a hue.
DARK_FLOOR = 0.01
LUMINANCE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])

MIN_VERDICT_FRAMES = 3
# A channel this bright has stopped recording colour, so the light no longer cancels out.
CLIPPED_LEVEL = 250
CLOTHED_HUE_DIFFERENCE = 0.25
UNCERTAIN_HUE_DIFFERENCE = 0.1
CLOTHED_BRIGHTNESS_DIFFERENCE = 1.2
UNCERTAIN_BRIGHTNESS_DIFFERENCE = 0.8

SIGNATURE_BRIGHTNESS_WEIGHT = 0.3


def sample_regions(frame_bgr: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
    """Return the median RGB of each region of one person, shape (3, 3), NaN where unseen."""
    colours = np.full((len(Region), 3), np.nan)
    points = confident_points(keypoints)
    scale = float(torso_length(points))
    if not np.isfinite(scale) or scale < 1:
        return colours

    face = points[[Joint.NOSE, Joint.LEFT_EYE, Joint.RIGHT_EYE]]
    face = face[np.isfinite(face).all(axis=1)]
    if len(face) >= MIN_FACE_JOINTS:
        colours[Region.FACE] = _patch_median(
            frame_bgr, [face.mean(axis=0)], FACE_PATCH_RADIUS * scale
        )

    shoulders, hips = shoulder_centre(points), hip_centre(points)
    chest = [shoulders + (hips - shoulders) * position for position in TORSO_PATCH_POSITIONS]
    colours[Region.TORSO] = _patch_median(frame_bgr, chest, TORSO_PATCH_RADIUS * scale)

    thighs = [
        points[hip] + (points[knee] - points[hip]) * position
        for hip, knee in (
            (Joint.LEFT_HIP, Joint.LEFT_KNEE),
            (Joint.RIGHT_HIP, Joint.RIGHT_KNEE),
        )
        for position in SHORTS_PATCH_POSITIONS
    ]
    colours[Region.SHORTS] = _patch_median(frame_bgr, thighs, SHORTS_PATCH_RADIUS * scale)
    return colours


def _patch_median(frame_bgr: np.ndarray, centres: list[np.ndarray], radius: float) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    reach = max(1, round(radius))
    pixels = []
    for centre in centres:
        if not np.isfinite(centre).all():
            continue
        x, y = (int(value) for value in np.rint(centre))
        if not (0 <= x < width and 0 <= y < height):
            continue
        patch = frame_bgr[max(0, y - reach) : y + reach + 1, max(0, x - reach) : x + reach + 1]
        pixels.append(patch.reshape(-1, 3))
    if not pixels:
        return np.full(3, np.nan)
    samples = np.concatenate(pixels)
    # Mixing blown-out pixels with normal ones would invent a colour that isn't there.
    clipped = (samples >= CLIPPED_LEVEL).any(axis=1)
    return np.median(samples[clipped == (clipped.mean() > 0.5)], axis=0)[::-1]


def colour_features(rgb: np.ndarray) -> np.ndarray:
    """Map (..., 3) sRGB to log red/green, log blue/green and log brightness."""
    scaled = np.asarray(rgb, dtype=np.float64) / 255
    linear = np.where(scaled <= 0.04045, scaled / 12.92, ((scaled + 0.055) / 1.055) ** 2.4)
    lifted = np.log(linear + DARK_FLOOR)
    brightness = np.log(linear @ LUMINANCE_WEIGHTS + DARK_FLOOR)
    red, green, blue = lifted[..., 0], lifted[..., 1], lifted[..., 2]
    return np.stack([red - green, blue - green, brightness], axis=-1)


def shirt_verdict(region_colours: np.ndarray) -> ShirtVerdict:
    """Judge one person from (frames, 3 regions, RGB) samples.

    CLOTHED needs strong evidence, because dropping a fighter ruins the whole run. Anything
    weaker is UNCERTAIN and is left for identity.py to settle from who stays close to whom.
    """
    pair = region_colours[:, [Region.TORSO, Region.FACE]]
    usable = np.isfinite(pair).all(axis=(1, 2)) & (pair < CLIPPED_LEVEL).all(axis=(1, 2))
    features = colour_features(pair[usable])
    difference = features[:, 0] - features[:, 1]
    if len(difference) < MIN_VERDICT_FRAMES:
        return ShirtVerdict.UNCERTAIN
    typical = np.median(difference, axis=0)
    hue, brightness = float(np.hypot(typical[0], typical[1])), abs(float(typical[2]))
    if hue >= CLOTHED_HUE_DIFFERENCE or brightness >= CLOTHED_BRIGHTNESS_DIFFERENCE:
        return ShirtVerdict.CLOTHED
    if hue >= UNCERTAIN_HUE_DIFFERENCE or brightness >= UNCERTAIN_BRIGHTNESS_DIFFERENCE:
        return ShirtVerdict.UNCERTAIN
    return ShirtVerdict.BARE


def signature(region_colours: np.ndarray) -> np.ndarray:
    """Summarise a person's torso and shorts colours over many frames, shape (2, 3)."""
    features = colour_features(region_colours[:, [Region.TORSO, Region.SHORTS]])
    return median_ignoring_gaps(features, axis=0)


def signature_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Distance between two sets of colour features, NaN when they share no visible region."""
    weights = np.array([1.0, 1.0, SIGNATURE_BRIGHTNESS_WEIGHT])
    distances = np.linalg.norm((first - second) * weights, axis=-1)
    visible = np.isfinite(distances)
    return float(np.mean(distances[visible])) if visible.any() else float("nan")
