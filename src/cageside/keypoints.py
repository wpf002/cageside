"""COCO keypoint order and the body measurements shared by the other modules."""

from enum import IntEnum

import numpy as np

KEYPOINT_COUNT = 17
MIN_KEYPOINT_CONFIDENCE = 0.3


class Joint(IntEnum):
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16


BONES = (
    (Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER),
    (Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW),
    (Joint.LEFT_ELBOW, Joint.LEFT_WRIST),
    (Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW),
    (Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST),
    (Joint.LEFT_SHOULDER, Joint.LEFT_HIP),
    (Joint.RIGHT_SHOULDER, Joint.RIGHT_HIP),
    (Joint.LEFT_HIP, Joint.RIGHT_HIP),
    (Joint.LEFT_HIP, Joint.LEFT_KNEE),
    (Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
    (Joint.RIGHT_HIP, Joint.RIGHT_KNEE),
    (Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
)


def confident_points(keypoints: np.ndarray) -> np.ndarray:
    """Turn (..., 17, 3) keypoints into (..., 17, 2) points, NaN where confidence is low."""
    points = keypoints[..., :2].astype(np.float64)
    points[~(keypoints[..., 2] >= MIN_KEYPOINT_CONFIDENCE)] = np.nan
    return points


def shoulder_centre(points: np.ndarray) -> np.ndarray:
    return (points[..., Joint.LEFT_SHOULDER, :] + points[..., Joint.RIGHT_SHOULDER, :]) / 2


def hip_centre(points: np.ndarray) -> np.ndarray:
    return (points[..., Joint.LEFT_HIP, :] + points[..., Joint.RIGHT_HIP, :]) / 2


def torso_length(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(shoulder_centre(points) - hip_centre(points), axis=-1)


def median_ignoring_gaps(values: np.ndarray, axis: int) -> np.ndarray:
    """Median along an axis, NaN (without a warning) where every value is missing."""
    masked = np.ma.masked_invalid(values)
    return np.ma.median(masked, axis=axis).filled(np.nan)
