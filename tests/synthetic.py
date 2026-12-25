"""Made-up fighters: joint positions over time, and simple pictures of them."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cageside.extract import Detector, FrameDetections, Tracks
from cageside.identity import Fighters
from cageside.keypoints import Joint

TORSO = 100.0
FLOOR = 1.7
RGB = tuple[int, int, int]

# In torso lengths from the hips, x towards the opponent, y down.
GUARD = {
    Joint.NOSE: (0.15, -1.45),
    Joint.LEFT_EYE: (0.17, -1.52),
    Joint.RIGHT_EYE: (0.09, -1.52),
    Joint.LEFT_EAR: (0.02, -1.48),
    Joint.RIGHT_EAR: (-0.04, -1.48),
    Joint.LEFT_SHOULDER: (0.12, -1.0),
    Joint.RIGHT_SHOULDER: (-0.12, -1.0),
    Joint.LEFT_ELBOW: (0.3, -0.65),
    Joint.RIGHT_ELBOW: (0.1, -0.6),
    Joint.LEFT_WRIST: (0.45, -1.2),
    Joint.RIGHT_WRIST: (0.3, -1.2),
    Joint.LEFT_HIP: (0.08, 0.0),
    Joint.RIGHT_HIP: (-0.08, 0.0),
    Joint.LEFT_KNEE: (0.25, 0.85),
    Joint.RIGHT_KNEE: (-0.25, 0.85),
    Joint.LEFT_ANKLE: (0.2, FLOOR),
    Joint.RIGHT_ANKLE: (-0.3, FLOOR),
}
Pose = dict[Joint, tuple[float, float]]

LEFT_JAB: Pose = {Joint.LEFT_ELBOW: (0.7, -1.15), Joint.LEFT_WRIST: (1.25, -1.35)}
RIGHT_CROSS: Pose = {Joint.RIGHT_ELBOW: (0.55, -1.15), Joint.RIGHT_WRIST: (1.2, -1.35)}
BODY_PUNCH: Pose = {Joint.RIGHT_ELBOW: (0.5, -0.75), Joint.RIGHT_WRIST: (1.2, -0.5)}
LEG_PUNCH: Pose = {Joint.RIGHT_ELBOW: (0.5, -0.2), Joint.RIGHT_WRIST: (1.2, 0.4)}
HEAD_KICK: Pose = {Joint.RIGHT_KNEE: (0.7, -0.6), Joint.RIGHT_ANKLE: (1.35, -1.3)}
BODY_KICK: Pose = {Joint.RIGHT_KNEE: (0.75, -0.2), Joint.RIGHT_ANKLE: (1.45, -0.5)}
LOW_KICK: Pose = {Joint.RIGHT_KNEE: (0.6, 0.6), Joint.RIGHT_ANKLE: (1.2, 1.1)}


@dataclass(frozen=True)
class Move:
    """Go from guard to a pose and back."""

    pose: Pose
    start: float
    out_seconds: float = 0.15
    back_seconds: float = 0.2

    def share(self, time: float) -> float:
        since = time - self.start
        if since <= 0 or since >= self.out_seconds + self.back_seconds:
            return 0.0
        if since <= self.out_seconds:
            return since / self.out_seconds
        return 1 - (since - self.out_seconds) / self.back_seconds


def body(x: float, facing: int, moves: tuple[Move, ...] = (), time: float = 0.0) -> np.ndarray:
    """One person's (17, 3) joints with hips at pixel x."""
    points = np.array([GUARD[joint] for joint in Joint])
    for move in moves:
        for joint, end in move.pose.items():
            points[joint] += (np.array(end) - np.array(GUARD[joint])) * move.share(time)
    pixels = points * TORSO * [facing, 1] + [x, 250]
    return np.column_stack([pixels, np.full(len(Joint), 0.9)])


def fight(
    moves: tuple[Move, ...] = (),
    distance: float = 1.6,
    seconds: float = 2.0,
    fps: float = 60.0,
    shift: Callable[[float], float] = lambda time: 0.0,
    noise: float = 0.0,
) -> Fighters:
    """Red faces right and makes the moves. Blue stands in guard, `distance` torsos away."""
    times = np.arange(round(seconds * fps)) / fps
    red = [body(200 + shift(time), 1, moves, time) for time in times]
    blue = [body(200 + distance * TORSO + shift(time), -1) for time in times]
    keypoints = np.array([red, blue])
    keypoints[..., :2] += np.random.default_rng(0).normal(0, noise, keypoints[..., :2].shape)
    return Fighters(("Red", "Blue"), keypoints, times)


@dataclass(frozen=True)
class Look:
    """Colours under neutral light. A sleeve of None means a bare torso."""

    skin: RGB
    shorts: RGB = (200, 30, 35)
    shirt: RGB | None = None
    long_sleeves: bool = False


def lit(rgb: RGB, light: tuple[float, float, float], strength: float = 1.0) -> RGB:
    """The colour a camera records when the light is tinted, computed in linear light."""
    linear = (np.array(rgb) / 255) ** 2.2 * light * strength
    red, green, blue = (int(v) for v in np.rint(np.clip(linear, 0, 1) ** (1 / 2.2) * 255))
    return red, green, blue


def draw_person(
    frame: np.ndarray,
    keypoints: np.ndarray,
    look: Look,
    light: tuple[float, float, float] = (1, 1, 1),
    torso_strength: float = 1.0,
) -> None:
    points = keypoints[:, :2]
    skin = lit(look.skin, light)[::-1]
    chest_rgb = look.shirt or look.skin
    chest = lit(chest_rgb, light, torso_strength)[::-1]
    shorts = lit(look.shorts, light)[::-1]
    sleeve = chest if look.shirt else skin

    def limb(start: np.ndarray, end: np.ndarray, colour: RGB, width: float) -> None:
        a, b = (tuple(int(v) for v in np.rint(p)) for p in (start, end))
        cv2.line(frame, a, b, colour, round(width * TORSO))

    for hip, knee, ankle in (
        (Joint.LEFT_HIP, Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
        (Joint.RIGHT_HIP, Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
    ):
        limb(points[knee], points[ankle], skin, 0.2)
        limb(points[hip], points[knee], shorts, 0.3)
    shoulders = points[[Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER]].mean(axis=0)
    hips = points[[Joint.LEFT_HIP, Joint.RIGHT_HIP]].mean(axis=0)
    limb(shoulders, hips - [0, 0.1 * TORSO], chest, 0.5)
    for shoulder, elbow, wrist in (
        (Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW, Joint.LEFT_WRIST),
        (Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST),
    ):
        limb(points[shoulder], points[elbow], sleeve, 0.15)
        limb(points[elbow], points[wrist], sleeve if look.long_sleeves else skin, 0.12)
    face = tuple(int(v) for v in points[Joint.NOSE])
    cv2.circle(frame, face, round(0.25 * TORSO), skin, -1)


def box_of(keypoints: np.ndarray) -> np.ndarray:
    return np.concatenate([keypoints[:, :2].min(axis=0) - 10, keypoints[:, :2].max(axis=0) + 10])


@dataclass(frozen=True)
class Person:
    track_id: int
    look: Look
    place: Callable[[float], tuple[float, int]]
    start: float = 0.0
    end: float = float("inf")
    scale: float = 1.0
    moves: tuple[Move, ...] = ()

    def joints(self, time: float) -> np.ndarray | None:
        if not self.start <= time < self.end:
            return None
        x, facing = self.place(time)
        joints = body(x, facing, self.moves, time)
        joints[:, :2] *= self.scale
        return joints

    def renamed(self, track_id: int, start: float, end: float) -> "Person":
        return replace(self, track_id=track_id, start=start, end=end)


def scene(
    people: list[Person],
    seconds: float = 4.0,
    fps: float = 10.0,
    light: tuple[float, float, float] = (1, 1, 1),
) -> Tracks:
    """What the pose pass would return for these people, with colours sampled from pictures."""
    from cageside.appearance import sample_regions

    times = np.arange(round(seconds * fps)) / fps
    rows = []
    for frame_index, time in enumerate(times):
        for person in people:
            joints = person.joints(time)
            if joints is None:
                continue
            picture = np.full((480, 1000, 3), 60, dtype=np.uint8)
            if person.scale == 1.0:
                draw_person(picture, joints, person.look, light)
            colours = sample_regions(picture, joints)
            rows.append((frame_index, person.track_id, box_of(joints), joints, colours))
    frame_of, ids, boxes, keypoints, colours = zip(*rows, strict=True)
    return Tracks(
        times, np.array(frame_of), np.array(ids), *map(np.array, (boxes, keypoints, colours))
    )


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    height, width = frames[0].shape[:2]
    codec = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), codec, fps, (width, height))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def detector_for(people: list[Person], fps: float) -> Detector:
    """A stand-in for the pose model that already knows where everyone is."""
    frame_index = -1

    def detect(frame: np.ndarray) -> FrameDetections:
        nonlocal frame_index
        frame_index += 1
        found = [(p.track_id, p.joints(frame_index / fps)) for p in people]
        seen = [(track_id, joints) for track_id, joints in found if joints is not None]
        return FrameDetections(
            track_ids=np.array([track_id for track_id, _ in seen]),
            boxes=np.array([box_of(joints) for _, joints in seen]),
            keypoints=np.array([joints for _, joints in seen]),
        )

    return detect
