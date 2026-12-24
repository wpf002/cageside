"""Overlay video: skeletons, running totals and a marker on every strike."""

from pathlib import Path

import cv2
import numpy as np

from cageside.config import Window
from cageside.identity import Fighters
from cageside.keypoints import BONES, confident_points
from cageside.results import count
from cageside.strikes import Outcome, Strike
from cageside.video import VideoError, read_frames, read_info

FIGHTER_BGR = ((60, 170, 255), (220, 170, 40))
TEXT_BGR = (245, 245, 245)
SHADOW_BGR = (20, 20, 20)
FLASH_SECONDS = 0.6
REFERENCE_HEIGHT = 720
FONT = cv2.FONT_HERSHEY_SIMPLEX


def render_overlay(
    video: Path, window: Window, fighters: Fighters, strikes: list[Strike], output: Path
) -> None:
    info = read_info(video)
    codec = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output), codec, info.fps, (info.width, info.height))
    if not writer.isOpened():
        raise VideoError(f"Cannot write video: {output}")
    points = confident_points(fighters.keypoints)
    try:
        for index, (seconds, frame) in enumerate(read_frames(video, window)):
            for person, colour in zip(points[:, index], FIGHTER_BGR, strict=True):
                draw_skeleton(frame, person, colour)
            draw_scoreboard(frame, fighters.names, strikes, seconds)
            writer.write(frame)
    finally:
        writer.release()


def draw_skeleton(frame: np.ndarray, person: np.ndarray, colour: tuple[int, int, int]) -> None:
    thickness = max(1, round(3 * _size(frame)))
    for start, end in BONES:
        if np.isfinite(person[[start, end]]).all():
            a, b = (tuple(int(v) for v in np.rint(person[joint])) for joint in (start, end))
            cv2.line(frame, a, b, colour, thickness, cv2.LINE_AA)


def draw_scoreboard(
    frame: np.ndarray, names: tuple[str, str], strikes: list[Strike], seconds: float
) -> None:
    so_far = [strike for strike in strikes if strike.time <= seconds]
    size = _size(frame)
    line = round(34 * size)
    for column, (name, colour) in enumerate(zip(names, FIGHTER_BGR, strict=True)):
        left = round(20 * size) + column * frame.shape[1] // 2
        totals = count(so_far, name)
        _write(frame, name, (left, line), colour)
        _write(frame, f"{totals.landed} landed / {totals.thrown} thrown", (left, 2 * line))
        recent = [
            strike
            for strike in so_far
            if strike.fighter == name and seconds - strike.time <= FLASH_SECONDS
        ]
        if recent:
            last = recent[-1]
            flash = colour if last.outcome is Outcome.LANDED else TEXT_BGR
            _write(frame, f"{last.kind} {last.target} {last.outcome}", (left, 3 * line), flash)


def _write(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    colour: tuple[int, int, int] = TEXT_BGR,
) -> None:
    scale = 0.8 * _size(frame)
    thickness = max(1, round(2 * _size(frame)))
    cv2.putText(frame, text, origin, FONT, scale, SHADOW_BGR, thickness * 3, cv2.LINE_AA)
    cv2.putText(frame, text, origin, FONT, scale, colour, thickness, cv2.LINE_AA)


def _size(frame: np.ndarray) -> float:
    return frame.shape[0] / REFERENCE_HEIGHT
