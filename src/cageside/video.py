"""Reading frames with their real timestamps. Phones record at a variable frame rate."""

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cageside.config import Window


class VideoError(Exception):
    """The video could not be read or written."""


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int


class _Capture:
    def __init__(self, path: Path) -> None:
        self.reader = cv2.VideoCapture(str(path))
        if not self.reader.isOpened():
            raise VideoError(f"Cannot open video: {path}")

    def close(self) -> None:
        self.reader.release()


def read_info(path: Path) -> VideoInfo:
    with closing(_Capture(path)) as capture:
        fps = capture.reader.get(cv2.CAP_PROP_FPS)
        width = int(capture.reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not fps > 0:
        raise VideoError(f"Video reports no frame rate: {path}")
    return VideoInfo(fps, width, height)


def read_frames(path: Path, window: Window) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds, BGR frame) inside the window.

    Frames before the start are decoded and skipped, because seeking lands on the wrong frame
    in many phone videos.
    """
    fps = read_info(path).fps
    with closing(_Capture(path)) as capture:
        index, previous = 0, -1.0
        while capture.reader.grab():
            seconds = capture.reader.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if seconds <= previous:
                seconds = previous + 1 / fps if index else 0.0
            previous = seconds
            index += 1
            if seconds < window.start:
                continue
            if window.end is not None and seconds >= window.end:
                return
            ok, frame = capture.reader.retrieve()
            if not ok:
                raise VideoError(f"Cannot decode frame at {seconds:.2f}s: {path}")
            yield seconds, frame
