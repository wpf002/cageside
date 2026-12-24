"""Reading frames with their real timestamps. Phones record at a variable frame rate."""

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cageside.config import Window

# Scaled-down frames held for stepping back. 90 frames at 1080x720 take about 210 MB.
KEPT_FRAMES = 90
KEPT_WHILE_SEEKING = 30
SEEK_DISTANCE = 60
SEEK_MARGINS = (30, 120)
# Share of the shortest gap between frames by which a seek may miss a known timestamp.
SEEK_TOLERANCE_SHARE = 0.25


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

    @property
    def seconds(self) -> float:
        """Timestamp of the frame grabbed last."""
        return self.reader.get(cv2.CAP_PROP_POS_MSEC) / 1000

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
        for seconds in _grab_times(capture, fps):
            if seconds < window.start:
                continue
            if window.end is not None and seconds >= window.end:
                return
            yield seconds, _retrieve(capture, path, seconds)


def _grab_times(capture: _Capture, fps: float) -> Iterator[float]:
    """Grab frame after frame, yielding times that always increase."""
    previous: float | None = None
    while capture.reader.grab():
        seconds = capture.seconds
        if previous is None:
            seconds = max(seconds, 0.0)
        elif seconds <= previous:
            seconds = previous + 1 / fps
        previous = seconds
        yield seconds


def _retrieve(capture: _Capture, path: Path, seconds: float) -> np.ndarray:
    ok, frame = capture.reader.retrieve()
    if not ok:
        raise VideoError(f"Cannot decode frame at {seconds:.2f}s: {path}")
    return frame


class FrameReader:
    """Any frame by number, scaled down to fit a size, with the same times as read_frames.

    A seek is only trusted once the timestamp shows which frame it really landed on.
    """

    def __init__(self, path: Path, fit: tuple[int, int]) -> None:
        info = read_info(path)
        self._path = path
        with closing(_Capture(path)) as capture:
            self.times = np.array(list(_grab_times(capture, info.fps)))
        if len(self.times) == 0:
            raise VideoError(f"No frames in video: {path}")
        shortest_gap = float(np.diff(self.times).min(initial=1 / info.fps))
        self._tolerance = shortest_gap * SEEK_TOLERANCE_SHARE
        scale = min(1.0, fit[0] / info.width, fit[1] / info.height)
        self._size = (round(info.width * scale), round(info.height * scale))
        self._recent: OrderedDict[int, np.ndarray] = OrderedDict()
        self._capture = _Capture(path)
        self._grabbed = -1

    def frame(self, index: int) -> np.ndarray:
        if index not in self._recent:
            if not self._grabbed < index <= self._grabbed + SEEK_DISTANCE:
                self._seek_before(index)
            while self._grabbed < index:
                if not self._capture.reader.grab():
                    raise VideoError(f"Cannot read frame {index}: {self._path}")
                self._grabbed += 1
                if self._grabbed > index - KEPT_WHILE_SEEKING:
                    self._keep()
        return self._recent[index]

    def close(self) -> None:
        self._capture.close()

    def _keep(self) -> None:
        picture = _retrieve(self._capture, self._path, float(self.times[self._grabbed]))
        self._recent[self._grabbed] = cv2.resize(picture, self._size, interpolation=cv2.INTER_AREA)
        self._recent.move_to_end(self._grabbed)
        while len(self._recent) > KEPT_FRAMES:
            self._recent.popitem(last=False)

    def _seek_before(self, index: int) -> None:
        """Leave the reader on a known frame before `index`, restarting the file if need be."""
        for margin in SEEK_MARGINS:
            start = index - margin
            if start <= 0:
                break
            self._capture.reader.set(cv2.CAP_PROP_POS_MSEC, float(self.times[start]) * 1000)
            if not self._capture.reader.grab():
                continue
            landed = int(np.abs(self.times - self._capture.seconds).argmin())
            if abs(self.times[landed] - self._capture.seconds) > self._tolerance:
                continue
            if landed < index:
                self._grabbed = landed
                return
        self._capture.close()
        self._capture = _Capture(self._path)
        self._grabbed = -1
