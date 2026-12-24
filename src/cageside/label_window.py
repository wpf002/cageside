"""The labelling window: the video beside a panel of keys."""

import time
from contextlib import closing
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from cageside.labeller import Choice, Labeller
from cageside.labels import clock, describe, labels_path, open_labels, save_labels
from cageside.video import FrameReader

TITLE = "Cageside Label"
PICTURE_SIZE = (1080, 720)
PANEL_WIDTH = 320
MARGIN = 20
LINE = 24
RECENT_LABELS = 4
MARKER_SECONDS = 0.1

PANEL_BGR = (42, 34, 30)
TEXT_BGR = (238, 240, 242)
MUTED_BGR = (176, 170, 164)
ACCENT_BGR = (70, 190, 250)
FONT = cv2.FONT_HERSHEY_SIMPLEX

PLAYING_WAIT_MS = 1
PAUSED_WAIT_MS = 30
# A slow seek must not make playback leap ahead to catch up.
MAX_ADVANCE_SECONDS = 0.25

CONTROLS = (
    ("Space", "Play / Pause"),
    (", .", "Step 1 Frame"),
    ("[ ]", "Jump 1 Second"),
    ("S", "Speed"),
    ("U", "Undo"),
    ("Esc", "Clear Choices"),
    ("Q", "Quit"),
)


class Window(Protocol):
    def show(self, picture: np.ndarray) -> None: ...

    def read_key(self, wait_ms: int) -> str | None: ...

    def close(self) -> None: ...


class OpenCvWindow:
    def __init__(self) -> None:
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)

    def show(self, picture: np.ndarray) -> None:
        cv2.imshow(TITLE, picture)

    def read_key(self, wait_ms: int) -> str | None:
        code = cv2.waitKey(wait_ms)
        if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            return "q"
        return None if code < 0 else chr(code & 0xFF).lower()

    def close(self) -> None:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def label_video(video: Path, fighters: tuple[str, str], window: Window | None = None) -> Path:
    """Label a video until the user quits. Every change is saved as it is made."""
    saved = open_labels(video, fighters)
    path = labels_path(video)
    with (
        closing(FrameReader(video, PICTURE_SIZE)) as reader,
        closing(window or OpenCvWindow()) as screen,
    ):
        labeller = Labeller(reader.times, saved, lambda labels: save_labels(path, labels))
        before = time.monotonic()
        while not labeller.finished:
            screen.show(compose(reader.frame(labeller.index), labeller))
            key = screen.read_key(PLAYING_WAIT_MS if labeller.playing else PAUSED_WAIT_MS)
            now = time.monotonic()
            labeller.advance(min(now - before, MAX_ADVANCE_SECONDS))
            before = now
            if key is not None:
                labeller.press(key)
    return path


def compose(frame: np.ndarray, labeller: Labeller) -> np.ndarray:
    """Put the frame and the panel side by side."""
    height, width = frame.shape[:2]
    panel_height = max(height, PICTURE_SIZE[1])
    canvas = np.full((panel_height, width + PANEL_WIDTH, 3), PANEL_BGR, dtype=np.uint8)
    canvas[:height, :width] = frame
    _draw_panel(canvas, width + MARGIN, labeller)
    return canvas


def _draw_panel(canvas: np.ndarray, left: int, labeller: Labeller) -> None:
    line = 2 * LINE
    _write(canvas, f"{clock(labeller.time)} / {clock(float(labeller.times[-1]))}", left, line, 0.8)
    state = "Playing" if labeller.playing else "Paused"
    _write(canvas, f"{state}  {labeller.speed:g}x", left, line + LINE, colour=MUTED_BGR)

    line += 2 * LINE + 6
    for choice in Choice:
        _write(canvas, "Type" if choice is Choice.KIND else choice.title(), left, line, 0.45)
        column = left
        for key, (group, value) in labeller.choice_keys.items():
            if group is choice:
                chosen = labeller.choices.get(choice) == value
                column = _draw_choice(canvas, f"{key.upper()} {value}", column, line + LINE, chosen)
        line += 2 * LINE + 10

    for key, action in CONTROLS:
        _write(canvas, key, left, line, colour=ACCENT_BGR)
        _write(canvas, action, left + 70, line)
        line += LINE

    line += LINE // 2
    made = labeller.labels.labels
    _write(canvas, f"Labels  {len(made)}", left, line, 0.45)
    for label in reversed(made[-RECENT_LABELS:]):
        line += LINE
        here = abs(label.time - labeller.time) <= MARKER_SECONDS
        text = f"{'> ' if here else ''}{describe(label)}"
        _write(canvas, text, left, line, 0.42, ACCENT_BGR if here else MUTED_BGR)


def _draw_choice(canvas: np.ndarray, text: str, left: int, line: int, chosen: bool) -> int:
    """Draw one key, filled in when chosen, and return where the next one starts."""
    text = _shorten(text[:2] + text[2:3].upper() + text[3:])
    (width, _), _ = cv2.getTextSize(text, FONT, 0.45, 1)
    corners = (left - 4, line - 16), (left + width + 4, line + 7)
    cv2.rectangle(canvas, *corners, ACCENT_BGR if chosen else MUTED_BGR, -1 if chosen else 1)
    _write(canvas, text, left, line, 0.45, PANEL_BGR if chosen else TEXT_BGR)
    return left + width + 16


def _shorten(text: str, limit: int = 14) -> str:
    return text if len(text) <= limit else f"{text[: limit - 2]}.."


def _write(
    canvas: np.ndarray,
    text: str,
    left: int,
    line: int,
    size: float = 0.5,
    colour: tuple[int, int, int] = TEXT_BGR,
) -> None:
    cv2.putText(canvas, text, (left, line), FONT, size, colour, 1, cv2.LINE_AA)
