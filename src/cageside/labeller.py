"""What each key does while labelling. Knows nothing about windows or files."""

from collections.abc import Callable
from enum import StrEnum

import numpy as np

from cageside.labels import Label, LabelFile
from cageside.strikes import Kind, Outcome, Target

ESCAPE = "\x1b"
SPEEDS = (1.0, 0.5, 0.25)
JUMP_SECONDS = 1.0


class Choice(StrEnum):
    """The four things to choose for each strike."""

    FIGHTER = "fighter"
    KIND = "kind"
    OUTCOME = "outcome"
    TARGET = "target"


class Labeller:
    """Playback position and the strike being described.

    A strike is recorded once all four choices are made, at the frame then on screen. The first
    choice pauses the video, so the frame can still be corrected by stepping.
    """

    def __init__(
        self, times: np.ndarray, labels: LabelFile, save: Callable[[LabelFile], None]
    ) -> None:
        self.times = times
        self.labels = labels
        self.choices: dict[Choice, str] = {}
        self.playing = False
        self.speed = SPEEDS[0]
        self.finished = False
        self._save = save
        self._resume_after_label = False
        self._clock = 0.0
        self._go_to(max((label.time for label in labels.labels), default=float(times[0])))
        first, second = labels.fighters
        self.choice_keys: dict[str, tuple[Choice, str]] = {
            "1": (Choice.FIGHTER, first),
            "2": (Choice.FIGHTER, second),
            "p": (Choice.KIND, Kind.PUNCH),
            "k": (Choice.KIND, Kind.KICK),
            "l": (Choice.OUTCOME, Outcome.LANDED),
            "x": (Choice.OUTCOME, Outcome.BLOCKED),
            "m": (Choice.OUTCOME, Outcome.MISSED),
            "h": (Choice.TARGET, Target.HEAD),
            "b": (Choice.TARGET, Target.BODY),
            "g": (Choice.TARGET, Target.LEG),
        }
        self._controls: dict[str, Callable[[], None]] = {
            " ": self._toggle_play,
            ",": lambda: self._step(-1),
            ".": lambda: self._step(1),
            "[": lambda: self._jump(-JUMP_SECONDS),
            "]": lambda: self._jump(JUMP_SECONDS),
            "s": self._change_speed,
            "u": self._undo,
            ESCAPE: self.choices.clear,
            "q": self._finish,
        }

    @property
    def time(self) -> float:
        return float(self.times[self.index])

    def press(self, key: str) -> None:
        if key in self.choice_keys:
            self._choose(*self.choice_keys[key])
        elif key in self._controls:
            self._controls[key]()

    def advance(self, seconds: float) -> None:
        """Move playback on by some real time."""
        if not self.playing:
            return
        self._clock += seconds * self.speed
        self.index = int(np.searchsorted(self.times, self._clock, side="right")) - 1
        if self.index == len(self.times) - 1:
            self.playing = False

    def _choose(self, choice: Choice, value: str) -> None:
        if not self.choices:
            self._resume_after_label = self.playing
            self.playing = False
        self.choices[choice] = value
        if len(self.choices) < len(Choice):
            return
        label = Label.model_validate({**self.choices, "time": round(self.time, 3)})
        self.choices.clear()
        self._replace_labels((*self.labels.labels, label))
        self.playing = self._resume_after_label

    def _undo(self) -> None:
        self._replace_labels(self.labels.labels[:-1])

    def _replace_labels(self, labels: tuple[Label, ...]) -> None:
        self.labels = self.labels.model_copy(update={"labels": labels})
        self._save(self.labels)

    def _toggle_play(self) -> None:
        self.playing = not self.playing and self.index < len(self.times) - 1

    def _step(self, frames: int) -> None:
        self.playing = False
        self.index = min(max(self.index + frames, 0), len(self.times) - 1)
        self._clock = self.time

    def _jump(self, seconds: float) -> None:
        self._go_to(self.time + seconds)

    def _go_to(self, time: float) -> None:
        self.index = int(np.abs(self.times - time).argmin())
        self._clock = self.time

    def _change_speed(self) -> None:
        self.speed = SPEEDS[(SPEEDS.index(self.speed) + 1) % len(SPEEDS)]

    def _finish(self) -> None:
        self.finished = True
