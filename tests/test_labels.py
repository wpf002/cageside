import json

import numpy as np
import pytest
from pydantic import ValidationError
from synthetic import write_video

from cageside.label_window import compose, label_video
from cageside.labeller import ESCAPE, Labeller
from cageside.labels import (
    Label,
    LabelFile,
    clock,
    labels_path,
    load_labels,
    open_labels,
    save_labels,
)
from cageside.strikes import Kind, Outcome, Target

FIGHTERS = ("Red", "Blue")
FPS = 10
RED_JAB = "1plh"
BLUE_LOW_KICK = "2kxg"


class Saves:
    def __init__(self) -> None:
        self.files: list[LabelFile] = []

    def __call__(self, labels: LabelFile) -> None:
        self.files.append(labels)


@pytest.fixture
def saves():
    return Saves()


@pytest.fixture
def labeller(saves):
    times = np.arange(30 * FPS) / FPS
    return Labeller(times, LabelFile(video="clip.mp4", fighters=FIGHTERS), saves)


def press(labeller: Labeller, keys: str) -> None:
    for key in keys:
        labeller.press(key)


def test_four_keys_make_one_label_and_save_it(labeller, saves):
    press(labeller, "]].." + RED_JAB)
    expected = Label(
        fighter="Red", time=2.2, kind=Kind.PUNCH, outcome=Outcome.LANDED, target=Target.HEAD
    )
    assert labeller.labels.labels == (expected,)
    assert saves.files[-1].labels == (expected,)
    assert labeller.choices == {}


def test_choices_work_in_any_order_and_can_be_corrected(labeller):
    press(labeller, "gx1k2")
    label = labeller.labels.labels[0]
    assert (label.fighter, label.kind, label.outcome, label.target) == (
        "Red",
        Kind.KICK,
        Outcome.BLOCKED,
        Target.LEG,
    )
    assert labeller.choices == {"fighter": "Blue"}
    press(labeller, "12pmb")
    assert labeller.labels.labels[1].fighter == "Blue"


def test_first_choice_pauses_and_the_finished_label_resumes(labeller):
    press(labeller, " ")
    labeller.advance(1.0)
    press(labeller, "1")
    assert not labeller.playing
    labeller.advance(1.0)
    press(labeller, "p,lh")
    assert labeller.labels.labels[0].time == 0.9
    assert labeller.playing


def test_label_made_while_paused_stays_paused(labeller):
    press(labeller, RED_JAB)
    assert not labeller.playing


def test_escape_clears_choices_without_touching_labels(labeller, saves):
    press(labeller, RED_JAB + "2k" + ESCAPE)
    assert labeller.choices == {}
    assert len(labeller.labels.labels) == 1
    assert len(saves.files) == 1


def test_undo_removes_the_last_made_and_saves(labeller, saves):
    press(labeller, "]]" + RED_JAB + "[" + BLUE_LOW_KICK + "u")
    assert [label.fighter for label in labeller.labels.labels] == ["Red"]
    assert saves.files[-1] == labeller.labels
    press(labeller, "uu")
    assert labeller.labels.labels == ()


def test_playback_follows_the_clock_and_the_speed(labeller):
    press(labeller, " ")
    labeller.advance(2.05)
    assert labeller.time == 2.0
    press(labeller, "ss")
    for _ in range(40):
        labeller.advance(0.1)
    assert labeller.speed == 0.25
    assert labeller.time == pytest.approx(3.0, abs=0.11)
    press(labeller, "s")
    assert labeller.speed == 1.0


def test_playback_stops_at_the_end(labeller):
    press(labeller, " ")
    labeller.advance(100)
    assert (labeller.time, labeller.playing) == (29.9, False)
    press(labeller, " .]")
    assert (labeller.time, labeller.playing) == (29.9, False)


def test_stepping_stays_inside_the_video_and_pauses(labeller):
    press(labeller, ",")
    assert labeller.index == 0
    press(labeller, " .")
    assert (labeller.index, labeller.playing) == (1, False)


def test_unknown_keys_do_nothing(labeller, saves):
    press(labeller, "z9\t")
    assert (labeller.index, labeller.choices, saves.files) == (0, {}, [])


def test_panel_shows_choices_as_they_are_made(labeller):
    frame = np.zeros((720, 1080, 3), dtype=np.uint8)
    before = compose(frame, labeller)
    press(labeller, "1")
    after = compose(frame, labeller)
    assert after.shape == (720, 1400, 3)
    assert (before[:, :1080] == 0).all()
    assert (before[:, 1080:] != after[:, 1080:]).any()


def test_label_file_of_another_video_or_fight_is_refused(tmp_path):
    video = tmp_path / "round.mp4"
    save_labels(labels_path(video), LabelFile(video="round.mp4", fighters=FIGHTERS))
    assert open_labels(video, FIGHTERS).labels == ()
    with pytest.raises(ValueError, match=r"belongs to round\.mp4"):
        open_labels(tmp_path / "round.mov", FIGHTERS)
    with pytest.raises(ValueError, match="made for Red and Blue"):
        open_labels(video, ("Rojas", "Bell"))


def test_damaged_label_file_is_an_error_and_is_left_alone(tmp_path):
    video = tmp_path / "round.mp4"
    labels_path(video).write_text('{"video": "round.mp4"')
    with pytest.raises(ValidationError):
        open_labels(video, FIGHTERS)
    assert labels_path(video).read_text() == '{"video": "round.mp4"'


@pytest.mark.parametrize(
    ("seconds", "text"), [(0, "0:00.00"), (59.999, "1:00.00"), (83.25, "1:23.25")]
)
def test_clock(seconds, text):
    assert clock(seconds) == text


class ScriptedWindow:
    """Presses one key per frame shown, then quits."""

    def __init__(self, keys: str) -> None:
        self.keys = iter(keys + "q")
        self.closed = False

    def show(self, picture: np.ndarray) -> None:
        assert picture.dtype == np.uint8

    def read_key(self, wait_ms: int) -> str | None:
        return next(self.keys)

    def close(self) -> None:
        self.closed = True


def test_label_save_reopen_and_continue(tmp_path):
    video = tmp_path / "clip.mp4"
    write_video(video, [np.zeros((48, 64, 3), dtype=np.uint8)] * (30 * FPS), FPS)

    first = ScriptedWindow("]" * 12 + RED_JAB)
    path = label_video(video, FIGHTERS, first)
    assert first.closed
    assert path == tmp_path / "clip.labels.json"
    assert [label.time for label in load_labels(path).labels] == [12.0]

    label_video(video, FIGHTERS, ScriptedWindow("]" + BLUE_LOW_KICK))
    assert [label.time for label in load_labels(path).labels] == [12.0, 13.0]

    label_video(video, FIGHTERS, ScriptedWindow("u"))
    assert json.loads(path.read_text())["labels"] == [
        {"fighter": "Red", "time": 12.0, "kind": "punch", "outcome": "landed", "target": "head"}
    ]
    assert sorted(file.name for file in tmp_path.iterdir()) == ["clip.labels.json", "clip.mp4"]
