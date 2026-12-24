import json

import cv2
import numpy as np
import pytest
from synthetic import LEFT_JAB, Look, Move, Person, detector_for, draw_person, write_video

from cageside.cli import main

FPS = 30.0
SECONDS = 2.0
PEOPLE = [
    Person(
        1,
        Look((62, 54, 54), shorts=(200, 30, 35)),
        lambda time: (200, 1),
        moves=(Move(LEFT_JAB, 0.5), Move(LEFT_JAB, 1.3)),
    ),
    Person(2, Look((215, 189, 150), shorts=(30, 70, 190)), lambda time: (360, -1)),
    Person(3, Look((215, 189, 150), shirt=(22, 22, 24)), lambda time: (560, -1)),
]
CONFIG = """
[fighter_a]
name = "Rojas"
shorts = "red"

[fighter_b]
name = "Bell"
shorts = "blue"

[cage]
image_points = [[100, 380], [600, 380], [600, 460], [100, 460]]
floor_points = [[-2, -1], [2, -1], [2, 1], [-2, 1]]
"""


@pytest.fixture
def folder(tmp_path, monkeypatch):
    frames = []
    for index in range(round(SECONDS * FPS)):
        frame = np.full((480, 720, 3), 60, dtype=np.uint8)
        for person in PEOPLE:
            draw_person(frame, person.joints(index / FPS), person.look)
        frames.append(frame)
    write_video(tmp_path / "clip.mp4", frames, FPS)
    (tmp_path / "cageside.toml").write_text(CONFIG)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(*arguments: str) -> int:
    return main(arguments, make_detector=lambda settings: detector_for(PEOPLE, FPS))


def test_run_then_bench(folder, capsys):
    assert run("run", "clip.mp4") == 0
    results = json.loads((folder / "out/clip/strikes.json").read_text())
    assert results["totals"] == {
        "Rojas": {"thrown": 2, "landed": 2},
        "Bell": {"thrown": 0, "landed": 0},
    }
    assert [strike["time"] for strike in results["strikes"]] == pytest.approx(
        [0.65, 1.45], abs=0.07
    )
    assert set(results["cage"]) == {"Rojas", "Bell"}
    assert cv2.imread(str(folder / "out/clip/cage-map.png")) is not None

    (folder / "official.json").write_text(json.dumps(results["totals"]))
    assert run("bench", "out/clip/strikes.json", "official.json") == 0
    assert "+0%" in capsys.readouterr().out


def test_overlay_has_every_frame_and_is_drawn_on(folder):
    assert run("run", "clip.mp4") == 0
    source, overlay = (
        cv2.VideoCapture(str(path))
        for path in (folder / "clip.mp4", folder / "out/clip/overlay.mp4")
    )
    assert overlay.get(cv2.CAP_PROP_FRAME_COUNT) == source.get(cv2.CAP_PROP_FRAME_COUNT)
    assert overlay.get(cv2.CAP_PROP_FRAME_WIDTH) == 720
    (_, before), (_, after) = source.read(), overlay.read()
    changed = np.abs(before.astype(int) - after.astype(int)).max(axis=2) > 60
    assert changed[:80].any(), "scoreboard"
    assert changed[200:400].any(), "skeletons"


def test_options_override_the_config_file(folder):
    assert run("run", "clip.mp4", "--no-overlay", "--start", "1.0") == 0
    results = json.loads((folder / "out/clip/strikes.json").read_text())
    assert results["start"] == pytest.approx(1.0, abs=0.04)
    assert not (folder / "out/clip/overlay.mp4").exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("run", "missing.mp4"), "Cannot open video"),
        (("run", "clip.mp4", "--config", "typo.toml"), "Config file not found"),
        (("run", "clip.mp4", "--start", "3", "--end", "1"), "later than start"),
    ],
)
def test_mistakes_give_a_message_and_a_failing_exit_code(folder, capsys, arguments, message):
    assert run(*arguments) == 1
    assert message in capsys.readouterr().err
