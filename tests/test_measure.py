import numpy as np
import pytest
from synthetic import (
    LEFT_JAB,
    RIGHT_CROSS,
    Look,
    Move,
    Person,
    detector_for,
    draw_person,
    write_video,
)

from cageside.cli import main
from cageside.labels import Label, LabelFile, labels_path, save_labels
from cageside.strikes import Kind, Outcome, Target

FPS = 30.0
SECONDS = 2.0
RED = Look((62, 54, 54), shorts=(200, 30, 35))
BLUE = Look((215, 189, 150), shorts=(30, 70, 190))
FIGHT = [
    Person(1, RED, lambda time: (200, 1), moves=(Move(LEFT_JAB, 0.4), Move(RIGHT_CROSS, 1.2))),
    Person(2, BLUE, lambda time: (360, -1)),
]
ALONE = FIGHT[:1]
NAMES = '[fighter_a]\nname = "{}"\nshorts = "red"\n[fighter_b]\nname = "{}"\nshorts = "blue"\n'


def label(fighter: str, time: float) -> Label:
    return Label(
        fighter=fighter, time=time, kind=Kind.PUNCH, outcome=Outcome.LANDED, target=Target.HEAD
    )


def add_clip(folder, name, people, labels, names=("Red", "Blue")):
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for index in range(round(SECONDS * FPS)):
        frame = np.full((480, 640, 3), 60, dtype=np.uint8)
        for person in people:
            draw_person(frame, person.joints(index / FPS), person.look)
        frames.append(frame)
    video = folder / name
    write_video(video, frames, FPS)
    save_labels(labels_path(video), LabelFile(video=name, fighters=names, labels=labels))
    return video


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cageside.toml").write_text(NAMES.format("Red", "Blue"))
    return tmp_path


def measure(*arguments: str, people=FIGHT) -> int:
    return main(["measure", *arguments], make_detector=lambda settings: detector_for(people, FPS))


def cells(report: str, first: str) -> list[list[str]]:
    rows = [line.strip("| ").split(" | ") for line in report.splitlines() if line.startswith("|")]
    return [row[1:] for row in rows if row[0] == first]


def test_report_scores_each_clip_and_the_folder(project):
    tune = project / "data" / "tune"
    add_clip(tune, "one.mp4", FIGHT, (label("Red", 0.55), label("Red", 1.35)))
    add_clip(tune, "two.mp4", FIGHT, (label("Red", 0.55), label("Blue", 1.35)))
    assert measure("data/tune", "--report", "docs/accuracy.md") == 0
    report = (project / "docs" / "accuracy.md").read_text()

    perfect, half = "1.00 / 1.00 / 1.00", "0.50 / 0.50 / 0.50"
    pooled = "0.75 / 0.75 / 0.75"
    assert cells(report, "one.mp4") == [
        [perfect, perfect, "0%", "0%", "0"],
        ["Red", "2 / 2", "2 / 2", "0%"],
        ["Blue", "0 / 0", "0 / 0", "0%"],
    ]
    assert cells(report, "two.mp4")[0] == [half, half, "100%", "100%", "1"]
    assert cells(report, "**All**") == [[pooled, pooled, "50%", "50%", "1"]]
    assert (project / "out" / "tune" / "one" / "overlay.mp4").is_file()


def test_clip_where_fighters_are_not_found_counts_as_all_missed(project):
    add_clip(project / "tune", "one.mp4", ALONE, (label("Red", 0.55),))
    assert measure("tune", "--report", "report.md", people=ALONE) == 0
    report = (project / "report.md").read_text()
    assert cells(report, "one.mp4")[0] == [
        "n/a / 0.00 / 0.00",
        "n/a / 0.00 / 0.00",
        "100%",
        "100%",
        "0",
    ]
    assert "one.mp4 failed: Could not find two fighters" in report


def test_clip_uses_the_config_beside_it(project):
    video = add_clip(
        project / "tune", "one.mp4", FIGHT, (label("Rojas", 0.55),), names=("Rojas", "Bell")
    )
    video.with_suffix(".toml").write_text(NAMES.format("Rojas", "Bell"))
    assert measure("tune", "--report", "report.md") == 0
    assert cells((project / "report.md").read_text(), "one.mp4")[1][0] == "Rojas"


def test_same_clip_name_in_two_folders_is_kept_apart(project):
    add_clip(project / "tune", "one.mp4", FIGHT, (label("Red", 0.55),))
    add_clip(project / "test", "one.mp4", FIGHT, (label("Red", 0.55),))
    assert measure("tune", "test") == 0
    assert (project / "out/tune/one/strikes.json").is_file()
    assert (project / "out/test/one/strikes.json").is_file()


def test_problems_are_reported_before_any_clip_is_run(project, capsys):
    good = add_clip(project / "tune", "one.mp4", FIGHT, ())
    (project / "tune" / "two.mp4").write_bytes(good.read_bytes())
    assert measure("tune") == 1
    assert "Not labelled yet in tune: two.mp4" in capsys.readouterr().err
    (project / "empty").mkdir()
    assert measure("empty") == 1
    assert "No videos in empty" in capsys.readouterr().err
    add_clip(project / "names", "one.mp4", FIGHT, (), names=("Rojas", "Bell"))
    assert measure("names") == 1
    assert "labelled for Rojas and Bell" in capsys.readouterr().err
    assert not (project / "out").exists()
