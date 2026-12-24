"""Runs and scores folders of labelled clips, and writes the results as tables."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cageside.config import Config, PoseSettings, load_config
from cageside.extract import Detector
from cageside.identity import IdentityError
from cageside.labels import LabelFile, labels_path, load_labels
from cageside.pipeline import process_video
from cageside.results import Results
from cageside.score import Accuracy, Score, score_strikes, share

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v"}

NOTES = """\
- **Thrown** and **Landed** are precision / recall / F1. A strike matches a label from the same \
fighter within 0.25 seconds.
- **Lost** is the share of frames in which that fighter was not found.
- **Wrong Fighter** counts strikes credited to the other fighter. It points to identity swaps; \
count the swaps themselves on the overlay video.
- **Total Error** adds up how far each fighter's count is from the labels, over the labelled \
count, so one fighter's extra strikes can't cancel the other's missing ones.
- A clip where the fighters were not found counts every labelled strike as missed.
"""


@dataclass(frozen=True)
class Clip:
    video: Path
    config: Config
    labels: LabelFile


@dataclass(frozen=True)
class Measured:
    """One clip's score. `failure` says why the clip could not be processed, if it couldn't."""

    clip: Clip
    results: Results
    score: Score
    failure: str | None = None


def find_clips(folder: Path, default: Config) -> list[Clip]:
    """Collect a folder's videos. Fails before any slow work if one has no labels."""
    videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    if not videos:
        raise ValueError(f"No videos in {folder}")
    unlabelled = [video.name for video in videos if not labels_path(video).is_file()]
    if unlabelled:
        raise ValueError(f"Not labelled yet in {folder}: {', '.join(unlabelled)}")
    return [_load_clip(video, default) for video in videos]


def _load_clip(video: Path, default: Config) -> Clip:
    own_config = video.with_suffix(".toml")
    config = load_config(own_config) if own_config.is_file() else default
    labels = load_labels(labels_path(video))
    names = (config.fighter_a.name, config.fighter_b.name)
    if set(labels.fighters) != set(names):
        raise ValueError(
            f"{video.name} is labelled for {' and '.join(labels.fighters)}, "
            f"but its config names {' and '.join(names)}"
        )
    return Clip(video, config, labels)


def measure_clip(
    clip: Clip, output: Path, make_detector: Callable[[PoseSettings], Detector]
) -> Measured:
    print(f"Measuring {clip.video}")
    folder = output / clip.video.stem
    try:
        results = process_video(clip.video, clip.config, folder, make_detector, overlay=True)
    except IdentityError as error:
        results = _nothing_found(clip)
        return Measured(clip, results, score_strikes(results, clip.labels), str(error))
    return Measured(clip, results, score_strikes(results, clip.labels))


def _nothing_found(clip: Clip) -> Results:
    window = clip.config.window
    names = (clip.config.fighter_a.name, clip.config.fighter_b.name)
    return Results(
        video=clip.video.name,
        start=window.start,
        end=float("inf") if window.end is None else window.end,
        fighters=names,
        lost_share=dict.fromkeys(names, 1.0),
        strikes=[],
    )


def format_report(measured: dict[str, list[Measured]]) -> str:
    sections = ["# Accuracy", NOTES]
    for folder, clips in measured.items():
        sections += [f"## {folder.title()}", _summary_table(clips), _fighter_table(clips)]
        sections += [
            f"{item.clip.video.name} failed: {item.failure}" for item in clips if item.failure
        ]
    return "\n\n".join(section.strip() for section in sections) + "\n"


def _summary_table(clips: list[Measured]) -> str:
    rows = [
        (
            item.clip.video.name,
            _three(item.score.thrown),
            _three(item.score.landed),
            _total_error([item], "thrown"),
            _total_error([item], "landed"),
            str(item.score.wrong_fighter),
        )
        for item in clips
    ]
    rows.append(
        (
            "**All**",
            _three(_pool([item.score.thrown for item in clips])),
            _three(_pool([item.score.landed for item in clips])),
            _total_error(clips, "thrown"),
            _total_error(clips, "landed"),
            str(sum(item.score.wrong_fighter for item in clips)),
        )
    )
    headings = (
        "Clip",
        "Thrown",
        "Landed",
        "Thrown Total Error",
        "Landed Total Error",
        "Wrong Fighter",
    )
    return _table(headings, rows)


def _fighter_table(clips: list[Measured]) -> str:
    rows = []
    for item in clips:
        for name in item.results.fighters:
            counts = {
                row.measure: f"{row.counted} / {row.expected}"
                for row in item.score.totals
                if row.fighter == name
            }
            lost = f"{item.results.lost_share[name]:.0%}"
            rows.append((item.clip.video.name, name, counts["thrown"], counts["landed"], lost))
    headings = ("Clip", "Fighter", "Thrown Counted / Labelled", "Landed Counted / Labelled", "Lost")
    return _table(headings, rows)


def _pool(parts: list[Accuracy]) -> Accuracy:
    return Accuracy(
        correct=sum(part.correct for part in parts),
        detected=sum(part.detected for part in parts),
        labelled=sum(part.labelled for part in parts),
    )


def _total_error(clips: list[Measured], measure: str) -> str:
    rows = [row for item in clips for row in item.score.totals if row.measure == measure]
    labelled = sum(row.expected for row in rows)
    if labelled == 0:
        return "n/a"
    return f"{sum(abs(row.counted - row.expected) for row in rows) / labelled:.0%}"


def _three(accuracy: Accuracy) -> str:
    return " / ".join(map(share, (accuracy.precision, accuracy.recall, accuracy.f1)))


def _table(headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = [headings, tuple("---" for _ in headings), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)
