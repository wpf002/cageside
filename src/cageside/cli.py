"""Command line: cageside run, label, score, measure and bench."""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import ValidationError

from cageside.bench import compare, format_comparison, load_official
from cageside.config import Config, PoseSettings, Window, find_config, load_config
from cageside.extract import Detector, yolo_detector
from cageside.files import replacing
from cageside.identity import IdentityError
from cageside.label_window import label_video
from cageside.labels import load_labels
from cageside.measure import find_clips, format_report, measure_clip
from cageside.pipeline import process_video
from cageside.results import load_results
from cageside.score import format_score, score_strikes
from cageside.video import VideoError

DEFAULT_OUTPUT = Path("out")


def main(
    arguments: Sequence[str] | None = None,
    make_detector: Callable[[PoseSettings], Detector] = yolo_detector,
) -> int:
    options = _parser().parse_args(arguments)
    try:
        if options.command == "bench":
            rows = compare(load_results(options.strikes), load_official(options.official))
            print(format_comparison(rows))
        elif options.command == "score":
            score = score_strikes(load_results(options.strikes), load_labels(options.labels))
            print(format_score(score))
        elif options.command == "measure":
            measure(options, make_detector)
        elif options.command == "label":
            config = _load_config(options.config)
            fighters = (config.fighter_a.name, config.fighter_b.name)
            print(f"Saved to {label_video(options.video, fighters)}")
        else:
            run(options, make_detector)
    except (OSError, ValueError, RuntimeError, VideoError, IdentityError) as error:
        print(f"Error: {_describe(error)}", file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cageside", description="Count strikes in fight video.")
    commands = parser.add_subparsers(dest="command", required=True)

    run_command = commands.add_parser("run", help="count strikes in a video")
    run_command.add_argument("video", type=Path)
    run_command.add_argument("--config", type=Path, help="default: cageside.toml in this folder")
    run_command.add_argument("--start", type=float, help="seconds")
    run_command.add_argument("--end", type=float, help="seconds")
    run_command.add_argument("--model", help="pose model file")
    run_command.add_argument("--image-size", type=int, help="pose model input size")
    run_command.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="output folder")
    run_command.add_argument("--no-overlay", action="store_true", help="skip the overlay video")

    label_command = commands.add_parser("label", help="mark strikes by hand")
    label_command.add_argument("video", type=Path)
    label_command.add_argument("--config", type=Path, help="default: cageside.toml in this folder")

    score_command = commands.add_parser("score", help="check each strike against hand labels")
    score_command.add_argument("strikes", type=Path, help="strikes.json from cageside run")
    score_command.add_argument("labels", type=Path, help="labels.json from cageside label")

    measure_command = commands.add_parser("measure", help="run and score folders of labelled clips")
    measure_command.add_argument("folders", type=Path, nargs="+", help="such as data/tune")
    measure_command.add_argument("--config", type=Path, help="for clips with no .toml of their own")
    measure_command.add_argument("--report", type=Path, help="also save the tables to this file")
    measure_command.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="output folder")

    bench_command = commands.add_parser("bench", help="compare totals with official stats")
    bench_command.add_argument("strikes", type=Path, help="strikes.json from cageside run")
    bench_command.add_argument("official", type=Path, help="JSON: name, then thrown and landed")
    return parser


def run(options: argparse.Namespace, make_detector: Callable[[PoseSettings], Detector]) -> None:
    config = _with_overrides(_load_config(options.config), options)
    folder = options.out / options.video.stem
    results = process_video(
        options.video, config, folder, make_detector, overlay=not options.no_overlay
    )
    for name, totals in results.totals.items():
        lost = results.lost_share[name]
        print(f"{name}: {totals.landed} landed of {totals.thrown} thrown, lost {lost:.0%}")
    print(f"Saved to {folder}")


def measure(options: argparse.Namespace, make_detector: Callable[[PoseSettings], Detector]) -> None:
    default = _load_config(options.config)
    clips = {folder: find_clips(folder, default) for folder in options.folders}
    measured = {
        folder.name: [
            measure_clip(clip, options.out / folder.name, make_detector) for clip in found
        ]
        for folder, found in clips.items()
    }
    report = format_report(measured)
    print(report)
    if options.report is not None:
        with replacing(options.report) as file:
            file.write(report.encode())


def _load_config(explicit: Path | None) -> Config:
    path = find_config(explicit, Path.cwd())
    print(f"Config: {path or 'built-in defaults'}")
    return load_config(path)


def _with_overrides(config: Config, options: argparse.Namespace) -> Config:
    """Apply command-line options, validating the combined values again."""
    window = {"start": options.start, "end": options.end}
    pose = {"model": options.model, "image_size": options.image_size}
    return config.model_copy(
        update={
            "window": Window.model_validate(config.window.model_dump() | _given(window)),
            "pose": PoseSettings.model_validate(config.pose.model_dump() | _given(pose)),
        }
    )


def _given(values: dict[str, object]) -> dict[str, object]:
    return {name: value for name, value in values.items() if value is not None}


def _describe(error: Exception) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
    return str(error)
