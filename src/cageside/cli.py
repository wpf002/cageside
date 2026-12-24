"""Command line: cageside run, label, score and bench."""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
from pydantic import ValidationError

from cageside.bench import compare, format_comparison, load_official
from cageside.cagemap import CageSummary, draw_cage_map, floor_positions, summarise
from cageside.config import Config, PoseSettings, Window, find_config, load_config
from cageside.extract import Detector, load_or_extract, yolo_detector
from cageside.identity import Fighters, IdentityError, identify_fighters
from cageside.label_window import label_video
from cageside.labels import load_labels
from cageside.render import FIGHTER_BGR, render_overlay
from cageside.results import Results, load_results, save_results
from cageside.score import format_score, score_strikes
from cageside.strikes import detect_strikes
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

    bench_command = commands.add_parser("bench", help="compare totals with official stats")
    bench_command.add_argument("strikes", type=Path, help="strikes.json from cageside run")
    bench_command.add_argument("official", type=Path, help="JSON: name, then thrown and landed")
    return parser


def run(options: argparse.Namespace, make_detector: Callable[[PoseSettings], Detector]) -> None:
    config = _with_overrides(_load_config(options.config), options)

    folder = options.out / options.video.stem
    tracks = load_or_extract(
        options.video, config.window, config.pose, folder / "tracks.npz", make_detector
    )
    fighters = identify_fighters(tracks, config)
    strikes = detect_strikes(fighters, config.strikes)
    results = Results(
        video=options.video.name,
        start=float(tracks.times[0]),
        end=float(tracks.times[-1]),
        fighters=fighters.names,
        lost_share=dict(zip(fighters.names, fighters.lost_share, strict=True)),
        strikes=strikes,
        cage=_map_cage(fighters, config, folder),
    )
    save_results(folder / "strikes.json", results)
    if not options.no_overlay:
        render_overlay(options.video, config.window, fighters, strikes, folder / "overlay.mp4")
    for name, totals in results.totals.items():
        lost = results.lost_share[name]
        print(f"{name}: {totals.landed} landed of {totals.thrown} thrown, lost {lost:.0%}")
    print(f"Saved to {folder}")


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


def _map_cage(fighters: Fighters, config: Config, folder: Path) -> dict[str, CageSummary] | None:
    if config.cage is None:
        return None
    positions = floor_positions(fighters, config.cage)
    picture = folder / "cage-map.png"
    if not cv2.imwrite(str(picture), draw_cage_map(positions, FIGHTER_BGR, config.cage)):
        raise VideoError(f"Cannot write image: {picture}")
    return {
        name: summarise(path, fighters.times, config.cage)
        for name, path in zip(fighters.names, positions, strict=True)
    }


def _describe(error: Exception) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
    return str(error)
