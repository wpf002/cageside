"""Takes one video from pose pass to saved results."""

from collections.abc import Callable
from pathlib import Path

import cv2

from cageside.cagemap import CageSummary, draw_cage_map, floor_positions, summarise
from cageside.config import Config, PoseSettings
from cageside.extract import Detector, load_or_extract
from cageside.identity import Fighters, identify_fighters
from cageside.render import FIGHTER_BGR, render_overlay
from cageside.results import Results, save_results
from cageside.strikes import detect_strikes
from cageside.video import VideoError


def process_video(
    video: Path,
    config: Config,
    folder: Path,
    make_detector: Callable[[PoseSettings], Detector],
    overlay: bool,
) -> Results:
    tracks = load_or_extract(
        video, config.window, config.pose, folder / "tracks.npz", make_detector
    )
    fighters = identify_fighters(tracks, config)
    strikes = detect_strikes(fighters, config.strikes)
    results = Results(
        video=video.name,
        start=float(tracks.times[0]),
        end=float(tracks.times[-1]),
        fighters=fighters.names,
        lost_share=dict(zip(fighters.names, fighters.lost_share, strict=True)),
        strikes=strikes,
        cage=_map_cage(fighters, config, folder),
    )
    save_results(folder / "strikes.json", results)
    if overlay:
        render_overlay(video, config.window, fighters, strikes, folder / "overlay.mp4")
    return results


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
