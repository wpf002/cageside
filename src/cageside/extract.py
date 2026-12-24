"""The pose pass: people, joints and region colours per frame, cached in tracks.npz."""

import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from cageside.appearance import Region, sample_regions
from cageside.config import PoseSettings, Window
from cageside.files import replacing
from cageside.keypoints import KEYPOINT_COUNT
from cageside.video import VideoError, read_frames, read_info

CACHE_FORMAT = 1


@dataclass(frozen=True)
class FrameDetections:
    """People found in one frame."""

    track_ids: np.ndarray
    boxes: np.ndarray
    keypoints: np.ndarray


Detector = Callable[[np.ndarray], FrameDetections]


@dataclass(frozen=True)
class Tracks:
    """All detections in the window. Row i was seen in frame frame_of[i]."""

    times: np.ndarray
    frame_of: np.ndarray
    track_ids: np.ndarray
    boxes: np.ndarray
    keypoints: np.ndarray
    region_colours: np.ndarray

    @property
    def frame_count(self) -> int:
        return len(self.times)


def yolo_detector(settings: PoseSettings) -> Detector:
    """Load the pose model and tracker. Tracker state lives as long as the returned function."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("The pose model is not installed. Run: uv sync --extra pose") from error

    model = YOLO(settings.model, task="pose")
    device = settings.device or _mac_gpu()

    def detect(frame: np.ndarray) -> FrameDetections:
        result = model.track(
            frame,
            persist=True,
            imgsz=settings.image_size,
            conf=settings.confidence,
            tracker=settings.tracker,
            device=device,
            classes=[0],
            verbose=False,
        )[0].cpu()
        if result.boxes is None or result.boxes.id is None or result.keypoints is None:
            return no_detections()
        return FrameDetections(
            track_ids=result.boxes.id.numpy().astype(np.int64),
            boxes=result.boxes.xyxy.numpy(),
            keypoints=result.keypoints.data.numpy(),
        )

    return detect


def _mac_gpu() -> str | None:
    """Name the Mac's GPU if it has one, because the model library only looks for NVIDIA's."""
    import torch

    return "mps" if torch.backends.mps.is_available() else None


def no_detections() -> FrameDetections:
    return FrameDetections(
        track_ids=np.empty(0, dtype=np.int64),
        boxes=np.empty((0, 4)),
        keypoints=np.empty((0, KEYPOINT_COUNT, 3)),
    )


def extract_tracks(video: Path, window: Window, detect: Detector) -> Tracks:
    times: list[float] = []
    found: list[FrameDetections] = []
    colours: list[np.ndarray] = []
    for seconds, frame in read_frames(video, window):
        people = detect(frame)
        times.append(seconds)
        found.append(people)
        colours.extend(sample_regions(frame, person) for person in people.keypoints)
    if not times:
        raise VideoError(f"No frames between {window.start}s and {window.end or 'the end'}s")
    return Tracks(
        times=np.array(times),
        frame_of=np.repeat(np.arange(len(found)), [len(people.track_ids) for people in found]),
        track_ids=np.concatenate([people.track_ids for people in found]),
        boxes=np.concatenate([people.boxes for people in found]),
        keypoints=np.concatenate([people.keypoints for people in found]),
        region_colours=np.array(colours).reshape(-1, len(Region), 3),
    )


def cache_key(video: Path, window: Window, pose: PoseSettings) -> str:
    """Describe everything the pose pass depends on. A different key means a stale cache."""
    file = video.stat()
    return json.dumps(
        {
            "format": CACHE_FORMAT,
            "video": str(video.resolve()),
            "size": file.st_size,
            "modified_ns": file.st_mtime_ns,
            "window": window.model_dump(),
            "pose": pose.model_dump(),
        },
        sort_keys=True,
    )


def load_cache(path: Path, key: str) -> Tracks | None:
    """Return the cached tracks, or None if they are missing, unreadable or out of date."""
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            if "key" not in stored or str(stored["key"]) != key:
                return None
            return Tracks(**{field.name: stored[field.name] for field in fields(Tracks)})
    except (zipfile.BadZipFile, ValueError, KeyError, EOFError) as error:
        print(f"Ignoring unreadable cache {path}: {error}")
        return None


def save_cache(path: Path, key: str, tracks: Tracks) -> None:
    arrays = {field.name: getattr(tracks, field.name) for field in fields(Tracks)}
    with replacing(path) as file:
        np.savez_compressed(file, key=np.array(key), **arrays)


def load_or_extract(
    video: Path,
    window: Window,
    pose: PoseSettings,
    cache: Path,
    make_detector: Callable[[PoseSettings], Detector] = yolo_detector,
) -> Tracks:
    read_info(video)
    key = cache_key(video, window, pose)
    cached = load_cache(cache, key)
    if cached is not None:
        print(f"Using cached pose pass: {cache}")
        return cached
    tracks = extract_tracks(video, window, make_detector(pose))
    save_cache(cache, key, tracks)
    return tracks
