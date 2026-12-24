import os

import cv2
import numpy as np
import pytest
from synthetic import Look, Person, detector_for, draw_person, write_video

from cageside.config import PoseSettings, Window
from cageside.extract import load_or_extract, yolo_detector
from cageside.video import VideoError

FPS = 20.0
PEOPLE = [
    Person(1, Look((62, 54, 54)), lambda time: (200, 1)),
    Person(2, Look((215, 189, 150), shorts=(30, 70, 190)), lambda time: (380, -1)),
]


def record(path, seconds=1.0, brightness=60):
    frames = []
    for index in range(round(seconds * FPS)):
        frame = np.full((480, 640, 3), brightness, dtype=np.uint8)
        for person in PEOPLE:
            draw_person(frame, person.joints(index / FPS), person.look)
        frames.append(frame)
    write_video(path, frames, FPS)


class Extraction:
    """Runs the pose pass on one clip and counts how often the model was really used."""

    def __init__(self, folder):
        self.video = folder / "clip.mp4"
        self.cache = folder / "out" / "tracks.npz"
        self.passes = 0
        record(self.video)

    def make_detector(self, settings):
        self.passes += 1
        return detector_for(PEOPLE, FPS)

    def run(self, window=None, pose=None, video=None):
        return load_or_extract(
            video or self.video,
            window or Window(),
            pose or PoseSettings(),
            self.cache,
            self.make_detector,
        )


@pytest.fixture
def extraction(tmp_path):
    return Extraction(tmp_path)


def test_unchanged_run_uses_the_cache(extraction):
    first, second = extraction.run(), extraction.run()
    assert extraction.passes == 1
    np.testing.assert_array_equal(first.keypoints, second.keypoints)
    np.testing.assert_array_equal(first.region_colours, second.region_colours)
    assert first.frame_count == 20


@pytest.mark.parametrize(
    "change",
    [
        {"window": Window(start=0.2)},
        {"window": Window(end=0.5)},
        {"pose": PoseSettings(model="yolo11x-pose.pt")},
        {"pose": PoseSettings(image_size=1280)},
        {"pose": PoseSettings(confidence=0.4)},
        {"pose": PoseSettings(tracker="botsort.yaml")},
    ],
    ids=["start", "end", "model", "image size", "confidence", "tracker"],
)
def test_changed_settings_redo_the_pose_pass(extraction, change):
    extraction.run()
    extraction.run(**change)
    assert extraction.passes == 2


def test_replaced_video_redoes_the_pose_pass(extraction):
    extraction.run()
    record(extraction.video, seconds=0.5)
    assert extraction.run().frame_count == 10
    assert extraction.passes == 2


def test_new_modified_time_alone_redoes_the_pose_pass(extraction):
    extraction.run()
    stat = extraction.video.stat()
    os.utime(extraction.video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    extraction.run()
    assert extraction.passes == 2


def test_different_video_with_the_same_size_and_time_redoes_the_pose_pass(extraction, tmp_path):
    extraction.run()
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(extraction.video.read_bytes())
    stat = extraction.video.stat()
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    extraction.run(video=copy)
    assert extraction.passes == 2


@pytest.mark.parametrize("damage", [b"", b"not a cache", None], ids=["empty", "junk", "cut off"])
def test_damaged_cache_is_replaced(extraction, damage):
    extraction.run()
    whole = extraction.cache.read_bytes()
    extraction.cache.write_bytes(whole[: len(whole) // 2] if damage is None else damage)
    extraction.run()
    extraction.run()
    assert extraction.passes == 2


def test_window_selects_frames_by_time(extraction):
    tracks = extraction.run(window=Window(start=0.25, end=0.5))
    np.testing.assert_allclose(tracks.times, [0.25, 0.3, 0.35, 0.4, 0.45], atol=1e-3)


def test_empty_window_and_missing_video_are_errors(extraction, tmp_path):
    with pytest.raises(VideoError, match="No frames"):
        extraction.run(window=Window(start=50))
    with pytest.raises(VideoError, match="Cannot open"):
        extraction.run(video=tmp_path / "missing.mp4")


@pytest.mark.parametrize(
    ("setting", "has_gpu", "expected"),
    [(None, True, "mps"), (None, False, None), ("cpu", True, "cpu")],
)
def test_mac_gpu_is_used_unless_a_device_is_set(monkeypatch, setting, has_gpu, expected):
    import torch
    import ultralytics

    used = []

    class RecordingModel:
        def __init__(self, *arguments, **options):
            pass

        def track(self, frame, device, **options):
            used.append(device)
            return [ultralytics.engine.results.Results(frame, path="", names={})]

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: has_gpu)
    monkeypatch.setattr(ultralytics, "YOLO", RecordingModel)
    people = yolo_detector(PoseSettings(device=setting))(np.zeros((8, 8, 3), dtype=np.uint8))
    assert used == [expected]
    assert len(people.track_ids) == 0


def test_real_pose_model_returns_the_expected_shapes(tmp_path):
    """Runs the real model code with untrained weights, so nothing is downloaded."""
    from ultralytics import YOLO

    weights = tmp_path / "untrained-pose.pt"
    YOLO("yolo11n-pose.yaml").save(weights)
    detect = yolo_detector(PoseSettings(model=str(weights), image_size=64, device="cpu"))
    people = detect(cv2.UMat(np.zeros((64, 64, 3), dtype=np.uint8)).get())
    count = len(people.track_ids)
    assert people.boxes.shape == (count, 4)
    assert people.keypoints.shape == (count, 17, 3)
