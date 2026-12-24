from contextlib import closing

import numpy as np
import pytest
from synthetic import write_video

from cageside.config import Window
from cageside.video import KEPT_FRAMES, FrameReader, VideoError, read_frames

FPS = 25.0
FRAMES = 400
BITS = 9


def numbered_frame(number: int) -> np.ndarray:
    """A picture that spells out its own frame number in black and white blocks."""
    bits = [(number >> bit) & 1 for bit in range(BITS)]
    row = np.repeat(np.array(bits, dtype=np.uint8) * 255, 32)
    return np.repeat(np.tile(row, (64, 1))[:, :, None], 3, axis=2)


def read_number(frame: np.ndarray) -> int:
    blocks = np.array_split(frame[:, :, 0].mean(axis=0), BITS)
    return sum(int(block.mean() > 127) << bit for bit, block in enumerate(blocks))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "numbered.mp4"
    write_video(path, [numbered_frame(number) for number in range(FRAMES)], FPS)
    return path


def test_any_order_of_frames_is_exact(clip):
    order = [0, 1, 2, 1, 0, 399, 398, 200, 201, 199, 150, 390, 5, 60, 61, 300]
    with closing(FrameReader(clip, (320, 240))) as reader:
        assert [read_number(reader.frame(index)) for index in order] == order


def test_stepping_back_past_the_kept_frames_is_exact(clip):
    order = list(range(350, 350 - KEPT_FRAMES - 40, -1))
    with closing(FrameReader(clip, (320, 240))) as reader:
        assert [read_number(reader.frame(index)) for index in order] == order


def test_times_match_the_pose_pass(clip):
    with closing(FrameReader(clip, (320, 240))) as reader:
        times = [seconds for seconds, _ in read_frames(clip, Window())]
        np.testing.assert_array_equal(reader.times, times)


def test_frames_are_scaled_to_fit_without_stretching(clip):
    with closing(FrameReader(clip, (144, 720))) as reader:
        assert reader.frame(0).shape == (32, 144, 3)


def test_missing_video_is_an_error(tmp_path):
    with pytest.raises(VideoError, match="Cannot open"):
        FrameReader(tmp_path / "missing.mp4", (320, 240))
