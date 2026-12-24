import numpy as np
import pytest
from synthetic import FLOOR, TORSO, fight

from cageside.cagemap import draw_cage_map, floor_positions, summarise
from cageside.config import CageSettings

FLOOR_Y = 250 + FLOOR * TORSO
# 100 pixels per metre, with the cage centre at (400, FLOOR_Y).
CAGE = CageSettings(
    image_points=(
        (300, FLOOR_Y - 100),
        (500, FLOOR_Y - 100),
        (500, FLOOR_Y + 100),
        (300, FLOOR_Y + 100),
    ),
    floor_points=((-1, -1), (1, -1), (1, 1), (-1, 1)),
    radius=4.0,
)


def test_feet_are_placed_on_the_floor_in_metres():
    positions = floor_positions(fight(), CAGE)
    # Ankles sit at +0.2 and -0.3 torso lengths, so feet average 5 pixels behind the hips.
    np.testing.assert_allclose(positions[0, 0], [-2.05, 0], atol=1e-3)
    np.testing.assert_allclose(positions[1, 0], [-0.35, 0], atol=1e-3)


def test_lost_fighter_has_no_position():
    fighters = fight()
    fighters.keypoints[0, :10] = np.nan
    positions = floor_positions(fighters, CAGE)
    assert np.isnan(positions[0, :10]).all()
    assert np.isfinite(positions[0, 10:]).all()


def test_summary_of_a_walk_from_centre_to_fence():
    times = np.arange(0, 5, 0.1)
    walk = np.column_stack([times * 0.8, np.zeros_like(times)])
    summary = summarise(walk, times, CAGE)
    assert summary.centre_share == pytest.approx(0.52, abs=0.03)
    assert summary.centre_share + summary.fence_share == pytest.approx(1)
    assert summary.metres_moved_per_minute == pytest.approx(48, rel=0.25)


def test_summary_when_never_seen():
    summary = summarise(np.full((5, 2), np.nan), np.arange(5.0), CAGE)
    assert summary.centre_share == summary.metres_moved_per_minute == 0


def test_map_marks_positions():
    picture = draw_cage_map(
        np.array([[[2.0, 0.0]], [[-2.0, 0.0]]]), ((0, 0, 255), (255, 0, 0)), CAGE
    )
    assert picture[300, 435].tolist() == [0, 0, 255]
    assert picture[300, 165].tolist() == [255, 0, 0]
