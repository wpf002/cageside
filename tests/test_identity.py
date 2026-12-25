import numpy as np
import pytest
from synthetic import Look, Person, fight, scene

from cageside.appearance import ShirtVerdict, shirt_verdict
from cageside.config import Config, FighterSettings
from cageside.identity import IdentityError, identify_fighters

LIGHT_SKIN = (215, 189, 150)
DARK_SKIN = (62, 54, 54)
COOL = (0.7, 0.85, 1.0)
RED = Look(DARK_SKIN, shorts=(200, 30, 35))
BLUE = Look(LIGHT_SKIN, shorts=(30, 70, 190))
CONFIG = Config(
    fighter_a=FighterSettings(name="Red", shorts="red"),
    fighter_b=FighterSettings(name="Blue", shorts="blue"),
)


def drift(time: float) -> float:
    return 20 * float(np.sin(time))


red = Person(1, RED, lambda time: (400 + drift(time), 1))
blue = Person(2, BLUE, lambda time: (580 + drift(time), -1))


def circling_referee(look: Look) -> Person:
    return Person(3, look, lambda time: (800 - 40 * abs(time - 2), -1))


def hips_x(fighters, index: int) -> np.ndarray:
    return fighters.keypoints[index, :, [11, 12], 0].mean(axis=0)


def expected_x(person: Person, times: np.ndarray) -> list[float]:
    return [person.place(time)[0] for time in times]


def test_dark_skinned_fighter_is_kept_and_referee_dropped_in_cool_light():
    referee = circling_referee(Look(LIGHT_SKIN, shorts=(20, 20, 20), shirt=(22, 22, 24)))
    tracks = scene([referee, red, blue], light=COOL)
    fighters = identify_fighters(tracks, CONFIG)
    assert fighters.lost_share == (0.0, 0.0)
    np.testing.assert_allclose(hips_x(fighters, 0), expected_x(red, tracks.times), atol=0.5)
    np.testing.assert_allclose(hips_x(fighters, 1), expected_x(blue, tracks.times), atol=0.5)


def test_referee_whose_shirt_matches_his_skin_is_settled_by_closeness():
    look = Look(DARK_SKIN, shorts=(20, 20, 20), shirt=(22, 22, 24), long_sleeves=True)
    tracks = scene([circling_referee(look), red, blue], light=COOL)
    referee_rows = tracks.track_ids == 3
    assert shirt_verdict(tracks.region_colours[referee_rows]) is ShirtVerdict.UNCERTAIN
    fighters = identify_fighters(tracks, CONFIG)
    np.testing.assert_allclose(hips_x(fighters, 0), expected_x(red, tracks.times), atol=0.5)
    np.testing.assert_allclose(hips_x(fighters, 1), expected_x(blue, tracks.times), atol=0.5)


def test_broken_tracks_are_joined():
    people = [
        blue,
        red.renamed(1, 0.0, 2.0),
        red.renamed(7, 2.3, 4.0),
    ]
    tracks = scene(people)
    fighters = identify_fighters(tracks, CONFIG)
    missing = np.isnan(hips_x(fighters, 0))
    assert tracks.times[missing].tolist() == pytest.approx([2.0, 2.1, 2.2])
    assert fighters.lost_share[1] == 0.0


def test_both_fighters_changing_track_numbers_are_not_swapped():
    people = [
        red.renamed(1, 0.0, 2.2),
        blue.renamed(2, 0.0, 2.2),
        blue.renamed(8, 2.4, 4.0),
        red.renamed(9, 2.4, 4.0),
    ]
    tracks = scene(people)
    fighters = identify_fighters(tracks, CONFIG)
    late = tracks.times >= 2.4
    np.testing.assert_allclose(
        hips_x(fighters, 0)[late], expected_x(red, tracks.times[late]), atol=0.5
    )


def test_track_that_moves_to_the_other_fighter_is_split():
    people = [
        red.renamed(1, 0.0, 2.0),
        blue.renamed(2, 0.0, 2.0),
        blue.renamed(1, 2.0, 4.0),
        red.renamed(9, 2.0, 4.0),
    ]
    tracks = scene(people)
    fighters = identify_fighters(tracks, CONFIG)
    assert fighters.lost_share == (0.0, 0.0)
    np.testing.assert_allclose(hips_x(fighters, 0), expected_x(red, tracks.times), atol=0.5)
    np.testing.assert_allclose(hips_x(fighters, 1), expected_x(blue, tracks.times), atol=0.5)


def test_fighter_whose_colours_are_covered_for_a_while_is_kept():
    covered = Person(2, Look(LIGHT_SKIN, shorts=(200, 30, 35)), blue.place)
    people = [red, blue.renamed(2, 0.0, 2.5), covered.renamed(2, 2.5, 4.0)]
    tracks = scene(people)
    fighters = identify_fighters(tracks, CONFIG)
    assert fighters.lost_share == (0.0, 0.0)
    np.testing.assert_allclose(hips_x(fighters, 1), expected_x(blue, tracks.times), atol=0.5)


def test_uncertain_referee_does_not_fill_in_for_a_lost_fighter():
    look = Look(DARK_SKIN, shorts=(20, 20, 20), shirt=(22, 22, 24), long_sleeves=True)
    people = [red, blue.renamed(2, 0.0, 2.0), circling_referee(look).renamed(3, 2.0, 4.0)]
    tracks = scene(people, light=COOL)
    fighters = identify_fighters(tracks, CONFIG)
    assert np.isnan(hips_x(fighters, 1)[tracks.times >= 2.0]).all()


def test_spectators_sitting_together_are_not_the_fighters():
    seats = [Person(i, BLUE, lambda t, x=x: (x, 1), scale=0.3) for i, x in ((5, 100), (6, 130))]
    fighters = identify_fighters(scene([*seats, red, blue]), CONFIG)
    assert hips_x(fighters, 0).min() > 300


def test_without_colours_fighter_a_is_on_the_left():
    fighters = identify_fighters(scene([blue, red]), Config())
    assert (hips_x(fighters, 0) < hips_x(fighters, 1)).all()


def test_starting_side_decides_names_when_tracks_break_before_the_fighters_cross():
    starts_left = Person(1, RED, lambda time: (400 + 50 * time, 1))
    starts_right = Person(2, BLUE, lambda time: (580 - 50 * time, -1))
    tracks = scene(
        [starts_left, starts_right.renamed(2, 0.0, 1.5), starts_right.renamed(7, 1.9, 4.0)]
    )
    fighters = identify_fighters(tracks, Config())
    np.testing.assert_allclose(hips_x(fighters, 0), expected_x(starts_left, tracks.times), atol=0.5)


def test_shorts_decide_names_even_when_red_is_on_the_right():
    right_red = Person(1, RED, lambda time: (600, -1))
    left_blue = Person(2, BLUE, lambda time: (420, 1))
    fighters = identify_fighters(scene([right_red, left_blue]), CONFIG)
    assert fighters.names == ("Red", "Blue")
    assert hips_x(fighters, 0)[0] == pytest.approx(600)


def test_sparring_in_shirts_needs_the_check_off():
    shirts = [
        Person(1, Look(LIGHT_SKIN, shirt=(128, 128, 128)), lambda time: (400, 1)),
        Person(2, Look(LIGHT_SKIN, shirt=(22, 22, 24)), lambda time: (580, -1)),
    ]
    tracks = scene(shirts)
    with pytest.raises(IdentityError, match="shirt_check = false"):
        identify_fighters(tracks, Config())
    fighters = identify_fighters(tracks, Config(shirt_check=False))
    assert fighters.lost_share == (0.0, 0.0)


def test_lost_share_counts_missing_frames():
    fighters = fight(seconds=1.0, fps=10)
    fighters.keypoints[1, :3] = np.nan
    assert fighters.lost_share == (0.0, pytest.approx(0.3))
