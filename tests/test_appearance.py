import numpy as np
import pytest
from synthetic import RGB, Look, body, draw_person

from cageside.appearance import Region, ShirtVerdict, sample_regions, shirt_verdict

# The ten Monk Skin Tone swatches, plus the case that broke the original shirt check.
SKIN_TONES: dict[str, RGB] = {
    "monk-01": (246, 237, 228),
    "monk-02": (243, 231, 219),
    "monk-03": (247, 234, 208),
    "monk-04": (234, 218, 186),
    "monk-05": (215, 189, 150),
    "monk-06": (160, 126, 86),
    "monk-07": (130, 92, 67),
    "monk-08": (96, 65, 52),
    "monk-09": (58, 49, 42),
    "monk-10": (41, 36, 32),
    "reported": (62, 54, 54),
}
LIGHTS = {"warm": (1.0, 0.8, 0.55), "neutral": (1.0, 1.0, 1.0), "cool": (0.7, 0.85, 1.0)}
SHIRTS: dict[str, RGB] = {"black": (22, 22, 24), "white": (235, 235, 235), "grey": (128, 128, 128)}
FRAMES = 6
SENSOR_NOISE = 4.0

# Pairs whose fabric and skin are nearly the same colour, so one picture can't separate them.
# test_identity.py checks that a referee in this state is still kept out of the fight.
INSEPARABLE = {
    ("white", "monk-01"),
    ("white", "monk-02"),
    ("black", "monk-08"),
    ("black", "monk-09"),
    ("black", "monk-10"),
    ("black", "reported"),
}

every_skin = pytest.mark.parametrize("skin", SKIN_TONES.values(), ids=SKIN_TONES.keys())
every_light = pytest.mark.parametrize("light", LIGHTS.values(), ids=LIGHTS.keys())


def judge(look: Look, light: tuple[float, float, float], torso_strength: float = 1.0):
    noise = np.random.default_rng(1)
    samples = []
    for index in range(FRAMES):
        frame = np.full((480, 500, 3), 60, dtype=np.uint8)
        joints = body(200 + index * 3, 1)
        draw_person(frame, joints, look, light, torso_strength)
        noisy = np.clip(frame + noise.normal(0, SENSOR_NOISE, frame.shape), 0, 255)
        samples.append(sample_regions(noisy.astype(np.uint8), joints))
    return shirt_verdict(np.array(samples))


@every_light
@every_skin
@pytest.mark.parametrize("torso_strength", [0.6, 1.0, 1.5])
def test_bare_torso_is_never_clothed(skin, light, torso_strength):
    assert judge(Look(skin), light, torso_strength) is not ShirtVerdict.CLOTHED


@every_light
@every_skin
def test_evenly_lit_bare_torso_is_bare(skin, light):
    assert judge(Look(skin), light) is ShirtVerdict.BARE


@every_light
@pytest.mark.parametrize("long_sleeves", [False, True], ids=["short", "long"])
@pytest.mark.parametrize("skin_name", SKIN_TONES)
@pytest.mark.parametrize("shirt_name", SHIRTS)
def test_shirts_are_caught(shirt_name, skin_name, long_sleeves, light):
    look = Look(SKIN_TONES[skin_name], shirt=SHIRTS[shirt_name], long_sleeves=long_sleeves)
    verdict = judge(look, light)
    if (shirt_name, skin_name) in INSEPARABLE:
        assert verdict is not ShirtVerdict.BARE
    else:
        assert verdict is ShirtVerdict.CLOTHED


def test_unseen_face_gives_no_verdict():
    samples = np.full((FRAMES, len(Region), 3), 120.0)
    samples[:, Region.FACE] = np.nan
    assert shirt_verdict(samples) is ShirtVerdict.UNCERTAIN


def test_regions_are_sampled_from_the_right_places():
    look = Look((200, 150, 120), shorts=(30, 70, 190), shirt=(235, 235, 235))
    frame = np.full((480, 500, 3), 60, dtype=np.uint8)
    joints = body(200, 1)
    draw_person(frame, joints, look)
    colours = sample_regions(frame, joints)
    expected = [look.skin, look.shirt, look.shorts]
    np.testing.assert_allclose(colours, expected, atol=1)


def test_person_outside_the_picture_has_no_colours():
    frame = np.zeros((480, 500, 3), dtype=np.uint8)
    assert np.isnan(sample_regions(frame, body(2000, 1))).all()
