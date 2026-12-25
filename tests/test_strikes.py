import numpy as np
import pytest
from synthetic import (
    BODY_KICK,
    BODY_PUNCH,
    HEAD_KICK,
    LEFT_JAB,
    LEG_PUNCH,
    LOW_KICK,
    RIGHT_CROSS,
    Move,
    fight,
)

from cageside.config import StrikeSettings
from cageside.strikes import Kind, Outcome, Side, Target, detect_strikes

RULES = StrikeSettings()
BOXING_RULES = StrikeSettings(boxing=True)
KICK_SECONDS = 0.3

every_rate = pytest.mark.parametrize("fps", [29.97, 60.0])


def found(fighters):
    return detect_strikes(fighters, RULES)


@every_rate
@pytest.mark.parametrize(
    ("pose", "kind", "side", "target"),
    [
        (LEFT_JAB, Kind.PUNCH, Side.LEFT, Target.HEAD),
        (RIGHT_CROSS, Kind.PUNCH, Side.RIGHT, Target.HEAD),
        (BODY_PUNCH, Kind.PUNCH, Side.RIGHT, Target.BODY),
        (HEAD_KICK, Kind.KICK, Side.RIGHT, Target.HEAD),
        (BODY_KICK, Kind.KICK, Side.RIGHT, Target.BODY),
        (LOW_KICK, Kind.KICK, Side.RIGHT, Target.LEG),
    ],
)
def test_each_strike_is_found_once_and_described(pose, kind, side, target, fps):
    out = KICK_SECONDS if kind is Kind.KICK else 0.15
    strikes = found(fight((Move(pose, 0.8, out, out),), fps=fps, noise=0.5))
    assert len(strikes) == 1
    strike = strikes[0]
    assert (strike.fighter, strike.kind, strike.side, strike.target, strike.outcome) == (
        "Red",
        kind,
        side,
        target,
        Outcome.LANDED,
    )
    assert strike.time == pytest.approx(0.8 + out, abs=0.05)


@every_rate
def test_punch_that_falls_short_is_missed(fps):
    strikes = found(fight((Move(LEFT_JAB, 0.8),), distance=2.3, fps=fps))
    assert [strike.outcome for strike in strikes] == [Outcome.MISSED]


@every_rate
def test_punch_onto_the_forearm_is_blocked(fps):
    strikes = found(fight((Move(LEFT_JAB, 0.8),), distance=1.9, fps=fps))
    assert [strike.outcome for strike in strikes] == [Outcome.BLOCKED]


def test_punch_from_across_the_cage_is_not_a_strike():
    assert found(fight((Move(LEFT_JAB, 0.8),), distance=5.0)) == []


@every_rate
def test_combination_is_counted_strike_by_strike(fps):
    moves = (Move(LEFT_JAB, 0.5), Move(RIGHT_CROSS, 0.75), Move(LEFT_JAB, 1.1))
    strikes = found(fight(moves, fps=fps))
    assert [strike.side for strike in strikes] == [Side.LEFT, Side.RIGHT, Side.LEFT]


def test_arm_swing_during_a_kick_is_not_a_punch():
    swing = Move(LEFT_JAB, 0.85)
    kick = Move(HEAD_KICK, 0.8, KICK_SECONDS, KICK_SECONDS)
    assert [strike.kind for strike in found(fight((swing, kick)))] == [Kind.KICK]


def test_boxing_ignores_a_kick_but_keeps_the_punch_beside_it():
    punch = Move(LEFT_JAB, 0.85)
    kick = Move(HEAD_KICK, 0.8, KICK_SECONDS, KICK_SECONDS)
    strikes = detect_strikes(fight((punch, kick)), BOXING_RULES)
    assert [(strike.kind, strike.side) for strike in strikes] == [(Kind.PUNCH, Side.LEFT)]


def test_boxing_ignores_a_punch_to_the_leg():
    fighters = fight((Move(LEG_PUNCH, 0.8),))
    assert [strike.target for strike in found(fighters)] == [Target.LEG]
    assert detect_strikes(fighters, BOXING_RULES) == []


@every_rate
@pytest.mark.parametrize("noise", [0.0, 1.5])
def test_standing_in_guard_is_not_striking(noise, fps):
    assert found(fight(noise=noise, fps=fps)) == []


def test_camera_pan_is_not_striking():
    assert found(fight(shift=lambda time: 400 * time)) == []


def test_slow_reach_is_not_a_punch():
    assert found(fight((Move(LEFT_JAB, 0.3, 0.8, 0.8),))) == []


def test_step_forward_is_not_a_kick():
    step = {14: (0.35, 0.85), 16: (0.7, 1.6)}
    assert found(fight((Move(step, 0.8, 0.2, 0.2),))) == []


def test_punch_survives_a_short_gap_in_the_joints():
    fighters = fight((Move(LEFT_JAB, 0.8),))
    fighters.keypoints[0, 50:53] = np.nan
    assert len(found(fighters)) == 1


def test_nothing_is_counted_while_the_opponent_is_lost():
    fighters = fight((Move(LEFT_JAB, 0.8),))
    fighters.keypoints[1, 30:80] = np.nan
    assert found(fighters) == []


def test_strikes_are_credited_to_the_right_fighter():
    fighters = fight((Move(LEFT_JAB, 0.8),))
    swapped = type(fighters)(fighters.names, fighters.keypoints[::-1].copy(), fighters.times)
    assert [strike.fighter for strike in found(swapped)] == ["Blue"]
