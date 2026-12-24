import itertools

import numpy as np
import pytest

from cageside.cli import main
from cageside.labels import Label, LabelFile, save_labels
from cageside.results import Results, save_results
from cageside.score import MATCH_SECONDS, format_score, match_times, score_strikes
from cageside.strikes import Kind, Outcome, Side, Strike, Target

LANDED, BLOCKED, MISSED = Outcome.LANDED, Outcome.BLOCKED, Outcome.MISSED


def results(*strikes: tuple[str, float, Outcome], start: float = 0, end: float = 60) -> Results:
    return Results(
        video="clip.mp4",
        start=start,
        end=end,
        fighters=("Red", "Blue"),
        lost_share={"Red": 0, "Blue": 0},
        strikes=[
            Strike(fighter, time, Kind.PUNCH, Side.LEFT, outcome, Target.HEAD)
            for fighter, time, outcome in strikes
        ],
    )


def labels(*marked: tuple[str, float, Outcome], video: str = "clip.mp4") -> LabelFile:
    return LabelFile(
        video=video,
        fighters=("Red", "Blue"),
        labels=tuple(
            Label(fighter=f, time=t, kind=Kind.PUNCH, outcome=o, target=Target.HEAD)
            for f, t, o in marked
        ),
    )


def test_mixed_round():
    score = score_strikes(
        results(
            ("Red", 1.0, LANDED),
            ("Red", 2.0, LANDED),
            ("Red", 5.0, MISSED),
            ("Blue", 3.0, LANDED),
        ),
        labels(
            ("Red", 1.1, LANDED),
            ("Red", 2.2, BLOCKED),
            ("Red", 8.0, LANDED),
            ("Blue", 3.1, LANDED),
            ("Blue", 9.0, MISSED),
        ),
    )
    thrown, landed = score.thrown, score.landed
    assert (thrown.correct, thrown.detected, thrown.labelled) == (3, 4, 5)
    assert (thrown.precision, thrown.recall) == (0.75, 0.6)
    assert thrown.f1 == pytest.approx(2 * 0.75 * 0.6 / (0.75 + 0.6))
    assert (landed.correct, landed.detected, landed.labelled) == (2, 3, 3)
    assert [strike.time for strike in score.false_alarms] == [5.0]
    assert [label.time for label in score.misses] == [8.0, 9.0]
    assert [label.time for _, label in score.landed_errors] == [2.2]
    errors = {(row.fighter, row.measure): row.percent_error for row in score.totals}
    assert errors == {
        ("Red", "thrown"): 0,
        ("Red", "landed"): 0,
        ("Blue", "thrown"): -50,
        ("Blue", "landed"): 0,
    }


def test_equal_totals_do_not_hide_wrong_strikes():
    score = score_strikes(results(("Red", 1.0, LANDED)), labels(("Red", 7.0, LANDED)))
    assert all(row.percent_error in (0, None) for row in score.totals)
    assert score.thrown.f1 == 0


def test_two_strikes_cannot_share_one_label():
    score = score_strikes(
        results(("Red", 1.0, LANDED), ("Red", 1.2, LANDED)), labels(("Red", 1.15, LANDED))
    )
    assert [(strike.time, label.time) for strike, label in score.pairs] == [(1.2, 1.15)]
    assert [strike.time for strike in score.false_alarms] == [1.0]


def test_one_strike_cannot_use_two_labels():
    score = score_strikes(
        results(("Red", 1.0, LANDED)), labels(("Red", 0.9, LANDED), ("Red", 1.05, LANDED))
    )
    assert [label.time for label in score.misses] == [0.9]


def test_the_other_fighter_never_matches():
    score = score_strikes(results(("Red", 1.0, LANDED)), labels(("Blue", 1.0, LANDED)))
    assert score.pairs == []


def test_limit_is_a_quarter_of_a_second():
    assert match_times([10.35], [10.1]) == [(0, 0)]
    assert match_times([10.36], [10.1]) == []


def test_fast_combination_keeps_every_pair():
    # The nearest label to the first strike is the second one, which would strand strike two.
    assert match_times([1.0, 1.3], [0.8, 1.1]) == [(0, 0), (1, 1)]


def test_matching_is_as_good_as_trying_every_pairing():
    numbers = np.random.default_rng(3)
    for _ in range(150):
        detected = sorted(numbers.uniform(0, 1.5, numbers.integers(0, 6)).tolist())
        labelled = sorted(numbers.uniform(0, 1.5, numbers.integers(0, 6)).tolist())
        shorter, longer = sorted((detected, labelled), key=len)
        most = max(
            sum(abs(a - b) <= MATCH_SECONDS for a, b in zip(shorter, chosen, strict=True))
            for chosen in itertools.permutations(longer, len(shorter))
        )
        pairs = match_times(detected, labelled)
        assert len(pairs) == most
        assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == len(pairs)
        assert all(abs(detected[i] - labelled[j]) <= MATCH_SECONDS + 0.001 for i, j in pairs)


def test_empty_files():
    nothing = score_strikes(results(), labels())
    assert (nothing.thrown.precision, nothing.thrown.recall, nothing.thrown.f1) == (None,) * 3
    assert "n/a" in format_score(nothing)

    no_strikes = score_strikes(results(), labels(("Red", 1.0, LANDED)))
    assert (no_strikes.thrown.precision, no_strikes.thrown.recall) == (None, 0)
    assert no_strikes.thrown.f1 == 0
    assert len(no_strikes.misses) == 1

    no_labels = score_strikes(results(("Red", 1.0, LANDED)), labels())
    assert (no_labels.thrown.precision, no_labels.thrown.recall) == (0, None)
    assert len(no_labels.false_alarms) == 1


def test_labels_outside_the_processed_window_are_left_out():
    score = score_strikes(
        results(("Red", 12.0, LANDED), start=10, end=19.9996),
        labels(("Red", 5.0, LANDED), ("Red", 12.0, LANDED), ("Red", 20.0, LANDED)),
    )
    assert (score.thrown.correct, score.thrown.labelled) == (1, 2)


def test_labels_of_another_video_are_refused():
    with pytest.raises(ValueError, match=r"other\.mp4"):
        score_strikes(results(), labels(video="other.mp4"))


def test_score_command_lists_every_error_with_its_time(tmp_path, capsys):
    save_results(tmp_path / "strikes.json", results(("Red", 61.5, MISSED), end=90))
    save_labels(tmp_path / "clip.labels.json", labels(("Blue", 75.25, LANDED)))
    code = main(["score", str(tmp_path / "strikes.json"), str(tmp_path / "clip.labels.json")])
    output = capsys.readouterr().out
    assert code == 0
    assert "Misses  1\n1:15.25 Blue punch head landed" in output
    assert "False Alarms  1\n1:01.50 Red punch head missed" in output
