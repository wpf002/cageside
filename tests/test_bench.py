import json

import pytest
from pydantic import ValidationError

from cageside.bench import compare, format_comparison, load_official
from cageside.results import Results, load_results, save_results
from cageside.strikes import Kind, Outcome, Side, Strike, Target


def strike(fighter: str, outcome: Outcome) -> Strike:
    return Strike(fighter, 1.5, Kind.PUNCH, Side.LEFT, outcome, Target.HEAD)


RESULTS = Results(
    video="clip.mp4",
    start=0,
    end=60,
    fighters=("Red", "Blue"),
    lost_share={"Red": 0.0, "Blue": 0.1},
    strikes=[
        strike("Red", Outcome.LANDED),
        strike("Red", Outcome.BLOCKED),
        strike("Red", Outcome.MISSED),
        strike("Blue", Outcome.LANDED),
    ],
)


def write_official(path, stats):
    path.write_text(json.dumps(stats))
    return load_official(path)


def test_errors_are_signed_percentages(tmp_path):
    official = write_official(
        tmp_path / "official.json",
        {"Red": {"thrown": 4, "landed": 1}, "Blue": {"thrown": 0, "landed": 0}},
    )
    rows = compare(RESULTS, official)
    errors = {(row.fighter, row.measure): row.percent_error for row in rows}
    assert errors == {
        ("Red", "thrown"): -25,
        ("Red", "landed"): 0,
        ("Blue", "thrown"): None,
        ("Blue", "landed"): None,
    }
    table = format_comparison(rows)
    assert "-25%" in table
    assert "n/a" in table


def test_mistyped_names_and_stats_are_errors(tmp_path):
    entry = {"thrown": 1, "landed": 1}
    official = write_official(tmp_path / "names.json", {"Red": entry, "Bleu": entry})
    with pytest.raises(ValueError, match="Bleu"):
        compare(RESULTS, official)
    with pytest.raises(ValidationError):
        write_official(tmp_path / "stats.json", {"Red": {"thrown": -1, "landed": 0}})


def test_results_survive_saving(tmp_path):
    path = tmp_path / "strikes.json"
    save_results(path, RESULTS)
    assert load_results(path) == RESULTS
    assert json.loads(path.read_text())["totals"]["Red"] == {"thrown": 3, "landed": 1}
