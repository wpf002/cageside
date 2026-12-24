"""Scores detected strikes one by one against hand labels."""

from dataclasses import dataclass

import numpy as np

from cageside.bench import Comparison, compare, format_comparison
from cageside.labels import Label, LabelFile, clock, describe
from cageside.results import Results, count
from cageside.strikes import Outcome, Strike

MATCH_SECONDS = 0.25
# Saved times are rounded to milliseconds.
ROUNDING_SECONDS = 0.001


@dataclass(frozen=True)
class Accuracy:
    """Each measure is None when there is nothing to divide by."""

    correct: int
    detected: int
    labelled: int

    @property
    def precision(self) -> float | None:
        return self.correct / self.detected if self.detected else None

    @property
    def recall(self) -> float | None:
        return self.correct / self.labelled if self.labelled else None

    @property
    def f1(self) -> float | None:
        total = self.detected + self.labelled
        return 2 * self.correct / total if total else None


@dataclass(frozen=True)
class Score:
    pairs: list[tuple[Strike, Label]]
    false_alarms: list[Strike]
    misses: list[Label]
    totals: list[Comparison]

    @property
    def thrown(self) -> Accuracy:
        paired = len(self.pairs)
        return Accuracy(paired, paired + len(self.false_alarms), paired + len(self.misses))

    @property
    def landed(self) -> Accuracy:
        """A landed strike is correct when its pair was labelled as landed too."""
        strikes = [strike for strike, _ in self.pairs] + self.false_alarms
        labels = [label for _, label in self.pairs] + self.misses
        return Accuracy(
            sum(_landed(strike) and _landed(label) for strike, label in self.pairs),
            sum(map(_landed, strikes)),
            sum(map(_landed, labels)),
        )

    @property
    def landed_errors(self) -> list[tuple[Strike, Label]]:
        return [pair for pair in self.pairs if _landed(pair[0]) != _landed(pair[1])]

    @property
    def wrong_fighter(self) -> int:
        """Strikes credited to one fighter that were labelled as the other's.

        Each one is a false alarm and a miss at the same moment, and points to swapped identities.
        """
        names = {strike.fighter for strike in self.false_alarms}
        return sum(
            len(
                match_times(
                    [strike.time for strike in self.false_alarms if strike.fighter == name],
                    [label.time for label in self.misses if label.fighter != name],
                )
            )
            for name in names
        )


def score_strikes(results: Results, labels: LabelFile) -> Score:
    """Pair strikes with labels. Labels outside the processed part of the video are left out."""
    if results.video != labels.video:
        raise ValueError(f"Strikes are from {results.video}, labels from {labels.video}")
    start, end = results.start - ROUNDING_SECONDS, results.end + ROUNDING_SECONDS
    in_window = [label for label in labels.labels if start <= label.time <= end]
    totals = compare(results, {name: count(in_window, name) for name in labels.fighters})

    pairs, false_alarms, misses = [], [], []
    for name in results.fighters:
        strikes = sorted((s for s in results.strikes if s.fighter == name), key=lambda s: s.time)
        marked = sorted((label for label in in_window if label.fighter == name), key=_time)
        matched = match_times([s.time for s in strikes], [label.time for label in marked])
        pairs += [(strikes[i], marked[j]) for i, j in matched]
        used_strikes, used_labels = {i for i, _ in matched}, {j for _, j in matched}
        false_alarms += [s for i, s in enumerate(strikes) if i not in used_strikes]
        misses += [label for j, label in enumerate(marked) if j not in used_labels]
    return Score(
        pairs=sorted(pairs, key=lambda pair: pair[1].time),
        false_alarms=sorted(false_alarms, key=_time),
        misses=sorted(misses, key=_time),
        totals=totals,
    )


def match_times(detected: list[float], labelled: list[float]) -> list[tuple[int, int]]:
    """Pair two sorted lists of times, using each at most once.

    Finds the most pairs possible, then the smallest total time difference. Taking the nearest
    label for each strike in turn would lose pairs in fast combinations.
    """
    rows, columns = len(detected), len(labelled)
    best = np.zeros((rows + 1, columns + 1, 2))
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            best[i, j] = max(tuple(best[i - 1, j]), tuple(best[i, j - 1]))
            pairs, closeness = best[i - 1, j - 1]
            gap = abs(detected[i - 1] - labelled[j - 1])
            if gap <= MATCH_SECONDS + ROUNDING_SECONDS:
                best[i, j] = max(tuple(best[i, j]), (pairs + 1, closeness - gap))

    matched = []
    i, j = rows, columns
    while i and j:
        if (best[i, j] == best[i - 1, j]).all():
            i -= 1
        elif (best[i, j] == best[i, j - 1]).all():
            j -= 1
        else:
            i, j = i - 1, j - 1
            matched.append((i, j))
    return matched[::-1]


def format_score(score: Score) -> str:
    lines = ["Strikes  Precision  Recall    F1"]
    for name, accuracy in (("Thrown", score.thrown), ("Landed", score.landed)):
        lines.append(
            f"{name:<7}  {share(accuracy.precision):>9}  {share(accuracy.recall):>6}  "
            f"{share(accuracy.f1):>4}"
        )
    lines += ["", format_comparison(score.totals, "Labelled")]
    lines += ["", f"Misses  {len(score.misses)}", *map(describe, score.misses)]
    lines += ["", f"False Alarms  {len(score.false_alarms)}", *map(describe, score.false_alarms)]
    lines += ["", f"Landed Errors  {len(score.landed_errors)}"]
    lines += [
        f"{clock(label.time)} {label.fighter} {label.kind} labelled {label.outcome}, "
        f"counted {strike.outcome}"
        for strike, label in score.landed_errors
    ]
    return "\n".join(lines)


def share(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _landed(strike: Strike | Label) -> bool:
    return strike.outcome is Outcome.LANDED


def _time(strike: Strike | Label) -> float:
    return strike.time
