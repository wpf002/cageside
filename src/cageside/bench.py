"""Compares totals with typed-in official stats, or with hand labels.

Matching totals doesn't prove that individual strikes were right: misses and false alarms can
cancel out.
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from cageside.results import Results, Totals

OFFICIAL_STATS = TypeAdapter(dict[str, Totals])


@dataclass(frozen=True)
class Comparison:
    fighter: str
    measure: str
    counted: int
    expected: int

    @property
    def percent_error(self) -> float | None:
        """None when the expected total is zero, where a percentage has no meaning."""
        if self.expected == 0:
            return None
        return 100 * (self.counted - self.expected) / self.expected


def load_official(path: Path) -> dict[str, Totals]:
    return OFFICIAL_STATS.validate_json(path.read_text(encoding="utf-8"))


def compare(results: Results, expected: dict[str, Totals]) -> list[Comparison]:
    if set(expected) != set(results.fighters):
        raise ValueError(
            f"Fighter names differ. Counted: {sorted(results.fighters)}. "
            f"Expected: {sorted(expected)}."
        )
    return [
        Comparison(
            name, measure, getattr(results.totals[name], measure), getattr(expected[name], measure)
        )
        for name in results.fighters
        for measure in Totals.model_fields
    ]


def format_comparison(rows: list[Comparison], source: str = "Official") -> str:
    width = max(len(row.fighter) for row in rows)
    lines = [f"{'Fighter':<{width}}  Measure  Counted  {source:>8}   Error"]
    for row in rows:
        error = "n/a" if row.percent_error is None else f"{row.percent_error:+.0f}%"
        lines.append(
            f"{row.fighter:<{width}}  {row.measure:<7}  {row.counted:>7}  "
            f"{row.expected:>8}  {error:>6}"
        )
    return "\n".join(lines)
