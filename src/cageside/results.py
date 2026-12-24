"""The strikes.json file: what the tool found, and the totals drawn from it."""

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, computed_field

from cageside.cagemap import CageSummary
from cageside.labels import Label
from cageside.strikes import Outcome, Strike


class Totals(BaseModel):
    """Also the shape of one fighter's entry in a hand-typed official stats file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thrown: int = Field(ge=0)
    landed: int = Field(ge=0)


class Results(BaseModel):
    model_config = ConfigDict(frozen=True)

    video: str
    start: float
    end: float
    fighters: tuple[str, str]
    lost_share: dict[str, float]
    strikes: list[Strike]
    cage: dict[str, CageSummary] | None = None

    @computed_field
    @property
    def totals(self) -> dict[str, Totals]:
        return {name: count(self.strikes, name) for name in self.fighters}


def count(strikes: Sequence[Strike | Label], fighter: str) -> Totals:
    own = [strike for strike in strikes if strike.fighter == fighter]
    landed = sum(strike.outcome is Outcome.LANDED for strike in own)
    return Totals(thrown=len(own), landed=landed)


def save_results(path: Path, results: Results) -> None:
    text = json.dumps(results.model_dump(mode="json"), indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def load_results(path: Path) -> Results:
    return Results.model_validate_json(path.read_text(encoding="utf-8"))
