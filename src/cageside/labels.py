"""Hand-made strike labels, saved beside the video as <video name>.labels.json."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from cageside.files import replacing
from cageside.strikes import Kind, Outcome, Strike, Target


class Label(BaseModel):
    """One strike marked by hand, at the moment of full reach."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fighter: str
    time: float = Field(ge=0)
    kind: Kind
    outcome: Outcome
    target: Target


class LabelFile(BaseModel):
    """Labels are kept in the order they were made, so undo still works after reopening."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    video: str
    fighters: tuple[str, str]
    labels: tuple[Label, ...] = ()


def labels_path(video: Path) -> Path:
    return video.with_name(f"{video.stem}.labels.json")


def load_labels(path: Path) -> LabelFile:
    return LabelFile.model_validate_json(path.read_text(encoding="utf-8"))


def save_labels(path: Path, labels: LabelFile) -> None:
    with replacing(path) as file:
        file.write((labels.model_dump_json(indent=2) + "\n").encode())


def open_labels(video: Path, fighters: tuple[str, str]) -> LabelFile:
    """Load the labels made earlier for this video, or start a new file."""
    path = labels_path(video)
    if not path.is_file():
        return LabelFile(video=video.name, fighters=fighters)
    saved = load_labels(path)
    if saved.video != video.name:
        raise ValueError(f"{path} belongs to {saved.video}, not {video.name}")
    if saved.fighters != fighters:
        raise ValueError(
            f"{path} was made for {' and '.join(saved.fighters)}, "
            f"but the config names {' and '.join(fighters)}"
        )
    return saved


def describe(strike: Label | Strike) -> str:
    return f"{clock(strike.time)} {strike.fighter} {strike.kind} {strike.target} {strike.outcome}"


def clock(seconds: float) -> str:
    """Format seconds as minutes:seconds.hundredths."""
    hundredths = round(seconds * 100)
    return f"{hundredths // 6000}:{hundredths // 100 % 60:02d}.{hundredths % 100:02d}"
