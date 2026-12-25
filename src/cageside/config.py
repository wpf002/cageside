"""Settings, read from cageside.toml and checked before any work starts."""

import re
import tomllib
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONFIG_FILE_NAME = "cageside.toml"

NAMED_COLOURS: dict[str, tuple[int, int, int]] = {
    "black": (25, 25, 25),
    "white": (235, 235, 235),
    "grey": (128, 128, 128),
    "red": (200, 30, 35),
    "blue": (30, 70, 190),
    "green": (30, 140, 60),
    "yellow": (235, 205, 40),
    "orange": (235, 120, 30),
    "purple": (110, 50, 150),
    "pink": (235, 110, 160),
    "gold": (200, 160, 60),
}
HEX_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PoseSettings(Settings):
    """Everything that changes what the pose pass produces."""

    model: str = "yolo11m-pose.pt"
    image_size: int = Field(default=960, ge=64, le=4096)
    confidence: float = Field(default=0.25, gt=0, lt=1)
    tracker: str = "bytetrack.yaml"
    device: str | None = None


class Window(Settings):
    """The part of the video to process, in seconds."""

    start: float = Field(default=0.0, ge=0)
    end: float | None = None

    @model_validator(mode="after")
    def end_follows_start(self) -> Self:
        if self.end is not None and self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be later than start ({self.start})")
        return self


class FighterSettings(Settings):
    name: str = Field(min_length=1)
    shorts: str | None = None

    @field_validator("shorts")
    @classmethod
    def shorts_is_a_colour(cls, value: str | None) -> str | None:
        if value is None or value in NAMED_COLOURS or HEX_COLOUR.fullmatch(value):
            return value
        raise ValueError(f"use #rrggbb or one of: {', '.join(NAMED_COLOURS)}")

    @property
    def shorts_rgb(self) -> tuple[int, int, int] | None:
        if self.shorts is None:
            return None
        if self.shorts in NAMED_COLOURS:
            return NAMED_COLOURS[self.shorts]
        red, green, blue = bytes.fromhex(self.shorts[1:])
        return red, green, blue


class StrikeSettings(Settings):
    """Lengths are in torso lengths, speeds in torso lengths per second."""

    boxing: bool = False
    punch_min_speed: float = Field(default=4.0, gt=0)
    punch_min_travel: float = Field(default=0.5, gt=0)
    kick_min_speed: float = Field(default=3.0, gt=0)
    kick_min_travel: float = Field(default=0.6, gt=0)
    kick_min_lift: float = Field(default=0.25, ge=0)
    max_miss_distance: float = Field(default=1.0, gt=0)
    contact_margin: float = Field(default=0.08, ge=0)


Point = tuple[float, float]


class CageSettings(Settings):
    """Four floor points, in the picture (pixels) and on the floor (metres from the centre)."""

    image_points: tuple[Point, Point, Point, Point]
    floor_points: tuple[Point, Point, Point, Point]
    radius: float = Field(default=4.57, gt=0)


class Config(Settings):
    shirt_check: bool = True
    window: Window = Window()
    pose: PoseSettings = PoseSettings()
    fighter_a: FighterSettings = FighterSettings(name="Fighter A")
    fighter_b: FighterSettings = FighterSettings(name="Fighter B")
    strikes: StrikeSettings = StrikeSettings()
    cage: CageSettings | None = None

    @model_validator(mode="after")
    def fighters_can_be_told_apart(self) -> Self:
        if self.fighter_a.name == self.fighter_b.name:
            raise ValueError("fighter_a and fighter_b need different names")
        if (self.fighter_a.shorts is None) != (self.fighter_b.shorts is None):
            raise ValueError("set shorts for both fighters or for neither")
        return self


def find_config(explicit: Path | None, folder: Path) -> Path | None:
    """Return the --config file if given, else cageside.toml in the folder if there is one."""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Config file not found: {explicit}")
        return explicit
    default = folder / CONFIG_FILE_NAME
    return default if default.is_file() else None


def load_config(path: Path | None) -> Config:
    if path is None:
        return Config()
    return Config.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
