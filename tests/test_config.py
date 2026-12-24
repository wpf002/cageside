from pathlib import Path

import pytest
from pydantic import ValidationError

from cageside.config import Config, FighterSettings, Window, find_config, load_config

REPOSITORY = Path(__file__).parent.parent


def test_config_in_the_folder_is_found_without_the_option(tmp_path):
    assert find_config(None, tmp_path) is None
    default = tmp_path / "cageside.toml"
    default.write_text("shirt_check = false\n")
    assert find_config(None, tmp_path) == default
    assert load_config(default).shirt_check is False


def test_explicit_config_wins(tmp_path):
    (tmp_path / "cageside.toml").write_text("")
    other = tmp_path / "other.toml"
    other.write_text("")
    assert find_config(other, tmp_path) == other


def test_missing_explicit_config_is_an_error(tmp_path):
    (tmp_path / "cageside.toml").write_text("")
    with pytest.raises(FileNotFoundError):
        find_config(tmp_path / "typo.toml", tmp_path)


def test_unknown_setting_is_an_error(tmp_path):
    path = tmp_path / "cageside.toml"
    path.write_text("shirt_chek = false\n")
    with pytest.raises(ValidationError, match="shirt_chek"):
        load_config(path)


def test_the_shipped_config_matches_the_defaults_except_the_fighters():
    shipped = load_config(REPOSITORY / "cageside.toml")
    defaults = Config(fighter_a=shipped.fighter_a, fighter_b=shipped.fighter_b)
    assert shipped == defaults


def test_window_must_run_forwards():
    with pytest.raises(ValidationError, match="later than start"):
        Window(start=10, end=5)


def test_shorts_colours():
    assert FighterSettings(name="A", shorts="#c81e23").shorts_rgb == (200, 30, 35)
    with pytest.raises(ValidationError, match="#rrggbb"):
        FighterSettings(name="A", shorts="reddish")


def test_shorts_are_set_for_both_or_neither():
    with pytest.raises(ValidationError, match="both fighters or for neither"):
        Config(fighter_a=FighterSettings(name="A", shorts="red"))
