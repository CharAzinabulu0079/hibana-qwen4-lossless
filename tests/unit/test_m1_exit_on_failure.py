"""batch13a M1: HIBANA_EXIT_ON_FAILURE config parsing (EngineConfig.from_env).
Mirrors upstream _flag semantics: only the literal string "1" enables the flag."""
from hibana.engine.config import EngineConfig


def test_exit_on_failure_true():
    assert EngineConfig.from_env({"HIBANA_EXIT_ON_FAILURE": "1"}).exit_on_failure is True


def test_exit_on_failure_default_false():
    assert EngineConfig.from_env({}).exit_on_failure is False


def test_exit_on_failure_non_one_is_false():
    # upstream _flag: default if unset else (value == "1") -- anything but "1" is False
    for v in ("0", "true", "yes", "on", "2"):
        assert EngineConfig.from_env({"HIBANA_EXIT_ON_FAILURE": v}).exit_on_failure is False, v
