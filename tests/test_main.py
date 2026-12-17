"""Tests for the command-line entry point."""

import pytest

from data.scenarios.library import list_scenario_ids
from main import build_parser, main


def test_scenarios_command_lists_every_scenario(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["scenarios"]) == 0
    out = capsys.readouterr().out
    for scenario_id in list_scenario_ids():
        assert scenario_id in out


def test_config_command_shows_model(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config"]) == 0
    assert "Ollama model" in capsys.readouterr().out


def test_unknown_scenario_returns_error_code(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["diagnose", "does_not_exist"]) == 2
    err = capsys.readouterr().err
    assert "Unknown scenario" in err and "camera_occlusion" in err


def test_missing_command_is_rejected() -> None:
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_diagnose_arguments_are_parsed() -> None:
    args = build_parser().parse_args(
        ["diagnose", "lidar_outlier", "why", "is", "it", "odd", "--llm", "--output", "x.md"]
    )
    assert args.scenario == "lidar_outlier"
    assert args.question == ["why", "is", "it", "odd"]
    assert args.llm is True and args.output == "x.md"