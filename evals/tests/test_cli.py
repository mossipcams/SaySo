
from __future__ import annotations

import pytest

from evals.cli import _parser, main


def test_cli_requires_explicit_endpoint_server() -> None:
    assert main(["run", "--suite", "smoke", "--adapter", "endpoint"]) == 2


def test_cli_rejects_in_memory_adapter() -> None:
    assert main(["run", "--suite", "smoke", "--adapter", "in_memory"]) == 2


def test_cli_accepts_compact_area_prompt_format() -> None:
    args = _parser().parse_args(
        [
            "run",
            "--suite",
            "promotion",
            "--adapter",
            "endpoint",
            "--server",
            "http://127.0.0.1:8080",
            "--prompt-format",
            "compact_area",
        ]
    )
    assert args.prompt_format == "compact_area"


def test_cli_rejects_unknown_prompt_format() -> None:
    with pytest.raises(SystemExit):
        _parser().parse_args(["run", "--suite", "promotion", "--prompt-format", "nope"])


def test_cli_requires_a_filter() -> None:
    assert main(["run", "--adapter", "endpoint", "--server", "http://127.0.0.1:8080"]) == 2
