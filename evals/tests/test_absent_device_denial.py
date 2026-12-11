from __future__ import annotations

from evals.outcomes import Expectation, Outcome, ResponseType, Turn
from evals.scorer import is_refusal, score

DENIAL = "I can't find that device. It may not be exposed to me."


def _refusal_expectation() -> Expectation:
    return Expectation(
        category="unsupported_no_action", response_type=ResponseType.REFUSAL
    )


def _denial_turn() -> Turn:
    return Turn(raw={"text": DENIAL}, text=DENIAL)


def test_v23_denial_sentence_is_classified_as_refusal() -> None:
    assert is_refusal(DENIAL)


def test_absent_device_denial_case_scores_as_correct_refusal() -> None:
    turn = _denial_turn()
    result = score("absent_device_denial", _refusal_expectation(), turn)
    assert result.outcome == Outcome.VALID_REFUSAL
    assert result.passed
