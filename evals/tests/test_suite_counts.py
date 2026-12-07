from __future__ import annotations

from evals.cases import select_cases


def test_smoke_suite_has_24_cases() -> None:
    assert len(select_cases(suite="smoke")) == 24


def test_promotion_suite_is_78_reviewed_plus_452_generated() -> None:
    promotion = select_cases(suite="promotion")
    generated = [case for case in promotion if "generated" in case.tags]
    reviewed = [case for case in promotion if "generated" not in case.tags]
    assert len(promotion) == 530
    assert len(reviewed) == 78
    assert len(generated) == 452
