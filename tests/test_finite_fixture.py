"""A fixture number must be finite. NaN and Infinity are refused."""

import pytest

from extract_regress.fixtures import Fixture


def _fixture(expected: dict) -> Fixture:
    return Fixture(name="amount", source_inline="hello", expected=expected)


def test_nan_and_infinity_are_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        _fixture({"total": float("nan")})
    with pytest.raises(ValueError, match="finite"):
        _fixture({"total": float("inf")})
    with pytest.raises(ValueError, match="finite"):
        _fixture({"rows": [{"amount": float("-inf")}]})


def test_a_normal_float_passes() -> None:
    fixture = _fixture({"total": 1.5, "count": 2, "ok": True})
    assert fixture.expected["total"] == 1.5
    assert fixture.expected["count"] == 2
