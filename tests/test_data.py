"""Data quality tests: every malformed case from the brief must be rejected."""
import pytest

from nvda.data import canonical_sha256, check_bar, validate_bars

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0,
        "close": 123.0, "volume": 210000000}


def bar(**changes):
    return {**GOOD, **changes}


def test_good_bar_passes():
    assert check_bar(GOOD) is None


@pytest.mark.parametrize("bad, code", [
    (bar(close=None), "BAD_CLOSE"),                 # null close
    (bar(volume=-5), "BAD_VOLUME"),                 # negative volume
    (bar(volume=10.5), "BAD_VOLUME"),               # fractional volume
    (bar(high=118.0), "HIGH_BELOW_LOW"),            # high below low
    (bar(open=130.0), "OPEN_OUTSIDE_RANGE"),        # open above high
    (bar(close=100.0), "CLOSE_OUTSIDE_RANGE"),      # close below low
    (bar(low=-1.0), "NONPOSITIVE_LOW"),             # negative price
    (bar(open=float("nan")), "BAD_OPEN"),           # NaN
    (bar(date="06/03/2025"), "BAD_DATE"),           # not ISO
    (bar(close="123"), "BAD_CLOSE"),                # string instead of number
])
def test_malformed_bar_is_rejected(bad, code):
    assert check_bar(bad) == code


def test_zero_volume_is_allowed():
    assert check_bar(bar(volume=0)) is None


def test_validate_sorts_and_keeps_only_good_rows():
    bars = [bar(date="2025-03-07"), bar(date="2025-03-06"), bar(date="2025-03-10", close=None)]
    result = validate_bars(bars)
    assert list(result.frame["date"]) == ["2025-03-06", "2025-03-07"]
    assert result.issues == [{"date": "2025-03-10", "code": "BAD_CLOSE"}]


def test_identical_duplicate_date_is_collapsed():
    result = validate_bars([GOOD, dict(GOOD)])
    assert len(result.frame) == 1
    assert result.issues[0]["code"] == "DUPLICATE_DATE_IDENTICAL"


def test_conflicting_duplicate_date_is_rejected_entirely():
    result = validate_bars([GOOD, bar(close=121.0)])
    assert len(result.frame) == 0          # we do not guess which copy is right
    assert result.issues[0]["code"] == "DUPLICATE_DATE_CONFLICT"


def test_weekend_gap_is_not_an_issue():
    result = validate_bars([bar(date="2025-03-07"), bar(date="2025-03-10")])
    assert result.ok and len(result.frame) == 2


def test_canonical_hash_ignores_row_order_and_key_order():
    a = [bar(date="2025-03-06"), bar(date="2025-03-07")]
    b = [dict(reversed(list(x.items()))) for x in reversed(a)]
    assert canonical_sha256(a) == canonical_sha256(b)
    assert len(canonical_sha256(a)) == 64


def test_canonical_hash_is_none_when_not_serializable():
    assert canonical_sha256([bar(close=float("nan"))]) is None
