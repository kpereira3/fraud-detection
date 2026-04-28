import pandas as pd
import pytest
from features import build_model_frame


def _make_transactions(**overrides):
    row = {
        "transaction_id": 1,
        "account_id": 100,
        "amount_usd": 200.0,
        "failed_logins_24h": 0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def _make_accounts(**overrides):
    row = {
        "account_id": 100,
        "prior_chargebacks": 0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# merge behaviour
# ---------------------------------------------------------------------------

def test_build_model_frame_merges_account_columns():
    txns = _make_transactions()
    accts = _make_accounts(prior_chargebacks=2)
    df = build_model_frame(txns, accts)
    assert "prior_chargebacks" in df.columns
    assert df["prior_chargebacks"].iloc[0] == 2


def test_build_model_frame_unmatched_account_is_nan():
    txns = _make_transactions(account_id=999)
    accts = _make_accounts(account_id=100)
    df = build_model_frame(txns, accts)
    assert pd.isna(df["prior_chargebacks"].iloc[0])


# ---------------------------------------------------------------------------
# is_large_amount
# ---------------------------------------------------------------------------

def test_is_large_amount_below_threshold():
    df = build_model_frame(_make_transactions(amount_usd=999.99), _make_accounts())
    assert df["is_large_amount"].iloc[0] == 0

def test_is_large_amount_at_threshold():
    df = build_model_frame(_make_transactions(amount_usd=1000.0), _make_accounts())
    assert df["is_large_amount"].iloc[0] == 1

def test_is_large_amount_above_threshold():
    df = build_model_frame(_make_transactions(amount_usd=5000.0), _make_accounts())
    assert df["is_large_amount"].iloc[0] == 1


# ---------------------------------------------------------------------------
# login_pressure bucketing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("logins,expected", [
    (0, "none"),
    (1, "low"),
    (2, "low"),
    (3, "high"),
    (10, "high"),
])
def test_login_pressure_buckets(logins, expected):
    df = build_model_frame(
        _make_transactions(failed_logins_24h=logins),
        _make_accounts(),
    )
    assert str(df["login_pressure"].iloc[0]) == expected
