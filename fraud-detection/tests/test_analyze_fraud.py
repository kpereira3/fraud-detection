import pandas as pd
import pytest
from analyze_fraud import score_transactions, summarize_results


def _make_accounts(rows):
    return pd.DataFrame(rows)


def _make_transactions(rows):
    return pd.DataFrame(rows)


def _make_chargebacks(transaction_ids):
    return pd.DataFrame({"transaction_id": transaction_ids})


# ---------------------------------------------------------------------------
# score_transactions — output shape and columns
# ---------------------------------------------------------------------------

def test_score_transactions_returns_risk_score_column():
    txns = _make_transactions([{
        "transaction_id": 1, "account_id": 10,
        "amount_usd": 100, "device_risk_score": 10,
        "is_international": 0, "velocity_24h": 1,
        "failed_logins_24h": 0,
    }])
    accts = _make_accounts([{"account_id": 10, "prior_chargebacks": 0}])
    result = score_transactions(txns, accts)
    assert "risk_score" in result.columns

def test_score_transactions_returns_risk_label_column():
    txns = _make_transactions([{
        "transaction_id": 1, "account_id": 10,
        "amount_usd": 100, "device_risk_score": 10,
        "is_international": 0, "velocity_24h": 1,
        "failed_logins_24h": 0,
    }])
    accts = _make_accounts([{"account_id": 10, "prior_chargebacks": 0}])
    result = score_transactions(txns, accts)
    assert "risk_label" in result.columns

def test_score_transactions_row_count_matches_input():
    txns = _make_transactions([
        {"transaction_id": 1, "account_id": 10, "amount_usd": 100,
         "device_risk_score": 10, "is_international": 0,
         "velocity_24h": 1, "failed_logins_24h": 0},
        {"transaction_id": 2, "account_id": 10, "amount_usd": 200,
         "device_risk_score": 20, "is_international": 0,
         "velocity_24h": 1, "failed_logins_24h": 0},
    ])
    accts = _make_accounts([{"account_id": 10, "prior_chargebacks": 0}])
    result = score_transactions(txns, accts)
    assert len(result) == 2


# ---------------------------------------------------------------------------
# score_transactions — known risk profiles from the actual dataset
# ---------------------------------------------------------------------------

def test_high_risk_transaction_scores_high():
    # tx 50003: device=81, international, amount=1250, velocity=6, failed_logins=5
    txns = _make_transactions([{
        "transaction_id": 50003, "account_id": 1003,
        "amount_usd": 1250.0, "device_risk_score": 81,
        "is_international": 1, "velocity_24h": 6,
        "failed_logins_24h": 5,
    }])
    accts = _make_accounts([{"account_id": 1003, "prior_chargebacks": 0}])
    result = score_transactions(txns, accts)
    assert result["risk_label"].iloc[0] == "high"

def test_clean_transaction_scores_low():
    # tx 50001: device=8, domestic, amount=45.2, velocity=1, no logins, no chargebacks
    txns = _make_transactions([{
        "transaction_id": 50001, "account_id": 1001,
        "amount_usd": 45.2, "device_risk_score": 8,
        "is_international": 0, "velocity_24h": 1,
        "failed_logins_24h": 0,
    }])
    accts = _make_accounts([{"account_id": 1001, "prior_chargebacks": 0}])
    result = score_transactions(txns, accts)
    assert result["risk_label"].iloc[0] == "low"


# ---------------------------------------------------------------------------
# summarize_results — chargeback_rate metric
# ---------------------------------------------------------------------------

def _scored_df(rows):
    return pd.DataFrame(rows)


def test_chargeback_rate_all_fraud():
    scored = _scored_df([
        {"transaction_id": 1, "risk_label": "high", "amount_usd": 100},
        {"transaction_id": 2, "risk_label": "high", "amount_usd": 200},
    ])
    chargebacks = _make_chargebacks([1, 2])
    summary = summarize_results(scored, chargebacks)
    row = summary[summary["risk_label"] == "high"].iloc[0]
    assert row["chargeback_rate"] == 1.0

def test_chargeback_rate_no_fraud():
    scored = _scored_df([
        {"transaction_id": 1, "risk_label": "low", "amount_usd": 50},
        {"transaction_id": 2, "risk_label": "low", "amount_usd": 60},
    ])
    chargebacks = _make_chargebacks([])
    summary = summarize_results(scored, chargebacks)
    row = summary[summary["risk_label"] == "low"].iloc[0]
    assert row["chargeback_rate"] == 0.0

def test_chargeback_rate_partial():
    scored = _scored_df([
        {"transaction_id": 1, "risk_label": "high", "amount_usd": 100},
        {"transaction_id": 2, "risk_label": "high", "amount_usd": 200},
        {"transaction_id": 3, "risk_label": "high", "amount_usd": 300},
        {"transaction_id": 4, "risk_label": "high", "amount_usd": 400},
    ])
    chargebacks = _make_chargebacks([1, 2])
    summary = summarize_results(scored, chargebacks)
    row = summary[summary["risk_label"] == "high"].iloc[0]
    assert row["chargeback_rate"] == pytest.approx(0.5)

def test_chargeback_rate_across_labels():
    scored = _scored_df([
        {"transaction_id": 1, "risk_label": "high",   "amount_usd": 500},
        {"transaction_id": 2, "risk_label": "medium",  "amount_usd": 200},
        {"transaction_id": 3, "risk_label": "medium",  "amount_usd": 150},
        {"transaction_id": 4, "risk_label": "low",    "amount_usd": 50},
    ])
    chargebacks = _make_chargebacks([1, 2])
    summary = summarize_results(scored, chargebacks)

    high   = summary[summary["risk_label"] == "high"].iloc[0]
    medium = summary[summary["risk_label"] == "medium"].iloc[0]
    low    = summary[summary["risk_label"] == "low"].iloc[0]

    assert high["chargeback_rate"]   == pytest.approx(1.0)
    assert medium["chargeback_rate"] == pytest.approx(0.5)
    assert low["chargeback_rate"]    == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# summarize_results — aggregation correctness
# ---------------------------------------------------------------------------

def test_summary_transaction_count_per_label():
    scored = _scored_df([
        {"transaction_id": 1, "risk_label": "high",  "amount_usd": 100},
        {"transaction_id": 2, "risk_label": "high",  "amount_usd": 200},
        {"transaction_id": 3, "risk_label": "low",   "amount_usd": 50},
    ])
    chargebacks = _make_chargebacks([])
    summary = summarize_results(scored, chargebacks)
    assert summary[summary["risk_label"] == "high"]["transactions"].iloc[0] == 2
    assert summary[summary["risk_label"] == "low"]["transactions"].iloc[0] == 1

def test_summary_total_and_avg_amount():
    scored = _scored_df([
        {"transaction_id": 1, "risk_label": "high", "amount_usd": 100},
        {"transaction_id": 2, "risk_label": "high", "amount_usd": 300},
    ])
    chargebacks = _make_chargebacks([])
    summary = summarize_results(scored, chargebacks)
    row = summary[summary["risk_label"] == "high"].iloc[0]
    assert row["total_amount_usd"] == pytest.approx(400.0)
    assert row["avg_amount_usd"]   == pytest.approx(200.0)
