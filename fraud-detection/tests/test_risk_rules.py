import pytest
from risk_rules import label_risk, score_transaction


def _base_tx(**overrides):
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 100,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# ---------------------------------------------------------------------------
# label_risk — exact boundary values
# ---------------------------------------------------------------------------

def test_label_risk_below_medium():
    assert label_risk(29) == "low"

def test_label_risk_medium_boundary():
    assert label_risk(30) == "medium"

def test_label_risk_below_high():
    assert label_risk(59) == "medium"

def test_label_risk_high_boundary():
    assert label_risk(60) == "high"

def test_label_risk_representative_values():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


# ---------------------------------------------------------------------------
# score_transaction — exact point contributions per signal
# ---------------------------------------------------------------------------

def test_clean_profile_scores_zero():
    assert score_transaction(_base_tx()) == 0


def test_device_risk_low_adds_nothing():
    assert score_transaction(_base_tx(device_risk_score=39)) == 0

def test_device_risk_medium_adds_10():
    assert score_transaction(_base_tx(device_risk_score=40)) == 10
    assert score_transaction(_base_tx(device_risk_score=69)) == 10

def test_device_risk_high_adds_25():
    assert score_transaction(_base_tx(device_risk_score=70)) == 25
    assert score_transaction(_base_tx(device_risk_score=95)) == 25


def test_international_adds_15():
    assert score_transaction(_base_tx(is_international=1)) == 15

def test_domestic_adds_nothing():
    assert score_transaction(_base_tx(is_international=0)) == 0


def test_amount_below_500_adds_nothing():
    assert score_transaction(_base_tx(amount_usd=499)) == 0

def test_amount_medium_adds_10():
    assert score_transaction(_base_tx(amount_usd=500)) == 10
    assert score_transaction(_base_tx(amount_usd=999)) == 10

def test_amount_large_adds_25():
    assert score_transaction(_base_tx(amount_usd=1000)) == 25
    assert score_transaction(_base_tx(amount_usd=5000)) == 25


def test_velocity_low_adds_nothing():
    assert score_transaction(_base_tx(velocity_24h=2)) == 0

def test_velocity_medium_adds_5():
    assert score_transaction(_base_tx(velocity_24h=3)) == 5
    assert score_transaction(_base_tx(velocity_24h=5)) == 5

def test_velocity_high_adds_20():
    assert score_transaction(_base_tx(velocity_24h=6)) == 20
    assert score_transaction(_base_tx(velocity_24h=10)) == 20


def test_failed_logins_none_adds_nothing():
    assert score_transaction(_base_tx(failed_logins_24h=1)) == 0

def test_failed_logins_medium_adds_10():
    assert score_transaction(_base_tx(failed_logins_24h=2)) == 10
    assert score_transaction(_base_tx(failed_logins_24h=4)) == 10

def test_failed_logins_high_adds_20():
    assert score_transaction(_base_tx(failed_logins_24h=5)) == 20
    assert score_transaction(_base_tx(failed_logins_24h=9)) == 20


def test_prior_chargebacks_none_adds_nothing():
    assert score_transaction(_base_tx(prior_chargebacks=0)) == 0

def test_prior_chargebacks_one_adds_5():
    assert score_transaction(_base_tx(prior_chargebacks=1)) == 5

def test_prior_chargebacks_two_adds_20():
    assert score_transaction(_base_tx(prior_chargebacks=2)) == 20
    assert score_transaction(_base_tx(prior_chargebacks=5)) == 20


# ---------------------------------------------------------------------------
# score_transaction — clamping
# ---------------------------------------------------------------------------

def test_score_clamped_at_100():
    tx = _base_tx(
        device_risk_score=90,
        is_international=1,
        amount_usd=1500,
        velocity_24h=8,
        failed_logins_24h=6,
        prior_chargebacks=3,
    )
    assert score_transaction(tx) == 100

def test_score_never_negative():
    assert score_transaction(_base_tx()) >= 0


# ---------------------------------------------------------------------------
# score_transaction — combined profiles
# ---------------------------------------------------------------------------

def test_worst_case_profile_is_high_risk():
    tx = _base_tx(
        device_risk_score=80,
        is_international=1,
        amount_usd=1500,
        velocity_24h=7,
        failed_logins_24h=5,
        prior_chargebacks=2,
    )
    assert label_risk(score_transaction(tx)) == "high"

def test_clean_profile_is_low_risk():
    assert label_risk(score_transaction(_base_tx())) == "low"
