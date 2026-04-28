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


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    assert score_transaction(_base_tx(amount_usd=1200)) >= 25


# --- device risk ---

def test_high_device_risk_adds_risk():
    low  = score_transaction(_base_tx(device_risk_score=10))
    high = score_transaction(_base_tx(device_risk_score=75))
    assert high > low


def test_very_high_device_risk_adds_more_than_medium():
    medium = score_transaction(_base_tx(device_risk_score=50))
    very_high = score_transaction(_base_tx(device_risk_score=75))
    assert very_high > medium


# --- international ---

def test_international_adds_risk():
    domestic = score_transaction(_base_tx(is_international=0))
    intl     = score_transaction(_base_tx(is_international=1))
    assert intl > domestic


# --- velocity ---

def test_high_velocity_adds_risk():
    low_vel  = score_transaction(_base_tx(velocity_24h=1))
    high_vel = score_transaction(_base_tx(velocity_24h=6))
    assert high_vel > low_vel


def test_very_high_velocity_adds_more_than_medium():
    mid_vel  = score_transaction(_base_tx(velocity_24h=4))
    high_vel = score_transaction(_base_tx(velocity_24h=6))
    assert high_vel > mid_vel


# --- prior chargebacks ---

def test_one_prior_chargeback_adds_risk():
    clean    = score_transaction(_base_tx(prior_chargebacks=0))
    one_cb   = score_transaction(_base_tx(prior_chargebacks=1))
    assert one_cb > clean


def test_multiple_prior_chargebacks_adds_more_risk():
    one_cb   = score_transaction(_base_tx(prior_chargebacks=1))
    two_cb   = score_transaction(_base_tx(prior_chargebacks=2))
    assert two_cb > one_cb


# --- combined high-risk profile ---

def test_combined_high_risk_profile_scores_high():
    tx = _base_tx(
        device_risk_score=80,
        is_international=1,
        amount_usd=1500,
        velocity_24h=7,
        failed_logins_24h=5,
        prior_chargebacks=2,
    )
    assert score_transaction(tx) >= 60


def test_clean_profile_scores_low():
    assert score_transaction(_base_tx()) < 30
