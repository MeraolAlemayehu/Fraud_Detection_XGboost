"""Author: Meraol Alemayehu"""
from fastapi.testclient import TestClient

from api.main import app
from fraud.data import generate
from fraud.features import FEATURE_NAMES, build_features


def small():
    return generate(n_cards=50, n_normal=1000, n_attacks=10, days=30)


def test_no_future_leakage():
    df = small()
    full, _ = build_features(df)
    half, _ = build_features(df.iloc[:500])
    assert full.iloc[:500].equals(half)


def test_shape():
    X, _ = build_features(small())
    assert list(X.columns) == FEATURE_NAMES and X.notna().all().all()


def test_api():
    client = TestClient(app)
    tx = dict(card_id=1, timestamp=16_000_000, amount=40, category="grocery",
              channel="pos", lat=9.0, lon=38.7, device_id="d1_0",
              customer_age=30, account_age_days=500)
    res = client.post("/score", json=tx)
    assert res.status_code == 200
    assert 0 <= res.json()["fraud_probability"] <= 1
    assert client.post("/score", json={**tx, "amount": -1}).status_code == 422
