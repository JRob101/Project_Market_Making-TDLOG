"""Tests unitaires de la partie ML : Black-Scholes et régressions OFI -> ΔP."""

import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from mm_engine.ml import black_scholes as bs
from mm_engine.ml.base import NotFittedError, directional_accuracy, r2_score
from mm_engine.ml.regression import (
    LinearRegressionPredictor,
    RecursiveLeastSquares,
    chronological_split,
    train_ofi_model,
)

S, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2


# ============================================================ Black-Scholes
def test_bs_reference_prices():
    # Valeurs de référence classiques (Hull) pour S=K=100, T=1, r=5%, sigma=20%
    assert bs.price(S, K, T, R, SIGMA, "CALL") == pytest.approx(10.4506, abs=1e-4)
    assert bs.price(S, K, T, R, SIGMA, "PUT") == pytest.approx(5.5735, abs=1e-4)


def test_bs_put_call_parity():
    for strike in (80.0, 100.0, 120.0):
        c = bs.price(S, strike, T, R, SIGMA, "call")
        p = bs.price(S, strike, T, R, SIGMA, "p")
        assert c - p == pytest.approx(S - strike * math.exp(-R * T), abs=1e-10)


def test_bs_greeks_match_finite_differences():
    h = 1e-4
    g = bs.greeks(S, K, T, R, SIGMA, "CALL")
    f = lambda **kw: bs.price(kw.get("S", S), K, kw.get("T", T), kw.get("r", R), kw.get("sigma", SIGMA), "CALL")
    assert g.delta == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), rel=1e-6)
    assert g.gamma == pytest.approx((f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, rel=1e-3)
    assert g.vega == pytest.approx((f(sigma=SIGMA + h) - f(sigma=SIGMA - h)) / (2 * h), rel=1e-6)
    assert g.rho == pytest.approx((f(r=R + h) - f(r=R - h)) / (2 * h), rel=1e-6)
    # theta = dérivée par rapport au temps calendaire = -dPrix/dT
    assert g.theta == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), rel=1e-6)


def test_bs_put_delta_and_bounds():
    d_call = bs.delta(S, K, T, R, SIGMA, "CALL")
    d_put = bs.delta(S, K, T, R, SIGMA, "PUT")
    assert 0 < d_call < 1 and -1 < d_put < 0
    assert d_call - d_put == pytest.approx(1.0)


def test_bs_at_expiry_is_intrinsic():
    assert bs.price(110, 100, 0.0, R, SIGMA, "CALL") == pytest.approx(10.0)
    assert bs.price(90, 100, 0.0, R, SIGMA, "CALL") == 0.0
    assert bs.price(90, 100, 0.0, R, SIGMA, "PUT") == pytest.approx(10.0)
    assert bs.delta(110, 100, 0.0, R, SIGMA, "CALL") == 1.0
    assert bs.delta(90, 100, 0.0, R, SIGMA, "PUT") == -1.0
    assert bs.gamma(110, 100, 0.0, R, SIGMA) == 0.0


@pytest.mark.parametrize("option_type", ["CALL", "PUT"])
@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8, 2.0])
@pytest.mark.parametrize("strike", [60.0, 100.0, 150.0])
def test_implied_volatility_round_trip(option_type, vol, strike):
    p = bs.price(S, strike, 0.5, R, vol, option_type)
    if p - bs.price(S, strike, 0.5, R, 0.0, option_type) < 1e-6:
        return  # valeur temps nulle : la vol n'est pas identifiable à partir du prix
    assert bs.implied_volatility(p, S, strike, 0.5, R, option_type) == pytest.approx(vol, abs=1e-6)


def test_implied_volatility_rejects_arbitrage():
    with pytest.raises(ValueError):
        bs.implied_volatility(150.0, S, K, T, R, "CALL")  # call > spot
    with pytest.raises(ValueError):
        bs.implied_volatility(1.0, S, 50.0, T, R, "CALL")  # sous la valeur intrinsèque


def test_bs_invalid_inputs():
    with pytest.raises(ValueError):
        bs.price(S, K, T, R, SIGMA, "STRADDLE")
    with pytest.raises(ValueError):
        bs.price(-1.0, K, T, R, SIGMA, "CALL")
    with pytest.raises(ValueError):
        bs.price(S, K, T, R, -0.1, "CALL")


def test_option_greeks_adapter():
    class FakeOption:  # même interface que core.instruments.Option
        strike, expiry, option_type, volatility, r = K, T, "CALL", SIGMA, R

    assert bs.option_greeks(FakeOption(), S).price == pytest.approx(10.4506, abs=1e-4)


# ============================================================== Régressions
def _synthetic(n=5_000, beta=(0.3,), intercept=0.01, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(beta)))
    y = intercept + X @ np.asarray(beta) + noise * rng.normal(size=n)
    return X, y


def test_ols_recovers_coefficients():
    X, y = _synthetic(beta=(0.3, -1.2))
    model = LinearRegressionPredictor().fit(X, y)
    np.testing.assert_allclose(model.coef_, [0.3, -1.2], atol=5e-3)
    assert model.intercept_ == pytest.approx(0.01, abs=5e-3)
    assert model.score(X, y) > 0.99


def test_ols_accepts_1d_feature_and_predict_one():
    X, y = _synthetic()
    model = LinearRegressionPredictor().fit(X[:, 0], y)
    assert model.predict_one(2.0) == pytest.approx(model.intercept_ + 2.0 * model.coef_[0])
    assert model.fair_price(100.0, 2.0) == pytest.approx(100.0 + model.predict_one(2.0))


def test_ridge_shrinks_coefficients():
    X, y = _synthetic(n=200, beta=(0.5,))
    ols = LinearRegressionPredictor().fit(X, y)
    ridge = LinearRegressionPredictor(alpha=1_000.0).fit(X, y)
    assert abs(ridge.coef_[0]) < abs(ols.coef_[0])


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        LinearRegressionPredictor().predict([[1.0]])


def test_fit_rejects_bad_input():
    model = LinearRegressionPredictor()
    with pytest.raises(ValueError):
        model.fit([[1.0], [2.0]], [1.0])
    with pytest.raises(ValueError):
        model.fit([[1.0], [np.nan]], [1.0, 2.0])
    model.fit([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        model.predict([[1.0]])  # mauvais nombre de features


def test_ols_serialization_round_trip():
    X, y = _synthetic()
    model = LinearRegressionPredictor(alpha=0.1).fit(X, y)
    restored = LinearRegressionPredictor.from_dict(model.to_dict())
    np.testing.assert_allclose(restored.predict(X), model.predict(X))


def test_clip_quantile_resists_outliers():
    X, y = _synthetic(n=5_000, beta=(0.3,), noise=0.05)
    X, y = X.copy(), y.copy()
    # Quelques "balayages" géants suivis d'un retour en arrière
    X[:10, 0], y[:10] = 500.0, -1.0
    raw = LinearRegressionPredictor().fit(X, y)
    clipped = LinearRegressionPredictor(clip_quantile=0.005).fit(X, y)
    assert raw.coef_[0] < 0  # les outliers inversent le signe
    assert clipped.coef_[0] == pytest.approx(0.3, abs=0.05)
    lo, hi = clipped.feature_bounds_
    assert clipped.predict_one(1e6) == pytest.approx(clipped.predict_one(float(hi[0])))
    restored = LinearRegressionPredictor.from_dict(clipped.to_dict())
    np.testing.assert_allclose(restored.predict(X), clipped.predict(X))


def test_clip_quantile_validation():
    with pytest.raises(ValueError):
        LinearRegressionPredictor(clip_quantile=0.6)


def test_rls_matches_ols_without_forgetting():
    X, y = _synthetic(n=2_000)
    ols = LinearRegressionPredictor().fit(X, y)
    rls = RecursiveLeastSquares(forgetting=1.0, initial_covariance=1e6).fit(X, y)
    np.testing.assert_allclose(rls.coef_, ols.coef_, atol=1e-4)
    assert rls.intercept_ == pytest.approx(ols.intercept_, abs=1e-4)


def test_rls_tracks_regime_change():
    X1, y1 = _synthetic(n=3_000, beta=(0.3,), seed=1)
    X2, y2 = _synthetic(n=3_000, beta=(-0.5,), seed=2)
    rls = RecursiveLeastSquares(forgetting=0.99)
    for x, y in zip(np.vstack([X1, X2]), np.concatenate([y1, y2])):
        rls.partial_fit(x, y)
    assert rls.coef_[0] == pytest.approx(-0.5, abs=0.05)
    assert rls.n_updates_ == 6_000


def test_chronological_split_keeps_order_and_gap():
    df = pd.DataFrame({"a": range(100)})
    train, test = chronological_split(df, train_ratio=0.8, gap=5)
    assert train["a"].max() == 79 and test["a"].min() == 85
    with pytest.raises(ValueError):
        chronological_split(df.head(3), train_ratio=0.5, gap=5)


def test_train_ofi_model_on_dataset_shape():
    # Même schéma de colonnes que process_trades_to_ml_dataset
    rng = np.random.default_rng(42)
    n = 2_000
    ofi = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "price": 60_000 + rng.normal(size=n).cumsum(),
            "ofi_signal": ofi,
            "qty": rng.exponential(size=n),
            "target_delta_p": 0.8 * ofi + 0.2 * rng.normal(size=n),
        },
        index=pd.date_range("2026-10-01", periods=n, freq="100ms"),
    )
    model, metrics = train_ofi_model(df)
    assert model.feature_names == ["ofi_signal"]
    assert metrics["r2_test"] > 0.9
    assert metrics["directional_accuracy_test"] > 0.9
    assert metrics["n_train"] == 1_600 and metrics["n_test"] == 395

    with pytest.raises(KeyError):
        train_ofi_model(df.drop(columns="ofi_signal"))


def test_metrics():
    assert r2_score([1, 2, 3], [1, 2, 3]) == 1.0
    assert r2_score([1, 2, 3], [2, 2, 2]) == pytest.approx(0.0)
    assert directional_accuracy([1, -1, 0, 2], [0.5, 0.5, 9, 1]) == pytest.approx(2 / 3)
