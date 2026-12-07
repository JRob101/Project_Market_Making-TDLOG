"""
Modèle de Black-Scholes pour options européennes (sans dividende).

Notations : S = spot, K = strike, T = maturité en années, r = taux sans risque
continu, sigma = volatilité annualisée. `option_type` accepte "CALL"/"PUT"
(ou "C"/"P", casse indifférente).

Toutes les fonctions sont scalaires et ne dépendent que de la bibliothèque
standard (pas de scipy requis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CALL = "CALL"
PUT = "PUT"

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


# ------------------------------------------------------------------ outils
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _normalize_type(option_type: str) -> str:
    t = option_type.strip().upper()
    if t in ("CALL", "C"):
        return CALL
    if t in ("PUT", "P"):
        return PUT
    raise ValueError(f"Type d'option inconnu : {option_type!r} (attendu CALL ou PUT).")


def _validate(S: float, K: float, sigma: float) -> None:
    if S <= 0 or K <= 0:
        raise ValueError(f"Spot et strike doivent être > 0 (S={S}, K={K}).")
    if sigma < 0:
        raise ValueError(f"La volatilité doit être >= 0 (sigma={sigma}).")


def _is_degenerate(T: float, sigma: float) -> bool:
    """Échéance atteinte ou volatilité nulle : l'option vaut son payoff (actualisé)."""
    return T <= 0 or sigma == 0


def d1_d2(S: float, K: float, T: float, r: float, sigma: float) -> tuple[float, float]:
    _validate(S, K, sigma)
    if _is_degenerate(T, sigma):
        raise ValueError("d1/d2 non définis pour T <= 0 ou sigma = 0.")
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


# ------------------------------------------------------------------- prix
def price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    t = _normalize_type(option_type)
    _validate(S, K, sigma)
    if _is_degenerate(T, sigma):
        # Valeur du forward actualisé contre le strike (= payoff si T <= 0)
        disc_K = K * math.exp(-r * max(T, 0.0))
        return max(S - disc_K, 0.0) if t == CALL else max(disc_K - S, 0.0)
    d1, d2 = d1_d2(S, K, T, r, sigma)
    disc = math.exp(-r * T)
    if t == CALL:
        return S * norm_cdf(d1) - K * disc * norm_cdf(d2)
    return K * disc * norm_cdf(-d2) - S * norm_cdf(-d1)


# ----------------------------------------------------------------- grecs
def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    t = _normalize_type(option_type)
    _validate(S, K, sigma)
    if _is_degenerate(T, sigma):
        disc_K = K * math.exp(-r * max(T, 0.0))
        if t == CALL:
            return 1.0 if S > disc_K else 0.0
        return -1.0 if S < disc_K else 0.0
    d1, _ = d1_d2(S, K, T, r, sigma)
    return norm_cdf(d1) if t == CALL else norm_cdf(d1) - 1.0


def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    _validate(S, K, sigma)
    if _is_degenerate(T, sigma):
        return 0.0
    d1, _ = d1_d2(S, K, T, r, sigma)
    return norm_pdf(d1) / (S * sigma * math.sqrt(T))


def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Sensibilité du prix à une variation de 1 (= 100 points de vol) de sigma."""
    _validate(S, K, sigma)
    if _is_degenerate(T, sigma):
        return 0.0
    d1, _ = d1_d2(S, K, T, r, sigma)
    return S * norm_pdf(d1) * math.sqrt(T)


def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """Dérivée du prix par rapport au temps calendaire, par an (diviser par 365 pour un jour)."""
    t = _normalize_type(option_type)
    _validate(S, K, sigma)
    if _is_degenerate(T, sigma):
        return 0.0
    d1, d2 = d1_d2(S, K, T, r, sigma)
    disc = math.exp(-r * T)
    decay = -S * norm_pdf(d1) * sigma / (2.0 * math.sqrt(T))
    if t == CALL:
        return decay - r * K * disc * norm_cdf(d2)
    return decay + r * K * disc * norm_cdf(-d2)


def rho(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    t = _normalize_type(option_type)
    _validate(S, K, sigma)
    if T <= 0:
        return 0.0
    if sigma == 0:
        disc_K = K * math.exp(-r * T)
        in_the_money = S > disc_K if t == CALL else S < disc_K
        if not in_the_money:
            return 0.0
        return T * disc_K if t == CALL else -T * disc_K
    _, d2 = d1_d2(S, K, T, r, sigma)
    disc = math.exp(-r * T)
    if t == CALL:
        return K * T * disc * norm_cdf(d2)
    return -K * T * disc * norm_cdf(-d2)


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> Greeks:
    return Greeks(
        price=price(S, K, T, r, sigma, option_type),
        delta=delta(S, K, T, r, sigma, option_type),
        gamma=gamma(S, K, T, r, sigma),
        vega=vega(S, K, T, r, sigma),
        theta=theta(S, K, T, r, sigma, option_type),
        rho=rho(S, K, T, r, sigma, option_type),
    )


# --------------------------------------------------------- vol implicite
def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    *,
    tol: float = 1e-8,
    max_iter: int = 100,
    sigma_max: float = 5.0,
) -> float:
    """
    Volatilité implicite par Newton-Raphson, avec repli sur la dichotomie
    quand Newton sort de l'intervalle [0, sigma_max] ou que la vega est trop faible.
    """
    t = _normalize_type(option_type)
    _validate(S, K, 0.0)
    if T <= 0:
        raise ValueError("Vol implicite non définie à l'échéance (T <= 0).")

    lower = price(S, K, T, r, 0.0, t)          # borne d'arbitrage basse
    upper = S if t == CALL else K * math.exp(-r * T)  # borne d'arbitrage haute
    if not (lower - tol <= market_price <= upper + tol):
        raise ValueError(
            f"Prix {market_price} hors des bornes d'arbitrage [{lower:.6g}, {upper:.6g}]."
        )
    if market_price <= lower + tol:
        return 0.0

    lo, hi = 0.0, sigma_max
    if price(S, K, T, r, hi, t) < market_price:
        raise ValueError(f"Vol implicite supérieure à sigma_max={sigma_max}.")

    sigma = 0.2  # point de départ standard
    for _ in range(max_iter):
        diff = price(S, K, T, r, sigma, t) - market_price
        if abs(diff) < tol:
            return sigma
        # Resserre l'intervalle de dichotomie (le prix est croissant en sigma)
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        v = vega(S, K, T, r, sigma)
        candidate = sigma - diff / v if v > 1e-12 else -1.0
        sigma = candidate if lo < candidate < hi else 0.5 * (lo + hi)
    return sigma


# ------------------------------------------------- adaptateur instruments
def option_greeks(option, spot: float) -> Greeks:
    """
    Grecs d'un objet type `core.instruments.Option` (attributs strike, expiry,
    option_type, volatility, r) pour un spot donné.
    """
    return greeks(spot, option.strike, option.expiry, option.r, option.volatility, option.option_type)
