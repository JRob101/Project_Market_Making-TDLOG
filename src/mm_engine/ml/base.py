"""Interface commune des modèles prédictifs du moteur de market making."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class NotFittedError(RuntimeError):
    """Levée quand on utilise un modèle avant de l'avoir entraîné."""


def as_2d(X) -> np.ndarray:
    """Convertit X (scalaire, liste, Series, DataFrame, ndarray) en matrice (n, p) float64."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"X doit être de dimension 1 ou 2, reçu {arr.ndim}.")
    return arr


def as_1d(y) -> np.ndarray:
    """Convertit y en vecteur (n,) float64."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    return arr


class BasePredictor(ABC):
    """
    Modèle supervisé : features de microstructure (X) -> dérive de prix future (y).

    Les sous-classes implémentent `_fit` et `_predict` ; la validation des entrées,
    le plafonnement des valeurs extrêmes, le contrôle "modèle entraîné" et les
    métriques sont gérés ici.

    clip_quantile : si renseigné (ex. 0.005), chaque feature est plafonnée entre
    ses quantiles q et 1 - q calculés sur les données d'entraînement. Les mêmes
    bornes sont appliquées en prédiction. Utile pour l'OFI, où quelques
    balayages géants (> 100 BTC) suffisent à fausser une régression.
    """

    #: Noms des colonnes de features attendues (utile avec des DataFrames).
    feature_names: Sequence[str] | None = None

    def __init__(self, clip_quantile: float | None = None) -> None:
        if clip_quantile is not None and not 0 < clip_quantile < 0.5:
            raise ValueError("clip_quantile doit être dans (0, 0.5).")
        self.clip_quantile = clip_quantile
        self.feature_bounds_: tuple[np.ndarray, np.ndarray] | None = None
        self._is_fitted = False
        self.n_features_: int | None = None

    # ------------------------------------------------------------------ API
    def fit(self, X, y) -> "BasePredictor":
        X2, y1 = as_2d(X), as_1d(y)
        if len(X2) != len(y1):
            raise ValueError(f"X et y n'ont pas la même longueur ({len(X2)} != {len(y1)}).")
        if len(y1) == 0:
            raise ValueError("Impossible d'entraîner sur un jeu de données vide.")
        if not (np.isfinite(X2).all() and np.isfinite(y1).all()):
            raise ValueError("X ou y contient des NaN / infinis.")
        self.n_features_ = X2.shape[1]
        if self.clip_quantile is not None:
            q = self.clip_quantile
            self.feature_bounds_ = (np.quantile(X2, q, axis=0), np.quantile(X2, 1 - q, axis=0))
        else:
            self.feature_bounds_ = None
        self._fit(self._clip(X2), y1)
        self._is_fitted = True
        return self

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        X2 = as_2d(X)
        if X2.shape[1] != self.n_features_:
            raise ValueError(
                f"{self.n_features_} feature(s) attendue(s), {X2.shape[1]} reçue(s)."
            )
        return self._predict(self._clip(X2))

    def _clip(self, X: np.ndarray) -> np.ndarray:
        if self.feature_bounds_ is None:
            return X
        lo, hi = self.feature_bounds_
        return np.clip(X, lo, hi)

    def predict_one(self, *features: float) -> float:
        """Prédiction pour un seul tick, ex. `model.predict_one(ofi)`."""
        return float(self.predict(np.asarray(features, dtype=np.float64).reshape(1, -1))[0])

    def fair_price(self, mid_price: float, *features: float) -> float:
        """Prix "juste" anticipé = mid actuel + dérive prédite."""
        return mid_price + self.predict_one(*features)

    def score(self, X, y) -> float:
        """Coefficient de détermination R² (1 = parfait, 0 = pas mieux que la moyenne)."""
        return r2_score(as_1d(y), self.predict(X))

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    # ------------------------------------------------------------ à définir
    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None: ...

    @abstractmethod
    def _predict(self, X: np.ndarray) -> np.ndarray: ...

    # -------------------------------------------------------------- interne
    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise NotFittedError(f"{type(self).__name__} n'est pas encore entraîné (appeler fit).")


# ---------------------------------------------------------------- métriques
def r2_score(y_true, y_pred) -> float:
    y_true, y_pred = as_1d(y_true), as_1d(y_pred)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def directional_accuracy(y_true, y_pred) -> float:
    """
    Part des ticks où le signe de la dérive est correctement prédit.
    Les ticks où le prix ne bouge pas (y_true == 0) sont ignorés.
    """
    y_true, y_pred = as_1d(y_true), as_1d(y_pred)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.sign(y_true[mask]) == np.sign(y_pred[mask])))
