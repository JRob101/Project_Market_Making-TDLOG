"""
Régressions linéaires : signal de flux d'ordres (OFI) -> dérive de prix future (ΔP).

- `LinearRegressionPredictor` : moindres carrés ordinaires (+ ridge optionnel),
  entraînée hors ligne sur le dataset produit par `process_trades_to_ml_dataset`.
- `RecursiveLeastSquares` : même modèle mis à jour tick par tick avec un facteur
  d'oubli, pour suivre la dérive du coefficient en conditions réelles.
- `train_ofi_model` : découpage chronologique + entraînement + métriques.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from mm_engine.ml.base import BasePredictor, as_1d, as_2d, directional_accuracy, r2_score


class LinearRegressionPredictor(BasePredictor):
    """
    y = intercept + X @ coef, estimé par moindres carrés.

    alpha > 0 ajoute une pénalité ridge sur `coef` (jamais sur l'intercept),
    utile quand plusieurs features sont corrélées.

    clip_quantile : plafonnement des features extrêmes (voir BasePredictor).
    """

    def __init__(
        self, fit_intercept: bool = True, alpha: float = 0.0, clip_quantile: float | None = None
    ) -> None:
        super().__init__(clip_quantile=clip_quantile)
        if alpha < 0:
            raise ValueError("alpha doit être >= 0.")
        self.fit_intercept = fit_intercept
        self.alpha = alpha
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.fit_intercept:
            x_mean, y_mean = X.mean(axis=0), y.mean()
            Xc, yc = X - x_mean, y - y_mean
        else:
            x_mean, y_mean = np.zeros(X.shape[1]), 0.0
            Xc, yc = X, y

        if self.alpha > 0:
            # Ridge = moindres carrés sur le système augmenté [X ; sqrt(alpha) I]
            p = X.shape[1]
            Xc = np.vstack([Xc, np.sqrt(self.alpha) * np.eye(p)])
            yc = np.concatenate([yc, np.zeros(p)])

        coef, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
        self.coef_ = coef
        self.intercept_ = float(y_mean - x_mean @ coef)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef_ + self.intercept_

    # --------------------------------------------------------- persistance
    def to_dict(self) -> dict:
        self._check_is_fitted()
        return {
            "type": type(self).__name__,
            "fit_intercept": self.fit_intercept,
            "alpha": self.alpha,
            "coef": self.coef_.tolist(),
            "intercept": self.intercept_,
            "feature_names": list(self.feature_names) if self.feature_names else None,
            "clip_quantile": self.clip_quantile,
            "feature_bounds": (
                [b.tolist() for b in self.feature_bounds_] if self.feature_bounds_ is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LinearRegressionPredictor":
        model = cls(
            fit_intercept=data["fit_intercept"],
            alpha=data["alpha"],
            clip_quantile=data.get("clip_quantile"),
        )
        model.coef_ = np.asarray(data["coef"], dtype=np.float64)
        model.intercept_ = float(data["intercept"])
        bounds = data.get("feature_bounds")
        if bounds is not None:
            model.feature_bounds_ = tuple(np.asarray(b, dtype=np.float64) for b in bounds)
        model.n_features_ = len(model.coef_)
        model.feature_names = data.get("feature_names")
        model._is_fitted = True
        return model


class RecursiveLeastSquares(BasePredictor):
    """
    Régression linéaire en ligne (RLS) avec facteur d'oubli `forgetting` ∈ (0, 1].

    Avec forgetting = 0.999, l'horizon mémoire effectif est d'environ
    1 / (1 - 0.999) = 1000 observations : le modèle s'adapte aux changements
    de régime sans réentraînement complet.
    """

    def __init__(
        self,
        n_features: int = 1,
        forgetting: float = 0.999,
        initial_covariance: float = 1e3,
        fit_intercept: bool = True,
    ) -> None:
        super().__init__()
        if not 0 < forgetting <= 1:
            raise ValueError("forgetting doit être dans (0, 1].")
        if initial_covariance <= 0:
            raise ValueError("initial_covariance doit être > 0.")
        self.forgetting = forgetting
        self.initial_covariance = initial_covariance
        self.fit_intercept = fit_intercept
        self.n_features_ = n_features
        self._reset()

    def _reset(self) -> None:
        dim = self.n_features_ + int(self.fit_intercept)
        self._theta = np.zeros(dim)
        self._P = np.eye(dim) * self.initial_covariance
        self.n_updates_ = 0

    def _phi(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([[1.0], x]) if self.fit_intercept else x

    def partial_fit(self, x, y: float) -> float:
        """
        Met à jour le modèle avec une observation et renvoie l'erreur de
        prédiction a priori (y - ŷ avant mise à jour).
        """
        x = as_1d(x)
        if x.shape[0] != self.n_features_:
            raise ValueError(f"{self.n_features_} feature(s) attendue(s), {x.shape[0]} reçue(s).")
        y = float(y)
        if not (np.isfinite(x).all() and np.isfinite(y)):
            raise ValueError("Observation non finie.")

        phi = self._phi(x)
        P_phi = self._P @ phi
        gain = P_phi / (self.forgetting + phi @ P_phi)
        error = y - self._theta @ phi
        self._theta = self._theta + gain * error
        self._P = (self._P - np.outer(gain, P_phi)) / self.forgetting
        self._P = 0.5 * (self._P + self._P.T)  # garde P symétrique (stabilité numérique)
        self.n_updates_ += 1
        self._is_fitted = True
        return float(error)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._reset()
        for xi, yi in zip(X, y):
            self.partial_fit(xi, yi)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        if self.fit_intercept:
            return self._theta[0] + X @ self._theta[1:]
        return X @ self._theta

    @property
    def coef_(self) -> np.ndarray:
        return self._theta[1:] if self.fit_intercept else self._theta

    @property
    def intercept_(self) -> float:
        return float(self._theta[0]) if self.fit_intercept else 0.0


# ------------------------------------------------------------ entraînement
def chronological_split(
    df: pd.DataFrame, train_ratio: float = 0.8, gap: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Découpe un dataset temporel sans mélange : passé -> train, futur -> test.

    `gap` lignes sont retirées entre les deux. Comme la cible ΔP regarde
    `horizon_steps` pas dans le futur, mettre gap = horizon_steps évite que les
    dernières cibles du train ne recouvrent les prix du test (fuite d'information).
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio doit être dans (0, 1).")
    if gap < 0:
        raise ValueError("gap doit être >= 0.")
    n_train = int(len(df) * train_ratio)
    train = df.iloc[:n_train]
    test = df.iloc[n_train + gap :]
    if train.empty or test.empty:
        raise ValueError(f"Dataset trop petit ({len(df)} lignes) pour ce découpage.")
    return train, test


def train_ofi_model(
    dataset: pd.DataFrame,
    feature_cols: Sequence[str] = ("ofi_signal",),
    target_col: str = "target_delta_p",
    train_ratio: float = 0.8,
    gap: int = 5,
    model: BasePredictor | None = None,
) -> tuple[BasePredictor, dict[str, float]]:
    """
    Entraîne `model` (par défaut une régression OLS dont l'OFI est plafonné
    aux quantiles 0,5 % / 99,5 % du jeu d'entraînement) sur la partie ancienne du
    dataset et l'évalue sur la partie récente.

    `gap` vaut 5 par défaut, comme `horizon_steps` dans scripts/fetch_data.py :
    à adapter si l'horizon de la cible change.

    Retourne (modèle entraîné, métriques).
    """
    missing = [c for c in (*feature_cols, target_col) if c not in dataset.columns]
    if missing:
        raise KeyError(f"Colonnes absentes du dataset : {missing}")

    clean = dataset[[*feature_cols, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
    train, test = chronological_split(clean, train_ratio=train_ratio, gap=gap)

    model = model if model is not None else LinearRegressionPredictor(clip_quantile=0.005)
    model.feature_names = list(feature_cols)
    X_train, y_train = as_2d(train[list(feature_cols)]), as_1d(train[target_col])
    X_test, y_test = as_2d(test[list(feature_cols)]), as_1d(test[target_col])

    model.fit(X_train, y_train)
    pred_train, pred_test = model.predict(X_train), model.predict(X_test)

    metrics = {
        "n_train": float(len(train)),
        "n_test": float(len(test)),
        "r2_train": r2_score(y_train, pred_train),
        "r2_test": r2_score(y_test, pred_test),
        "directional_accuracy_test": directional_accuracy(y_test, pred_test),
        "rmse_test": float(np.sqrt(np.mean((y_test - pred_test) ** 2))),
    }
    return model, metrics
