"""
Entraîne le modèle OFI -> ΔP sur le dataset Binance et exporte les résultats
affichés par le site (src/mm_engine/web) dans data/results/ml_results.json.

Usage (depuis la racine du projet, après scripts/fetch_data.py) :
    python scripts/train_model.py
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from mm_engine.ml import black_scholes as bs
from mm_engine.ml.base import directional_accuracy, r2_score
from mm_engine.ml.regression import chronological_split, train_ofi_model

INPUT_FILE = "data/raw/btcusdt_ml_dataset_14d.parquet"
OUTPUT_FILE = "data/results/ml_results.json"
SYMBOL = "BTCUSDT"
TIMEFRAME_MS = 100
HORIZON_STEPS = 5
TRAIN_RATIO = 0.8
REPLAY_TICKS = 3000


def ofi_deciles(test, pred):
    """Fenêtres de test avec trades, rangées en 10 groupes d'OFI : ΔP observé vs prédit."""
    active = test["ofi_signal"] != 0
    frame = pd.DataFrame(
        {
            "ofi": test.loc[active, "ofi_signal"],
            "dp": test.loc[active, "target_delta_p"],
            "pred": pred[active.to_numpy()],
        }
    )
    frame["decile"] = pd.qcut(frame["ofi"], 10, labels=False, duplicates="drop")
    rows = []
    for _, g in frame.groupby("decile"):
        moved = g["dp"] != 0
        rows.append(
            {
                "ofi_mean": round(float(g["ofi"].mean()), 4),
                "dp_mean": round(float(g["dp"].mean()), 3),
                "pred_mean": round(float(g["pred"].mean()), 3),
                "up_ratio": round(float((g["dp"][moved] > 0).mean()), 3),
                "count": int(len(g)),
            }
        )
    return rows


def robustness_checks(test, pred):
    """
    Contrôles honnêtes du pouvoir prédictif :
    - cible "dernier prix échangé" en ne gardant que les mouvements >= 1 $
      (le rebond bid-ask ne fait que 0,01 $, il ne peut pas les expliquer) ;
    - comparaison à une règle naïve de momentum (le prix continue dans le
      sens des 500 dernières ms) ;
    - précision jour par jour sur la période de test.
    """
    active = (test["ofi_signal"] != 0).to_numpy()
    y_trade = (test["price"].shift(-HORIZON_STEPS) - test["price"]).to_numpy()
    past = (test["price"] - test["price"].shift(HORIZON_STEPS)).to_numpy()
    big = active & ~np.isnan(y_trade) & (np.abs(y_trade) >= 1)
    both = big & ~np.isnan(past) & (np.abs(past) >= 1)

    by_day = []
    for day, g in test[active].groupby(test[active].index.date):
        p = pred[active][test[active].index.date == day]
        by_day.append({"day": str(day), "accuracy": round(directional_accuracy(g["target_delta_p"], p), 4)})

    return {
        "accuracy_big_moves": round(directional_accuracy(y_trade[big], pred[big]), 4),
        "n_big_moves": int(big.sum()),
        "momentum_accuracy": round(directional_accuracy(y_trade[both], past[both]), 4),
        "model_accuracy_same_windows": round(directional_accuracy(y_trade[both], pred[both]), 4),
        "by_day": by_day,
    }


def replay_ticks(test, pred, n=REPLAY_TICKS):
    """
    n fenêtres consécutives avec trades, prises dans l'heure la plus active du
    test : le serveur WebSocket les rejoue "en direct" sur le site.
    """
    active = test[test["ofi_signal"] != 0]
    active_pred = pred[(test["ofi_signal"] != 0).to_numpy()]
    busiest_hour = active["n_trades"].groupby(active.index.floor("1h")).sum().idxmax()
    start = int(np.searchsorted(active.index, busiest_hour))
    chunk = active.iloc[start : start + n]
    p = active_pred[start : start + n]
    return [
        {
            "t": t.strftime("%H:%M:%S.%f")[:-3],
            "mid": round(float(row.mid_price), 2),
            "ofi": round(float(row.ofi_signal), 4),
            "pred": round(float(pi), 3),
            "real": round(float(row.target_delta_p), 3),
        }
        for t, row, pi in zip(chunk.index, chunk.itertuples(), p)
    ]


def option_pricing(df):
    """Volatilité réalisée (rendements 5 min, annualisée) -> prix Black-Scholes à 30 jours."""
    close = df["price"].resample("5min").last().dropna()
    sigma = float(np.log(close).diff().dropna().std() * math.sqrt(365 * 24 * 12))
    spot = float(df["price"].iloc[-1])
    T, r = 30 / 365, 0.0
    rows = []
    for k in (0.9, 0.95, 1.0, 1.05, 1.1):
        K = round(spot * k, -2)
        call, put = bs.greeks(spot, K, T, r, sigma, "CALL"), bs.greeks(spot, K, T, r, sigma, "PUT")
        rows.append(
            {
                "strike": K,
                "call": round(call.price, 2),
                "put": round(put.price, 2),
                "call_delta": round(call.delta, 3),
                "put_delta": round(put.delta, 3),
            }
        )
    return {"spot": round(spot, 2), "sigma": round(sigma, 4), "T_days": 30, "table": rows}


def main(input_file=INPUT_FILE, output_file=OUTPUT_FILE):
    print(f"[Train] Lecture de {input_file}...")
    df = pd.read_parquet(input_file).sort_index()

    model, metrics = train_ofi_model(df, train_ratio=TRAIN_RATIO, gap=HORIZON_STEPS)
    print(f"[Train] b = {model.coef_[0]:.4f}, a = {model.intercept_:.4f}, {metrics}")

    # Même découpage que train_ofi_model, pour les analyses détaillées du test
    _, test = chronological_split(df, train_ratio=TRAIN_RATIO, gap=HORIZON_STEPS)
    pred = model.predict(test[["ofi_signal"]])
    active = (test["ofi_signal"] != 0).to_numpy()
    y = test["target_delta_p"].to_numpy()

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {
            "symbol": SYMBOL,
            "start": str(df.index.min())[:16],
            "end": str(df.index.max())[:16],
            "n_days": int(df.index.normalize().nunique()),
            "n_trades": int(df["n_trades"].sum()),
            "n_windows": int(len(df)),
            "volume_btc": round(float(df["qty"].sum())),
            "price_min": round(float(df["price"].min()), 2),
            "price_max": round(float(df["price"].max()), 2),
            "timeframe_ms": TIMEFRAME_MS,
            "horizon_ms": TIMEFRAME_MS * HORIZON_STEPS,
            "test_start": str(test.index.min())[:16],
        },
        "model": {
            "coef": round(float(model.coef_[0]), 4),
            "intercept": round(float(model.intercept_), 5),
            "ofi_bounds": [round(float(model.feature_bounds_[0][0]), 4), round(float(model.feature_bounds_[1][0]), 4)],
        },
        "metrics": {
            "n_train": int(metrics["n_train"]),
            "n_test": int(metrics["n_test"]),
            "r2_train": round(metrics["r2_train"], 4),
            "r2_test": round(metrics["r2_test"], 4),
            "accuracy_test": round(directional_accuracy(y[active], pred[active]), 4),
            "r2_test_active": round(r2_score(y[active], pred[active]), 4),
        },
        "checks": robustness_checks(test, pred),
        "deciles": ofi_deciles(test, pred),
        "options": option_pricing(df),
        "replay": replay_ticks(test, pred),
    }

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[Train] Résultats exportés dans {output_file} ({os.path.getsize(output_file) / 1024:.0f} Ko)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne le modèle OFI -> ΔP et exporte les résultats du site.")
    parser.add_argument("--input", default=INPUT_FILE)
    parser.add_argument("--output", default=OUTPUT_FILE)
    args = parser.parse_args()
    main(args.input, args.output)
