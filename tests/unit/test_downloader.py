"""Tests du traitement des trades Binance en dataset ML (sans réseau)."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from mm_engine.data_feed.downloader import _epoch_to_datetime, process_trades_to_ml_dataset


def _trades(rows):
    """rows = [(secondes, prix, qty, is_buyer_maker)]"""
    return pd.DataFrame(
        {
            "time": pd.to_datetime([r[0] for r in rows], unit="s"),
            "price": [r[1] for r in rows],
            "qty": [r[2] for r in rows],
            "is_buyer_maker": [r[3] for r in rows],
        }
    )


def test_epoch_unit_detection():
    us = pd.Series([1790812800072804])  # format Binance depuis 2025 (microsecondes)
    ms = pd.Series([1790812800072])
    assert _epoch_to_datetime(us)[0] == pd.Timestamp("2026-10-01 00:00:00.072804")
    assert _epoch_to_datetime(ms)[0] == pd.Timestamp("2026-10-01 00:00:00.072")


def test_mid_price_removes_bid_ask_bounce():
    # Le marché ne bouge pas (bid 100, ask 101) : les trades alternent achat / vente
    rows = []
    for i in range(20):
        seller = i % 2 == 1
        rows.append((i * 0.1, 100.0 if seller else 101.0, 1.0, seller))
    ds = process_trades_to_ml_dataset(_trades(rows), timeframe_ms="100ms", horizon_steps=1)
    assert (ds["mid_price"] == 100.5).all()
    assert (ds["target_delta_p"] == 0).all()  # aucune variation "fantôme"
    # alors que le dernier prix échangé rebondit à chaque fenêtre
    assert ds["price"].diff().abs().iloc[1:].eq(1.0).all()


def test_empty_windows_keep_real_time_horizon():
    rows = [(0.0, 100.0, 1.0, True), (0.0, 101.0, 2.0, False), (1.0, 103.0, 1.0, False)]
    ds = process_trades_to_ml_dataset(_trades(rows), timeframe_ms="100ms", horizon_steps=5)
    # 0.0s -> 0.5s : fenêtres vides conservées, prix reporté, volumes nuls
    assert ds.loc[pd.Timestamp("1970-01-01 00:00:00.300"), "n_trades"] == 0
    assert ds.loc[pd.Timestamp("1970-01-01 00:00:00.300"), "ofi_signal"] == 0
    assert ds.loc[pd.Timestamp("1970-01-01 00:00:00"), "ofi_signal"] == pytest.approx(1.0)  # +2 acheté, -1 vendu
    # ΔP à t=0.5s regarde t=1.0s, où l'ask passe de 101 à 103 : mid 100.5 -> 101.5
    assert ds.loc[pd.Timestamp("1970-01-01 00:00:00.500"), "target_delta_p"] == pytest.approx(1.0)
