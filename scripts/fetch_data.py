import os
import sys

# Ajout du répertoire src au PYTHONPATH pour permettre l'import du package mm_engine
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from mm_engine.data_feed.downloader import (
    BinanceDataDownloader,
    process_trades_to_ml_dataset,
)

if __name__ == "__main__":
    # Paramètres de récupération
    SYMBOL = "BTCUSDT"
    START_DATE = "2026-10-01"
    NUM_DAYS = 14  # 2 semaines de données
    OUTPUT_FILE = "data/raw/btcusdt_ml_dataset_14d.parquet"

    print("=== Démarrage du téléchargement de données Binance ===")
    downloader = BinanceDataDownloader(symbol=SYMBOL)

    # 1. Téléchargement des trades bruts
    raw_trades = downloader.fetch_multi_days(start_date=START_DATE, num_days=NUM_DAYS)

    # 2. Resampling & calcul OFI / Delta P
    processed_dataset = process_trades_to_ml_dataset(
        raw_trades, timeframe_ms="100ms", horizon_steps=5
    )

    # 3. Sauvegarde dans data/raw/
    processed_dataset.to_parquet(OUTPUT_FILE)
    print(f"=== Succès : Fichier sauvegardé dans {OUTPUT_FILE} ===")