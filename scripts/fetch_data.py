import os
import sys

# Ajout du répertoire src au PYTHONPATH pour permettre l'import du package mm_engine
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from mm_engine.data_feed.downloader import BinanceDataDownloader

if __name__ == "__main__":
    # Paramètres de récupération
    SYMBOL = "BTCUSDT"
    START_DATE = "2026-10-01"
    NUM_DAYS = 14  # 2 semaines de données
    OUTPUT_FILE = "data/raw/btcusdt_ml_dataset_14d.parquet"

    print("=== Démarrage du téléchargement de données Binance ===")
    downloader = BinanceDataDownloader(symbol=SYMBOL)

    # Téléchargement + resampling 100ms + calcul OFI / Delta P, jour par jour
    # (les trades bruts de 14 jours ne tiendraient pas en mémoire d'un coup)
    processed_dataset = downloader.build_ml_dataset(
        start_date=START_DATE, num_days=NUM_DAYS, timeframe_ms="100ms", horizon_steps=5
    )

    # Sauvegarde dans data/raw/
    processed_dataset.to_parquet(OUTPUT_FILE)
    print(f"=== Succès : Fichier sauvegardé dans {OUTPUT_FILE} ===")
