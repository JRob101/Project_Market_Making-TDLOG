import io
import os
import zipfile
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests


class BinanceDataDownloader:
    """Télécharge et extrait les archives historiques haute fréquence de Binance Data Vision."""

    BASE_URL = "https://data.binance.vision/data/spot/daily/trades"

    def __init__(self, symbol: str = "BTCUSDT", output_dir: str = "data/raw"):
        self.symbol = symbol.upper()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def fetch_single_day_trades(self, date_str: str) -> pd.DataFrame | None:
        """Télécharge les trades d'une journée spécifique (format YYYY-MM-DD)."""
        url = f"{self.BASE_URL}/{self.symbol}/{self.symbol}-trades-{date_str}.zip"
        print(f"[Fetch] Téléchargement : {url}...")

        response = requests.get(url)
        if response.status_code != 200:
            print(f"[Warning] Indisponible pour le {date_str} (HTTP {response.status_code}).")
            return None

        try:
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                csv_filename = z.namelist()[0]
                with z.open(csv_filename) as f:
                    cols = [
                        "trade_id",
                        "price",
                        "qty",
                        "quote_qty",
                        "time",
                        "is_buyer_maker",
                        "is_best_match",
                    ]
                    df = pd.read_csv(f, names=cols, header=None)

            df["price"] = df["price"].astype(np.float64)
            df["qty"] = df["qty"].astype(np.float64)
            df["time"] = pd.to_datetime(df["time"], unit="ms")
            return df

        except Exception as e:
            print(f"[Error] Échec lors de la lecture des données du {date_str} : {e}")
            return None

    def fetch_multi_days(self, start_date: str, num_days: int) -> pd.DataFrame:
        """Télécharge et concatène plusieurs jours consécutifs de données."""
        start = datetime.strptime(start_date, "%Y-%m-%d")
        all_dfs = []

        for i in range(num_days):
            current_date = (start + timedelta(days=i)).strftime("%Y-%m-%d")
            df_day = self.fetch_single_day_trades(current_date)
            if df_day is not None:
                all_dfs.append(df_day)

        if not all_dfs:
            raise RuntimeError("Aucune journée de données n'a pu être téléchargée.")

        full_df = pd.concat(all_dfs, ignore_index=True)
        print(f"[Fetch] Terminé : {len(full_df):,} trades au total.")
        return full_df


def process_trades_to_ml_dataset(
    df_trades: pd.DataFrame, timeframe_ms: str = "100ms", horizon_steps: int = 5
) -> pd.DataFrame:
    """
    Transforme les trades bruts en dataset ML :
      - Feature (X) : Trade Flow Imbalance (ofi_signal)
      - Target (Y)  : Dérive de prix future (target_delta_p)
    """
    print(f"[Processing] Agrégation du dataset par fenêtres de {timeframe_ms}...")

    # Volume signé : Buyer Maker = True -> Vente agressive (-qty) | Buyer Maker = False -> Achat agressif (+qty)
    df_trades["signed_volume"] = np.where(
        df_trades["is_buyer_maker"], -df_trades["qty"], df_trades["qty"]
    )

    # Resampling haute fréquence
    resampled = (
        df_trades.resample(timeframe_ms, on="time")
        .agg(
            {
                "price": "last",
                "signed_volume": "sum",
                "qty": "sum",
            }
        )
        .dropna()
    )

    # Calculation de Y: ΔP à t + horizon_steps
    resampled["target_delta_p"] = (
        resampled["price"].shift(-horizon_steps) - resampled["price"]
    )

    ml_dataset = resampled.dropna().copy()
    ml_dataset.rename(columns={"signed_volume": "ofi_signal"}, inplace=True)

    print(f"[Processing] Dataset prêt : {len(ml_dataset):,} lignes.")
    return ml_dataset