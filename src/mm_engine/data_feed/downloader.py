import os
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests


def _epoch_to_datetime(ts: pd.Series) -> pd.Series:
    """
    Convertit des timestamps epoch en datetime en détectant leur unité.
    Binance Data Vision publie les données spot en microsecondes depuis 2025
    (16 chiffres), et en millisecondes avant (13 chiffres).
    """
    max_ts = int(ts.max())
    if max_ts >= 10**15:
        unit = "us"
    elif max_ts >= 10**12:
        unit = "ms"
    else:
        unit = "s"
    return pd.to_datetime(ts, unit=unit)


class BinanceDataDownloader:
    """Télécharge et extrait les archives historiques haute fréquence de Binance Data Vision."""

    BASE_URL = "https://data.binance.vision/data/spot/daily/trades"
    CSV_COLUMNS = [
        "trade_id",
        "price",
        "qty",
        "quote_qty",
        "time",
        "is_buyer_maker",
        "is_best_match",
    ]

    def __init__(self, symbol: str = "BTCUSDT", output_dir: str = "data/raw"):
        self.symbol = symbol.upper()
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self._session = requests.Session()

    def _download_zip(self, date_str: str) -> str | None:
        """
        Télécharge l'archive d'une journée dans `output_dir/trades/` et renvoie
        son chemin. Une archive déjà présente n'est pas retéléchargée.
        """
        filename = f"{self.symbol}-trades-{date_str}.zip"
        zip_dir = os.path.join(self.output_dir, "trades")
        os.makedirs(zip_dir, exist_ok=True)
        path = os.path.join(zip_dir, filename)
        if os.path.exists(path):
            return path

        url = f"{self.BASE_URL}/{self.symbol}/{filename}"
        print(f"[Fetch] Téléchargement : {url}...")
        try:
            with self._session.get(url, timeout=300, stream=True) as response:
                if response.status_code != 200:
                    print(f"[Warning] Indisponible pour le {date_str} (HTTP {response.status_code}).")
                    return None
                tmp = path + ".part"
                with open(tmp, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                os.replace(tmp, path)  # le fichier final n'existe que s'il est complet
        except requests.RequestException as e:
            print(f"[Warning] Échec réseau pour le {date_str} : {e}")
            return None
        return path

    def fetch_single_day_trades(self, date_str: str) -> pd.DataFrame | None:
        """Télécharge (ou relit depuis le disque) les trades d'une journée (format YYYY-MM-DD)."""
        path = self._download_zip(date_str)
        if path is None:
            return None

        try:
            with zipfile.ZipFile(path) as z:
                csv_filename = z.namelist()[0]
                with z.open(csv_filename) as f:
                    # Seules les colonnes utiles sont chargées (~3M trades/jour sur BTCUSDT)
                    df = pd.read_csv(
                        f,
                        names=self.CSV_COLUMNS,
                        header=None,
                        usecols=["price", "qty", "time", "is_buyer_maker"],
                        dtype={"price": np.float64, "qty": np.float64, "time": np.int64},
                    )

            df["is_buyer_maker"] = df["is_buyer_maker"].astype(str).str.lower() == "true"
            df["time"] = _epoch_to_datetime(df["time"])
            return df

        except Exception as e:
            print(f"[Error] Échec lors de la lecture des données du {date_str} : {e}")
            return None

    def fetch_multi_days(self, start_date: str, num_days: int) -> pd.DataFrame:
        """
        Télécharge et concatène plusieurs jours consécutifs de trades bruts.
        Attention à la mémoire : ~3M lignes par jour sur BTCUSDT. Pour plusieurs
        jours, préférer `build_ml_dataset`, qui agrège chaque journée au fil de l'eau.
        """
        all_dfs = []
        for date_str in _date_range(start_date, num_days):
            df_day = self.fetch_single_day_trades(date_str)
            if df_day is not None:
                all_dfs.append(df_day)

        if not all_dfs:
            raise RuntimeError("Aucune journée de données n'a pu être téléchargée.")

        full_df = pd.concat(all_dfs, ignore_index=True)
        print(f"[Fetch] Terminé : {len(full_df):,} trades au total.")
        return full_df

    def build_ml_dataset(
        self,
        start_date: str,
        num_days: int,
        timeframe_ms: str = "100ms",
        horizon_steps: int = 5,
    ) -> pd.DataFrame:
        """
        Télécharge et agrège chaque journée séparément, puis concatène les datasets ML.
        Les trades bruts d'une journée sont libérés avant de passer à la suivante,
        ce qui garde la mémoire bornée quel que soit le nombre de jours.
        Chaque journée agrégée est mise en cache dans `output_dir` : relancer le
        script ne retélécharge que les jours manquants.
        """
        datasets = []
        for date_str in _date_range(start_date, num_days):
            cache = os.path.join(
                self.output_dir,
                f"{self.symbol}_{timeframe_ms}_h{horizon_steps}_mid_{date_str}.parquet",
            )
            if os.path.exists(cache):
                print(f"[Cache] {cache}")
                datasets.append(pd.read_parquet(cache))
                continue

            trades = self.fetch_single_day_trades(date_str)
            if trades is None:
                continue
            day = process_trades_to_ml_dataset(trades, timeframe_ms, horizon_steps)
            del trades
            day.to_parquet(cache)
            datasets.append(day)

        if not datasets:
            raise RuntimeError("Aucune journée de données n'a pu être téléchargée.")

        full = pd.concat(datasets).sort_index()
        print(f"[Fetch] Terminé : {len(full):,} lignes sur {len(datasets)} jour(s).")
        return full


def _date_range(start_date: str, num_days: int) -> list[str]:
    start = datetime.strptime(start_date, "%Y-%m-%d")
    return [(start + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(num_days)]


def process_trades_to_ml_dataset(
    df_trades: pd.DataFrame, timeframe_ms: str = "100ms", horizon_steps: int = 5
) -> pd.DataFrame:
    """
    Transforme les trades bruts en dataset ML :
      - Feature (X) : Trade Flow Imbalance (ofi_signal)
      - Target (Y)  : Dérive future du prix médian (target_delta_p)

    Prix médian reconstruit : un achat agressif s'exécute à l'ask et une vente
    agressive au bid. Le dernier prix de chaque côté donne donc une estimation
    du meilleur bid / ask, et mid_price = (bid + ask) / 2. Mesurer la cible
    sur le dernier prix échangé (`price`) serait biaisé par le rebond bid-ask :
    après une vague d'achats, le dernier prix est à l'ask, la vente suivante
    au bid, et le prix semble "baisser" sans que le marché ait bougé.

    Les fenêtres sans trade sont conservées (prix reportés, volumes nuls) :
    ainsi `horizon_steps` pas correspondent toujours à la même durée réelle
    (5 x 100ms = 500ms), au lieu de "5 fenêtres non vides" d'écart variable.
    """
    print(f"[Processing] Agrégation du dataset par fenêtres de {timeframe_ms}...")

    # Volume signé : Buyer Maker = True -> Vente agressive (-qty) | Buyer Maker = False -> Achat agressif (+qty)
    seller_initiated = df_trades["is_buyer_maker"]
    trades = df_trades.assign(
        # pandas >= 2 garde la résolution d'origine (ex. secondes) : on force la
        # nanoseconde pour que le découpage en fenêtres de 100ms soit possible
        time=df_trades["time"].astype("datetime64[ns]"),
        signed_volume=np.where(seller_initiated, -df_trades["qty"], df_trades["qty"]),
        ask_proxy=df_trades["price"].where(~seller_initiated),
        bid_proxy=df_trades["price"].where(seller_initiated),
    )

    # Resampling haute fréquence
    resampled = trades.resample(timeframe_ms, on="time").agg(
        price=("price", "last"),
        bid_proxy=("bid_proxy", "last"),
        ask_proxy=("ask_proxy", "last"),
        signed_volume=("signed_volume", "sum"),
        qty=("qty", "sum"),
        n_trades=("price", "count"),
    )
    # Fenêtre vide (ou sans trade d'un côté) : le dernier prix connu reste valable
    resampled[["price", "bid_proxy", "ask_proxy"]] = resampled[["price", "bid_proxy", "ask_proxy"]].ffill()
    resampled["mid_price"] = (resampled["bid_proxy"] + resampled["ask_proxy"]) / 2.0

    # Calcul de Y : Δmid à t + horizon_steps
    resampled["target_delta_p"] = (
        resampled["mid_price"].shift(-horizon_steps) - resampled["mid_price"]
    )

    ml_dataset = resampled.dropna().copy()
    ml_dataset.rename(columns={"signed_volume": "ofi_signal"}, inplace=True)

    print(f"[Processing] Dataset prêt : {len(ml_dataset):,} lignes.")
    return ml_dataset
