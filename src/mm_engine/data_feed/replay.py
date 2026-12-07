import asyncio
from typing import Callable
import pandas as pd
from mm_engine.core.order_book import OrderBook
from mm_engine.data_feed.base import BaseDataFeed


class ReplayDataFeed(BaseDataFeed):
    """Data feed représentant un fichier de données historiques (CSV/Parquet) ligne par ligne."""

    def __init__(
        self,
        order_book: OrderBook,
        file_path: str,
        delay_seconds: float = 0.01,
    ):
        super().__init__(order_book)
        self.file_path = file_path
        self.delay_seconds = delay_seconds
        self._is_running = False

    async def start(self, callback: Callable[[], None] | None = None):
        """Lit le fichier de données et alimente l'OrderBook à intervalles réguliers."""
        self._is_running = True

        # Chargement des données selon l'extension
        if self.file_path.endswith(".parquet"):
            df = pd.read_parquet(self.file_path)
        else:
            df = pd.read_csv(self.file_path)

        print(
            f"[ReplayFeed] Démarrage du replay depuis {self.file_path} ({len(df)} ticks)..."
        )

        for _, row in df.iterrows():
            if not self._is_running:
                break

            # Si le dataset contient des colonnes d'OFI déjà calculées ou des prix bruts
            # On adapte la mise à jour de l'OrderBook selon votre schéma de données
            if "price" in row and "ofi_signal" in row:
                # Mode Dataset ML prétraité
                price = float(row["price"])
                # Simulation simplifiée L1 autour du prix réattribué
                self.order_book.update_from_snapshot(
                    bids=[[price - 0.5, 1.0]], asks=[[price + 0.5, 1.0]]
                )
            elif "bid_price" in row:
                # Mode Snapshots bruts L2
                self.order_book.update_from_snapshot(
                    bids=[[row["bid_price"], row["bid_qty"]]],
                    asks=[[row["ask_price"], row["ask_qty"]]],
                )

            # Notification du callback (ex: notification du moteur de trading ou dashboard)
            if callback:
                if asyncio.iscoroutinefunction(callback):
                    await callback()
                else:
                    callback()

            # Pause asynchrone pour simuler le temps réel
            await asyncio.sleep(self.delay_seconds)

        print("[ReplayFeed] Fin du flux de relecture.")

    def stop(self):
        self._is_running = False