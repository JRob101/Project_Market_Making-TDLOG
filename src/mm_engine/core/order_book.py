class OrderBook:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bids: dict[float, float] = {}  # price -> size
        self.asks: dict[float, float] = {}  # price -> size

        # Historique du niveau 1 (L1) pour le calcul de l'OFI
        self._prev_best_bid_price: float | None = None
        self._prev_best_bid_qty: float = 0.0
        self._prev_best_ask_price: float | None = None
        self._prev_best_ask_qty: float = 0.0

        # Stockage du dernier OFI calculé
        self._current_ofi: float = 0.0

    def get_best_bid(self) -> float | None:
        """Retourne le meilleur prix d'achat (prix le plus élevé)."""
        return max(self.bids.keys()) if self.bids else None

    def get_best_ask(self) -> float | None:
        """Retourne le meilleur prix de vente (prix le plus bas)."""
        return min(self.asks.keys()) if self.asks else None

    def update_from_snapshot(self, bids: list, asks: list):
        """Mise à jour complète lors de la réception d'un tick/snapshot L2."""
        # 1. Mise à jour des dictionnaires L2
        self.bids = {float(p): float(q) for p, q in bids}
        self.asks = {float(p): float(q) for p, q in asks}

        # 2. Recalcul automatique de l'OFI sur le niveau 1 (L1)
        self._update_ofi()

    def _update_ofi(self):
        """Méthode interne déclenchée à chaque snapshot pour calculer l'OFI."""
        best_bid_price = self.get_best_bid()
        best_ask_price = self.get_best_ask()

        if best_bid_price is None or best_ask_price is None:
            self._current_ofi = 0.0
            return

        best_bid_qty = self.bids[best_bid_price]
        best_ask_qty = self.asks[best_ask_price]

        # Premier tick : initialisation de l'historique sans calcul d'OFI
        if self._prev_best_bid_price is None or self._prev_best_ask_price is None:
            self._prev_best_bid_price = best_bid_price
            self._prev_best_bid_qty = best_bid_qty
            self._prev_best_ask_price = best_ask_price
            self._prev_best_ask_qty = best_ask_qty
            self._current_ofi = 0.0
            return

        # 1. Delta côté Bid
        if best_bid_price > self._prev_best_bid_price:
            delta_vb = best_bid_qty
        elif best_bid_price == self._prev_best_bid_price:
            delta_vb = best_bid_qty - self._prev_best_bid_qty
        else:
            delta_vb = -self._prev_best_bid_qty

        # 2. Delta côté Ask
        if best_ask_price < self._prev_best_ask_price:
            delta_va = best_ask_qty
        elif best_ask_price == self._prev_best_ask_price:
            delta_va = best_ask_qty - self._prev_best_ask_qty
        else:
            delta_va = -self._prev_best_ask_qty

        # 3. Calcul de l'OFI instantané
        self._current_ofi = delta_vb - delta_va

        # 4. Mise à jour des valeurs historiques pour le prochain tick
        self._prev_best_bid_price = best_bid_price
        self._prev_best_bid_qty = best_bid_qty
        self._prev_best_ask_price = best_ask_price
        self._prev_best_ask_qty = best_ask_qty

    def get_mid_price(self) -> float | None:
        """Mid-price = (Meilleur Bid + Meilleur Ask) / 2."""
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()
        if best_bid is not None and best_ask is not None:
            return (best_bid + best_ask) / 2.0
        return None

    def get_ofi(self) -> float:
        """Retourne le dernier Order Flow Imbalance (signal ML)."""
        return self._current_ofi