from mm_engine.core.instruments import Instrument
from mm_engine.core.models import Position, Side, Trade


class Portfolio:
    def __init__(self, initial_cash: float):
        self.cash: float = initial_cash
        self.positions: dict[str, Position] = {} # symbol -> Position
        self.instruments: dict[str, Instrument] = {} # symbol -> Instrument

    def add_instrument(self, instrument: Instrument):
        self.instruments[instrument.symbol] = instrument

    def apply_trade(self, trade: Trade):
        """Met à jour le cash et la position associée suite à un trade exécuté."""
        
        # 1. Mise à jour de la trésorerie (Achat = sortie de cash, Vente = entrée de cash)
        trade_cost = trade.price * trade.quantity
        if trade.side == Side.BUY: #Side.BUY
            self.cash -= (trade_cost + trade.fee)
        else:  # Side.SELL
            self.cash += (trade_cost - trade.fee)

        # 2. Récupération ou création de la position pour cet instrument
        current_pos = self.positions.get(trade.symbol, Position(symbol=trade.symbol, quantity=0.0, average_price=0.0))
        
        qty_change = trade.quantity if trade.side == Side.BUY else -trade.quantity
        new_qty = current_pos.quantity + qty_change

        # 3. Calcul du nouveau prix moyen d'entrée (WAVCO / Weighted Average Cost)
        if new_qty == 0:
            new_avg_price = 0.0
        elif (current_pos.quantity > 0 and trade.side == Side.BUY) or (current_pos.quantity < 0 and trade.side == Side.SELL):
            # On recalcule la moyenne pondérée pour augmenter une position existante
            new_avg_price = (abs(current_pos.quantity) * current_pos.average_price + trade_cost) / abs(new_qty)
        else:
            # Le prix d'entrée des titres restants reste inchangé en cas de réduction ou de non-changement de position
            new_avg_price = current_pos.average_price

        # 4. Enregistrement de la position mise à jour
        self.positions[trade.symbol] = Position(
            symbol=trade.symbol,
            quantity=new_qty,
            average_price=new_avg_price
        )

    def get_total_delta(self, spot_prices: dict[str, float]) -> float:
        """
        Calcule l'exposition globale au Delta du portefeuille (Sous-jacent + Options).
        """
        total_delta = 0.0
        for symbol, position in self.positions.items():
            instrument = self.instruments.get(symbol)
            if instrument and position.quantity != 0:
                spot = spot_prices.get(symbol, 0.0)
                total_delta += position.quantity * instrument.get_delta(spot)
        return total_delta

    def get_unrealized_pnl(self, spot_prices: dict[str, float]) -> float:
        """Calcule la valeur de liquidation théorique du portefeuille."""
        unrealized_pnl = 0.0
        for symbol, position in self.positions.items():
            if position.quantity != 0:
                current_spot = spot_prices.get(symbol)
                if current_spot is not None:
                    # (Prix de marché - Prix moyen d'achat) * Quantité
                    unrealized_pnl += position.quantity * (current_spot - position.average_price)
        return unrealized_pnl


        