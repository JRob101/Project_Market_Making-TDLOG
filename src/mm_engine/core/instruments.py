from abc import ABC, abstractmethod

from mm_engine.ml import black_scholes

class Instrument(ABC):
    def __init__(self, symbol: str, tick_size: float, lot_size: float):
        self.symbol = symbol
        self.tick_size = tick_size
        self.lot_size = lot_size

    @abstractmethod
    def get_delta(self, spot_price: float) -> float:
        pass

class Underlying(Instrument):
    """Actif sous-jacent """
    def get_delta(self, spot_price: float) -> float:
        return 1.0

class Option(Instrument):
    """Option européenne (Call ou Put)."""
    def __init__(self, symbol: str, strike: float, expiry: float, option_type: str, volatility: float, r: float = 0.0):
        super().__init__(symbol, tick_size=0.01, lot_size=0.001)
        self.strike = strike
        self.expiry = expiry 
        self.option_type = option_type.upper() # call ou put
        self.volatility = volatility
        self.r = r

    def get_delta(self, spot_price: float) -> float:
        # Delta de Black-Scholes (gère aussi l'échéance T <= 0 et une vol nulle)
        return black_scholes.delta(
            spot_price, self.strike, self.expiry, self.r, self.volatility, self.option_type
        )