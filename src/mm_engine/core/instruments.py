from abc import ABC, abstractmethod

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
        if self.expiry <= 0:
            if self.option_type == 'CALL':
                return 1.0 if spot_price > self.strike else 0.0
            else:
                return -1.0 if spot_price < self.strike else 0.0

        # Calcul d1 de BS
        d1 = (np.log(spot_price / self.strike) + (self.r + 0.5 * self.volatility**2) * self.expiry) / (self.volatility * np.sqrt(self.expiry))
        
        # Calcul du delta selon l'option
        if self.option_type == 'CALL':
            return float(norm.cdf(d1))
        elif self.option_type == 'PUT':
            return float(norm.cdf(d1) - 1.0)
        else:
            raise ValueError(f"Type d'option inconnu : {self.option_type}")