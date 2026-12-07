from dataclasses import dataclass, field
from enum import Enum
import time


class Side(str, Enum):
    """Sens de la transaction ou de l'ordre."""
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    """Type d'ordre émis sur le marché."""
    LIMIT = "LIMIT"
    MARKET = "MARKET"


class OrderStatus(str, Enum):
    """Statut du cycle de vie d'un ordre."""
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class Order:
    """
    Représente un ordre émis par le robot de MM.
    """
    order_id: str
    symbol: str
    side: Side
    order_type: OrderType
    price: float
    quantity: float
    timestamp: float = field(default_factory=time.time)
    status: OrderStatus = OrderStatus.PENDING


@dataclass(frozen=True)
class Trade:
    """
    Représente une transaction exécutée (un 'fill').
    """
    trade_id: str
    order_id: str
    symbol: str
    side: Side
    price: float
    quantity: float
    fee: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class Position:
    """
    Représente la quantité détenue et le prix moyen d'entrée sur un actif.
    Contrairement aux ordres et trades, la position est mutable.
    """
    symbol: str
    quantity: float = 0.0
    average_price: float = 0.0