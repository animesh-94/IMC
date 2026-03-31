import json
from typing import Any, List, Tuple
from datamodel import Listing, Observation, Order, OrderDepth, ProsperityEncoder, Symbol, Trade, TradingState

class Logger:
    def __init__(self) -> None:
        self.logs = ""
        self.max_log_length = 3750

    def print(self, *objects: Any, sep: str = " ", end: str = "\n") -> None:
        self.logs += sep.join(map(str, objects)) + end

    def flush(self, state: TradingState, orders: dict[Symbol, list[Order]], conversions: int, trader_data: str) -> None:
        base_length = len(self.to_json([self.compress_state(state, ""), self.compress_orders(orders), conversions, "", ""]))
        max_item_length = (self.max_log_length - base_length) // 3

        print(self.to_json([
            self.compress_state(state, self.truncate(state.traderData, max_item_length)),
            self.compress_orders(orders),
            conversions,
            self.truncate(trader_data, max_item_length),
            self.truncate(self.logs, max_item_length),
        ]))
        self.logs = ""

    def compress_state(self, state: TradingState, trader_data: str) -> list[Any]:
        return [state.timestamp, trader_data, self.compress_listings(state.listings), self.compress_order_depths(state.order_depths),
                self.compress_trades(state.own_trades), self.compress_trades(state.market_trades), state.position, self.compress_observations(state.observations)]

    def compress_listings(self, listings: dict[Symbol, Listing]) -> list[list[Any]]:
        return [[l.symbol, l.product, l.denomination] for l in listings.values()]

    def compress_order_depths(self, order_depths: dict[Symbol, OrderDepth]) -> dict[Symbol, list[Any]]:
        return {s: [o.buy_orders, o.sell_orders] for s, o in order_depths.items()}

    def compress_trades(self, trades: dict[Symbol, list[Trade]]) -> list[list[Any]]:
        compressed = []
        for arr in trades.values():
            for t in arr:
                compressed.append([t.symbol, t.price, t.quantity, t.buyer, t.seller, t.timestamp])
        return compressed

    def compress_observations(self, observations: Observation) -> list[Any]:
        conv = {p: [o.bidPrice, o.askPrice, o.transportFees, o.exportTariff, o.importTariff, o.sugarPrice, o.sunlightIndex] 
                for p, o in observations.conversionObservations.items()}
        return [observations.plainValueObservations, conv]

    def compress_orders(self, orders: dict[Symbol, list[Order]]) -> list[list[Any]]:
        compressed = []
        for arr in orders.values():
            for o in arr:
                compressed.append([o.symbol, o.price, o.quantity])
        return compressed

    def to_json(self, value: Any) -> str:
        return json.dumps(value, cls=ProsperityEncoder, separators=(",", ":"))

    def truncate(self, value: str, max_length: int) -> str:
        if not value: return ""
        lo, hi, out = 0, min(len(value), max_length), ""
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = value[:mid] + ("..." if len(value[:mid]) < len(value) else "")
            if len(json.dumps(candidate)) <= max_length:
                out, lo = candidate, mid + 1
            else:
                hi = mid - 1
        return out

logger = Logger()

class Trader:
    LIMITS      = {"EMERALDS": 80, "TOMATOES": 80}
    EMERALD_FV  = 10000
    EMA_ALPHA   = 0.35
    SKEW_TO     = 8.0
    SKEW_EM     = 4.0
    HALF_SPREAD_EM = 1
    HALF_SPREAD_TO = 2
    MAX_PASSIVE_EM = 20
    MAX_PASSIVE_TO = 16

    def run(self, state: TradingState) -> tuple[dict[Symbol, list[Order]], int, str]:
        result = {}
        conversions = 0
        trader_data = ""
        
        try:
            # 1. Load Persistence (Using standard json for compatibility)
            mem = json.loads(state.traderData) if state.traderData else {}
            tomato_ema = mem.get("tomato_ema")

            # 2. Strategy Loop
            for product, od in state.order_depths.items():
                pos = state.position.get(product, 0)
                limit = self.LIMITS.get(product, 80)

                if product == "EMERALDS":
                    result[product] = self._emeralds(od, pos, limit)
                elif product == "TOMATOES":
                    orders, tomato_ema = self._tomatoes(od, pos, limit, tomato_ema)
                    result[product] = orders

            # 3. Update Persistence
            mem["tomato_ema"] = tomato_ema
            trader_data = json.dumps(mem)

        except Exception as e:
            # If code fails, this logs the error inside the visualizer 
            # instead of crashing the JSON parser.
            logger.print(f"CRITICAL ERROR: {str(e)}")

        # 4. Final Flush for Visualizer
        logger.flush(state, result, conversions, trader_data)
        return result, conversions, trader_data

    def _quote_prices(self, best_bid: int, best_ask: int, reservation: float, half_spread: int) -> Tuple[int, int]:
        target_bid = round(reservation - half_spread)
        target_ask = round(reservation + half_spread)

        if best_bid is None or best_ask is None:
            bid, ask = target_bid, target_ask
        else:
            spread = best_ask - best_bid
            if spread >= 3:
                bid, ask = min(target_bid, best_bid + 1), max(target_ask, best_ask - 1)
            else:
                bid, ask = min(target_bid, best_bid), max(target_ask, best_ask)
            
            # Ensure we don't cross the spread
            bid, ask = min(bid, best_ask - 1), max(ask, best_bid + 1)

        if bid >= ask: ask = bid + 1
        return int(bid), int(ask)

    def _emeralds(self, od: OrderDepth, pos: int, limit: int) -> List[Order]:
        orders = []
        inv_ratio = pos / limit
        reservation = self.EMERALD_FV - inv_ratio * self.SKEW_EM
        
        best_bid = max(od.buy_orders) if od.buy_orders else None
        best_ask = min(od.sell_orders) if od.sell_orders else None
        
        our_bid, our_ask = self._quote_prices(best_bid, best_ask, reservation, self.HALF_SPREAD_EM)

        buy_qty = min(limit - pos, max(1, int(self.MAX_PASSIVE_EM * (1 - inv_ratio))))
        sell_qty = min(limit + pos, max(1, int(self.MAX_PASSIVE_EM * (1 + inv_ratio))))

        if buy_qty > 0: orders.append(Order("EMERALDS", our_bid, buy_qty))
        if sell_qty > 0: orders.append(Order("EMERALDS", our_ask, -sell_qty))
        return orders

    def _tomatoes(self, od: OrderDepth, pos: int, limit: int, ema: float) -> Tuple[List[Order], float]:
        orders = []
        if od.buy_orders and od.sell_orders:
            mid = (max(od.buy_orders) + min(od.sell_orders)) / 2.0
            ema = self.EMA_ALPHA * mid + (1 - self.EMA_ALPHA) * ema if ema is not None else mid
        
        fv = ema if ema else 5000.0
        inv_ratio = pos / limit
        reservation = fv - inv_ratio * self.SKEW_TO
        
        best_bid = max(od.buy_orders) if od.buy_orders else None
        best_ask = min(od.sell_orders) if od.sell_orders else None
        
        our_bid, our_ask = self._quote_prices(best_bid, best_ask, reservation, self.HALF_SPREAD_TO)

        buy_cap = min(limit - pos, max(1, int(self.MAX_PASSIVE_TO * (1 - inv_ratio))))
        sell_cap = min(limit + pos, max(1, int(self.MAX_PASSIVE_TO * (1 + inv_ratio))))

        if buy_cap > 0: orders.append(Order("TOMATOES", our_bid, buy_cap))
        if sell_cap > 0: orders.append(Order("TOMATOES", our_ask, -sell_cap))
        return orders, ema
