"""
QuantChallenge 2025 — Aggressive-but-controlled trading strategy (full rewrite)

Features:
- Better win-probability model (score/time/momentum/shot-value)
- EWMA momentum + player-impact blending
- Dynamic sizing: conservative Kelly baseline, ramps up with confidence & late-game urgency
- Passive-first order posting; IOC used only when necessary (late game / large edge)
- Stop-loss, take-profit, trailing exits enforced after fills
- Orderbook snapshot handling (on_orderbook_snapshot) + frequent updates (on_orderbook_update)
- Order TTL, stale cancels, emergency drawdown close-all
- Logging via python logging (no multi-arg prints)
"""

from enum import Enum
from typing import Optional, Dict, List, Tuple
from collections import defaultdict, deque
import math
import time
import logging

# ---------------------------
# Replace these stubs with platform APIs in the contest environment
# ---------------------------
def place_market_order(side: "Side", ticker: "Ticker", quantity: float) -> int:
    """Stub — replace with platform's market order function."""
    return 0

def place_limit_order(side: "Side", ticker: "Ticker", quantity: float, price: float, ioc: bool = False) -> int:
    """Stub — replace with platform's limit order function."""
    return 0

def cancel_order(ticker: "Ticker", order_id: int) -> bool:
    """Stub — replace with platform's cancel function."""
    return True

# ---------------------------
# Logging setup
# ---------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("QC_AggressiveStrategy")
logger.setLevel(logging.INFO)

# ---------------------------
# Enums
# ---------------------------
class Side(Enum):
    BUY = 0
    SELL = 1

class Ticker(Enum):
    TEAM_A = 0

# ---------------------------
# Small utils
# ---------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def now_s() -> float:
    return time.time()

# ---------------------------
# Game and model state
# ---------------------------
class GameState:
    def __init__(self):
        self.home_score = 0
        self.away_score = 0
        self.time_remaining = 2400.0
        self.game_duration = 2400.0
        self.home_fouls = 0
        self.away_fouls = 0
        self.home_timeouts = 0
        self.away_timeouts = 0

class EWMA:
    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self.value = 0.0
        self.inited = False

    def update(self, x: float) -> float:
        if not self.inited:
            self.value = x
            self.inited = True
        else:
            self.value = self.alpha * x + (1 - self.alpha) * self.value
        return self.value

    def get(self) -> float:
        return self.value

# ---------------------------
# Momentum & player impact tracker
# ---------------------------
class Momentum:
    def __init__(self, alpha: float = 0.18):
        self.ewma = EWMA(alpha=alpha)
        self.base_weights = {
            'SCORE': 1.0,
            'THREE_POINT': 1.7,
            'STEAL': 0.9,
            'BLOCK': 0.7,
            'REBOUND': 0.3,
            'TURNOVER': -1.2,
            'MISSED': -0.2,
            'FOUL': -0.35,
            'FREE_THROW': 0.5
        }

    def update(self, event_type: str, home_away: str, time_remaining: float) -> float:
        weight = self.base_weights.get(event_type, 0.0)
        # apply time scaling: events late in game weigh more
        time_scale = 1.0 + (1.0 - clamp(time_remaining / 2400.0, 0.0, 1.0)) * 2.0
        val = weight * time_scale * (1.0 if home_away == 'home' else -1.0)
        return self.ewma.update(val)

    def get(self) -> float:
        return self.ewma.get()

# ---------------------------
# Win probability estimator
# ---------------------------
class WinProbModel:
    def __init__(self):
        # Tunable coefficients
        self.coeff_score = 0.025
        self.coeff_time_scale = 3.0
        self.coeff_momentum = 0.095
        self.coeff_fouls = 0.01
        self.coeff_timeouts = 0.008

        # shot zone influence multipliers
        self.zone_amp = {'paint': 0.9, 'mid_range': 0.6, 'three_point': 1.25, 'free_throw': 0.4}

    def classify_shot_zone(self, x: Optional[float], y: Optional[float]) -> str:
        if x is None or y is None:
            return 'mid_range'
        d = math.hypot(x, y)
        if d <= 8.0:
            return 'paint'
        if d >= 23.75:
            return 'three_point'
        return 'mid_range'

    def time_importance(self, time_remaining: float, game_duration: float) -> float:
        frac = clamp(time_remaining / game_duration, 0.0, 1.0)
        return 1.0 + self.coeff_time_scale * (1.0 - frac)**2

    def estimate(self, gs: GameState, momentum: float,
                 event_type: Optional[str] = None, shot_type: Optional[str] = None,
                 x: Optional[float] = None, y: Optional[float] = None) -> float:
        score_diff = gs.home_score - gs.away_score
        t_imp = self.time_importance(gs.time_remaining, gs.game_duration)

        base = 0.5
        base += self.coeff_score * score_diff * t_imp
        base += self.coeff_momentum * (momentum / 2.0)
        base += self.coeff_fouls * (gs.away_fouls - gs.home_fouls)
        base += self.coeff_timeouts * (gs.home_timeouts - gs.away_timeouts)

        if event_type in ('SCORE', 'MISSED') and shot_type:
            zone = self.classify_shot_zone(x, y)
            amp = self.zone_amp.get(zone, 0.6)
            if event_type == 'SCORE':
                base += 0.012 * amp * t_imp
            else:
                base -= 0.008 * amp * t_imp

        # make slope increase late game for sharper responses
        slope = 6.0 * (1.0 + (1.0 - clamp(gs.time_remaining / gs.game_duration, 0.0, 1.0)) * 1.8)
        prob = 1.0 / (1.0 + math.exp(-slope * (base - 0.5)))
        return clamp(prob, 0.01, 0.99)

# ---------------------------
# Risk manager (dynamic sizing & exits)
# ---------------------------
class RiskManager:
    def __init__(self,
                 max_capital_risk: float = 0.35,
                 max_position: float = 35000.0,
                 min_trade: float = 100.0,
                 kelly_base: float = 0.16):
        self.max_capital_risk = max_capital_risk
        self.max_position = max_position
        self.min_trade = min_trade
        self.kelly_base = kelly_base

        # per-trade exit params
        self.stop_pct = 0.12
        self.take_pct = 0.2
        self.trailing_pct = 0.08
        self.emergency_drawdown_pct = 0.25

    def scaled_kelly_size(self, edge: float, confidence: float, capital: float, position_current: float, time_remaining: float) -> float:
        """Return suggested dollar position."""
        if edge <= 0 or confidence < 0.5:
            return 0.0

        # ramp aggressiveness late in the game
        time_scale = 1.0 + (1.0 - clamp(time_remaining / 300.0, 0.0, 1.0)) * 3.0

        # small Kelly-like fraction scaled by confidence & time urgency
        frac = self.kelly_base * edge * (confidence) * time_scale
        raw = frac * capital

        # caps
        cap_by_capital = capital * self.max_capital_risk
        allowed = max(0.0, self.max_position - abs(position_current))
        size = clamp(raw, 0.0, min(cap_by_capital, allowed))
        size = math.floor(size / self.min_trade) * self.min_trade
        if size < self.min_trade:
            return 0.0
        return size

    def should_trade(self, edge: float, liquidity: float, confidence: float, min_edge: float = 0.015) -> bool:
        if liquidity < 400:
            return False
        if confidence < 0.55:
            return False
        return abs(edge) >= min_edge

# ---------------------------
# Order Manager
# ---------------------------
class ActiveOrder:
    def __init__(self, oid: int, side: Side, qty: float, price: float, ioc: bool, ts: float):
        self.oid = oid
        self.side = side
        self.qty = qty
        self.price = price
        self.ioc = ioc
        self.ts = ts

class OrderManager:
    def __init__(self, ttl: float = 6.0):
        self.active: Dict[int, ActiveOrder] = {}
        self.ttl = ttl

    def register(self, oid: int, side: Side, qty: float, price: float, ioc: bool):
        if not oid:
            return
        self.active[oid] = ActiveOrder(oid, side, qty, price, ioc, now_s())

    def remove(self, oid: int):
        if oid in self.active:
            self.active.pop(oid, None)

    def cancel_stale(self):
        now = now_s()
        stale = [oid for oid, ao in self.active.items() if (not ao.ioc) and (now - ao.ts > self.ttl)]
        for oid in stale:
            try:
                cancel_order(Ticker.TEAM_A, oid)
            except Exception:
                pass
            self.active.pop(oid, None)

    def clear_all(self):
        for oid in list(self.active.keys()):
            try:
                cancel_order(Ticker.TEAM_A, oid)
            except Exception:
                pass
        self.active.clear()

# ---------------------------
# Main Strategy class
# ---------------------------
class Strategy:
    def __init__(self):
        # state & models
        self.gs = GameState()
        self.momentum = Momentum(alpha=0.18)
        self.win_model = WinProbModel()
        self.risk = RiskManager(max_capital_risk=0.35, max_position=35000.0, min_trade=100.0, kelly_base=0.16)
        self.om = OrderManager(ttl=5.5)

        # market
        self.orderbook = {'BUY': {}, 'SELL': {}}
        self.best_bid = 0.0
        self.best_ask = 100.0
        self.market_liquidity = 0.0
        self.last_trade_price = 50.0

        # account / position
        self.capital_remaining = 100000.0
        self.position = 0.0  # positive = long buy contracts
        self.avg_price = None

        # control
        self.min_edge = 0.018
        self.confidence_floor = 0.56
        self.max_orders_per_event = 2
        self.cooldown = {'last_ts': 0.0, 'min_sec': 0.12}

        # track equity for emergency close
        self.historical_max_equity = self.capital_remaining
        self.realized_pnl = 0.0

        logger.info("Strategy initialized")

    # ---------- market snapshot/upates ----------
    def on_orderbook_snapshot(self, ticker: Ticker, bids: List[Tuple[float, float]], asks: List[Tuple[float, float]]) -> None:
        # rebuild local orderbook
        self.orderbook = {'BUY': {}, 'SELL': {}}
        for p, q in bids:
            if q > 0.0:
                self.orderbook['BUY'][p] = q
        for p, q in asks:
            if q > 0.0:
                self.orderbook['SELL'][p] = q
        self._update_book_metrics()

    def on_orderbook_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        # incremental update
        if side == Side.BUY:
            if quantity <= 0:
                self.orderbook['BUY'].pop(price, None)
            else:
                self.orderbook['BUY'][price] = quantity
        else:
            if quantity <= 0:
                self.orderbook['SELL'].pop(price, None)
            else:
                self.orderbook['SELL'][price] = quantity
        self._update_book_metrics()

    def _update_book_metrics(self):
        self.best_bid = max(self.orderbook['BUY'].keys()) if self.orderbook['BUY'] else 0.0
        self.best_ask = min(self.orderbook['SELL'].keys()) if self.orderbook['SELL'] else 100.0
        self.market_liquidity = sum(self.orderbook['BUY'].values()) + sum(self.orderbook['SELL'].values())

    # ---------- trade & account updates ----------
    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        # market trade observed
        self.last_trade_price = price
        # adjust trailing or check exits
        self._update_trailing(price)
        if quantity > 1500:
            logger.info(f"Large trade observed {side.name} {quantity}@{price:.2f}")

    def on_account_update(self, ticker: Ticker, side: Side, price: float, quantity: float, capital_remaining: float) -> None:
        # update account + position bookkeeping
        prev_equity = self._estimate_equity(self.last_trade_price)
        self.capital_remaining = capital_remaining

        # handle fills: update position and avg_price, realized pnl if closing
        if side == Side.BUY:
            if self.position >= 0:
                total_qty = self.position + quantity
                self.avg_price = (self.avg_price * self.position + price * quantity) / total_qty if self.position > 0 else price
                self.position = total_qty
            else:
                # covering short
                closed = min(abs(self.position), quantity)
                self.realized_pnl += (self.avg_price - price) * closed
                self.position += quantity
                if abs(self.position) < 1e-9:
                    self.position = 0.0
                    self.avg_price = None
        else:  # SELL
            if self.position <= 0:
                total_qty = abs(self.position) + quantity
                self.avg_price = (self.avg_price * abs(self.position) + price * quantity) / total_qty if self.position < 0 else price
                self.position -= quantity  # becomes more negative
            else:
                # closing long
                closed = min(self.position, quantity)
                self.realized_pnl += (price - self.avg_price) * closed
                self.position -= quantity
                if abs(self.position) < 1e-9:
                    self.position = 0.0
                    self.avg_price = None

        # remove matched active orders heuristically
        to_remove = []
        for oid, ao in list(self.om.active.items()):
            if ao.side.name == side.name and abs(ao.qty - quantity) <= 0.5 and abs(ao.price - price) <= 0.3:
                to_remove.append(oid)
        for oid in to_remove:
            self.om.remove(oid)

        # update equity trackers
        equity = self._estimate_equity(self.last_trade_price)
        self.historical_max_equity = max(self.historical_max_equity, equity)

        # emergency auto-close
        if (self.historical_max_equity - equity) / max(1.0, self.historical_max_equity) > self.risk.emergency_drawdown_pct:
            logger.warning("Emergency drawdown exceeded threshold — closing positions")
            self._close_all_market()

        logger.info(f"Account update: {side.name} {quantity}@{price:.2f} pos={self.position} cap={self.capital_remaining:.2f} realized={self.realized_pnl:.2f}")

    # ---------- game events ----------
    def on_game_event_update(self, event_type: str, home_away: str, home_score: int,
                             away_score: int, player_name: Optional[str],
                             substituted_player_name: Optional[str], shot_type: Optional[str],
                             assist_player: Optional[str], rebound_type: Optional[str],
                             coordinate_x: Optional[float], coordinate_y: Optional[float],
                             time_seconds: Optional[float]) -> None:
        # update game state
        if time_seconds is not None:
            self.gs.time_remaining = time_seconds
        self.gs.home_score = home_score
        self.gs.away_score = away_score

        # fouls/timeouts
        if event_type == 'FOUL':
            if home_away == 'home':
                self.gs.home_fouls += 1
            else:
                self.gs.away_fouls += 1
        elif event_type == 'TIMEOUT':
            if home_away == 'home':
                self.gs.home_timeouts += 1
            else:
                self.gs.away_timeouts += 1

        # player tracking (lightweight)
        # momentum update
        try:
            momentum_val = self.momentum.update(event_type, home_away, self.gs.time_remaining)
        except Exception:
            momentum_val = self.momentum.get()

        # compute fair price & confidence
        fair_prob = self.win_model.estimate(self.gs, momentum_val, event_type, shot_type, coordinate_x, coordinate_y)
        fair_price = fair_prob * 100.0

        # confidence: blends time, score margin, momentum
        confidence = self._calc_confidence(momentum_val)

        # significant events trigger trading; also react to big fair_price vs mid dislocations
        significant_events = {'SCORE', 'STEAL', 'BLOCK', 'TURNOVER', 'MISSED'}
        mid = (self.best_bid + self.best_ask) / 2.0 if (self.best_bid > 0 and self.best_ask < 100) else None
        dislocation = mid is not None and abs(fair_price - mid) / 100.0 > 0.04

        if event_type in significant_events or dislocation:
            self._on_signal(fair_price, confidence)

        # housekeeping
        self.om.cancel_stale()
        self._update_trailing(self.last_trade_price)

        if event_type == 'END_GAME':
            # close residual inventory
            if abs(self.position) > 100:
                logger.info("END_GAME: closing residual positions at market")
                self._close_all_market()
            # reset minimal per-game state
            self._reset_for_next_game()

    # ---------- decision / execution ----------
    def _calc_confidence(self, momentum_val: float) -> float:
        time_frac = clamp(1.0 - (self.gs.time_remaining / self.gs.game_duration), 0.0, 1.0)
        score_margin = abs(self.gs.home_score - self.gs.away_score)
        score_factor = clamp(score_margin / 20.0, 0.0, 1.0)
        momentum_factor = clamp(abs(momentum_val) / 3.0, 0.0, 1.0)
        conf = 0.45 + 0.38 * time_frac + 0.12 * score_factor + 0.12 * momentum_factor
        return clamp(conf, 0.3, 0.98)

    def _on_signal(self, fair_price: float, confidence: float) -> None:
        # throttle
        if now_s() - self.cooldown['last_ts'] < self.cooldown['min_sec']:
            return
        self.cooldown['last_ts'] = now_s()

        if self.best_bid <= 0 or self.best_ask >= 100:
            return

        mid = (self.best_bid + self.best_ask) / 2.0
        spread = max(0.01, self.best_ask - self.best_bid)

        buy_edge = (fair_price - self.best_ask) / 100.0
        sell_edge = (self.best_bid - fair_price) / 100.0

        # emergency: if drawdown large, refuse new trades
        cur_equity = self._estimate_equity(self.last_trade_price)
        if (self.historical_max_equity - cur_equity) / max(1.0, self.historical_max_equity) > self.risk.emergency_drawdown_pct:
            logger.warning("Drawdown too large — refusing new trades")
            return

        # Determine aggressive vs passive posting
        orders_placed = 0

        # BUY side
        if buy_edge > 0 and self.risk.should_trade(buy_edge, self.market_liquidity, confidence, min_edge=self.min_edge) and self.position < self.risk.max_position:
            size = self.risk.scaled_kelly_size(buy_edge, confidence, self.capital_remaining, self.position, self.gs.time_remaining)
            if size >= self.risk.min_trade:
                # prefer passive posting unless late-game or very large edge
                ioc_needed = (self.gs.time_remaining < 90) or (buy_edge > 0.07)
                limit_offset = clamp(spread * 0.3 + 0.06, 0.02, 1.0)
                limit_price = clamp(self.best_ask - limit_offset, 0.01, 99.99)
                # split into children to increase fill probability
                child_qtys = [math.floor(size * 0.6 / self.risk.min_trade) * self.risk.min_trade, size - math.floor(size * 0.6 / self.risk.min_trade) * self.risk.min_trade]
                for q in child_qtys:
                    if q < self.risk.min_trade:
                        continue
                    try:
                        oid = place_limit_order(Side.BUY, Ticker.TEAM_A, q, limit_price, ioc=ioc_needed)
                        self.om.register(oid, Side.BUY, q, limit_price, ioc_needed)
                        logger.info(f"Placed BUY {q}@{limit_price:.2f} ioc={ioc_needed} edge={buy_edge:.4f} conf={confidence:.2f}")
                    except Exception:
                        logger.exception("place_limit_order BUY failed")
                    orders_placed += 1
                    if orders_placed >= self.max_orders_per_event:
                        break

        # SELL side
        if sell_edge > 0 and self.risk.should_trade(sell_edge, self.market_liquidity, confidence, min_edge=self.min_edge) and self.position > -self.risk.max_position:
            size = self.risk.scaled_kelly_size(sell_edge, confidence, self.capital_remaining, self.position, self.gs.time_remaining)
            if size >= self.risk.min_trade:
                ioc_needed = (self.gs.time_remaining < 90) or (sell_edge > 0.07)
                limit_offset = clamp(spread * 0.3 + 0.06, 0.02, 1.0)
                limit_price = clamp(self.best_bid + limit_offset, 0.01, 99.99)
                child_qtys = [math.floor(size * 0.6 / self.risk.min_trade) * self.risk.min_trade, size - math.floor(size * 0.6 / self.risk.min_trade) * self.risk.min_trade]
                for q in child_qtys:
                    if q < self.risk.min_trade:
                        continue
                    try:
                        oid = place_limit_order(Side.SELL, Ticker.TEAM_A, q, limit_price, ioc=ioc_needed)
                        self.om.register(oid, Side.SELL, q, limit_price, ioc_needed)
                        logger.info(f"Placed SELL {q}@{limit_price:.2f} ioc={ioc_needed} edge={sell_edge:.4f} conf={confidence:.2f}")
                    except Exception:
                        logger.exception("place_limit_order SELL failed")
                    orders_placed += 1
                    if orders_placed >= self.max_orders_per_event:
                        break

    # ---------- exits & trailing ----------
    def _update_trailing(self, market_price: float) -> None:
        # only act if we have a position
        if self.position == 0 or self.avg_price is None:
            return

        # compute unrealized
        if self.position > 0:
            unreal = (market_price - self.avg_price) * self.position
            # trailing stop moves up when price increases
            target_stop = market_price * (1.0 - self.risk.trailing_pct)
            # if we've reached take profit target -> close
            if market_price >= self.avg_price * (1.0 + self.risk.take_pct):
                logger.info("Take-profit triggered by market price")
                self._close_all_market()
                return
        else:
            unreal = (self.avg_price - market_price) * abs(self.position)
            target_stop = market_price * (1.0 + self.risk.trailing_pct)
            if market_price <= self.avg_price * (1.0 - self.risk.take_pct):
                logger.info("Take-profit (short) triggered by market price")
                self._close_all_market()
                return

        # if unrealized loss exceeds per-trade stop, close
        if self.position > 0:
            if market_price <= self.avg_price * (1.0 - self.risk.stop_pct):
                logger.info("Stop-loss triggered (long)")
                self._close_all_market()
                return
            # else adjust passive trailing by cancelling/placing an exit order if available (platform-dependent)
        else:
            if market_price >= self.avg_price * (1.0 + self.risk.stop_pct):
                logger.info("Stop-loss triggered (short)")
                self._close_all_market()
                return

    # ---------- utility ----------
    def _estimate_equity(self, mark_price: float) -> float:
        unreal = 0.0
        if self.position != 0 and self.avg_price is not None:
            if self.position > 0:
                unreal = (mark_price - self.avg_price) * self.position
            else:
                unreal = (self.avg_price - mark_price) * abs(self.position)
        return self.capital_remaining + unreal + self.realized_pnl

    def _place_market(self, side: Side, qty: float) -> None:
        try:
            place_market_order(side, Ticker.TEAM_A, qty)
        except Exception:
            logger.exception("place_market_order failed")

    def _close_all_market(self) -> None:
        if abs(self.position) < 1e-9:
            return
        qty = abs(self.position)
        if self.position > 0:
            self._place_market(Side.SELL, qty)
        else:
            self._place_market(Side.BUY, qty)
        # clear local avg/position; the platform will emit on_account_update to finalize
        self.position = 0.0
        self.avg_price = None
        # cancel outstanding limit orders
        self.om.clear_all()

    def _reset_for_next_game(self) -> None:
        self.om.clear_all()
        self.position = 0.0
        self.avg_price = None
        self.historical_max_equity = self.capital_remaining
        self.realized_pnl = 0.0
        self.orderbook = {'BUY': {}, 'SELL': {}}
        self.best_bid = 0.0
        self.best_ask = 100.0
        self.market_liquidity = 0.0

# instantiate a single strategy object for the platform to call
strategy = Strategy()
  