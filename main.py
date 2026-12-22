"""Breadth-gated cross-sectional momentum rotation for bars-replay/v1.

Edge: equal-weight buy-and-hold is fully exposed to all seven names in every
tape. This bot (1) concentrates in the strongest names when breadth confirms a
broad risk-on tape, and (2) parks most capital in cash when breadth is narrow
or negative, so it can beat buy-and-hold by avoidance in down tapes and by
concentration in up tapes. Fee-aware hysteresis stops churn: targets only
move when they differ from current weights by more than the round-trip cost
band. Deterministic: no clock, network, or randomness.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

HIST = {}          # symbol -> list of closes (floats, scaled)
PEAK_EQ = [0.0]
ENTRY_PEAK = {}    # symbol -> highest close since position opened
SEQ = [-1]


def ema(vals, span):
    if not vals:
        return 0.0
    k = 2.0 / (span + 1.0)
    out = vals[0]
    for v in vals[1:]:
        out += k * (v - out)
    return out


def realised_vol(closes, n=24):
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(max(1, len(closes) - n), len(closes))
            if closes[i - 1] > 0 and closes[i] > 0]
    if len(rets) < 3:
        return 0.01
    mu = sum(rets) / len(rets)
    var = sum((r - mu) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.0015)


def momentum(closes, lookback):
    if len(closes) <= lookback or closes[-1 - lookback] <= 0:
        return 0.0
    return math.log(closes[-1] / closes[-1 - lookback])


def score_symbol(closes):
    """Vol-normalised multi-horizon momentum plus EMA trend confirmation."""
    vol = realised_vol(closes)
    n = len(closes)
    parts = []
    for lb, w in ((4, 0.35), (12, 0.40), (24, 0.25)):
        if n > lb:
            parts.append((w, momentum(closes, lb) / (vol * math.sqrt(lb))))
    if not parts:
        return 0.0
    tw = sum(w for w, _ in parts)
    mom = sum(w * v for w, v in parts) / tw
    fast, slow = ema(closes[-30:], 8), ema(closes[-40:], 24)
    trend = 0.6 if fast > slow else -0.6
    # Penalise chasing a vertical bar: fills happen at next open.
    stretch = momentum(closes, 3) / (vol * math.sqrt(3)) if n > 3 else 0.0
    chase = max(0.0, stretch - 2.0) * 0.35
    return mom + trend - chase


def target_weights(state):
    syms = [s for s in sorted(HIST) if len(HIST[s]) >= 5]
    if not syms:
        return {}
    scores = {s: score_symbol(HIST[s]) for s in syms}
    breadth = sum(1 for s in syms if momentum(HIST[s], min(12, len(HIST[s]) - 1)) > 0) / len(syms)
    majors = [s for s in ("SOL", "WETH") if s in HIST and len(HIST[s]) >= 5]
    majors_up = majors and all(ema(HIST[s][-30:], 8) > ema(HIST[s][-40:], 24) for s in majors)
    if breadth >= 0.70 and majors_up:
        gross = 0.94
    elif breadth >= 0.55:
        gross = 0.55
    elif breadth >= 0.40:
        gross = 0.22
    else:
        gross = 0.08  # probe sleeve: keeps trade count alive, small bleed
    # Drawdown governor.
    eq = state.equity / 1e6
    PEAK_EQ[0] = max(PEAK_EQ[0], eq)
    if PEAK_EQ[0] > 0:
        dd = 1.0 - eq / PEAK_EQ[0]
        if dd > 0.08:
            gross = min(gross, 0.15)
        elif dd > 0.05:
            gross *= 0.55
    ranked = sorted(syms, key=lambda s: (-scores[s], s))
    picks = [s for s in ranked[:4] if scores[s] > 0.25] or ranked[:2]
    weights = {}
    raw = {s: max(scores[s] + 0.8, 0.15) for s in picks}
    total = sum(raw.values())
    for s in picks:
        weights[s] = min(gross * raw[s] / total, 0.245)
    return weights


def on_batch(state, batch):
    SEQ[0] = state.seq
    for bar in batch.get("bars", []):
        HIST.setdefault(bar["symbol"], []).append(int(bar["c"]) / 1e9)
    if state.warming_up:
        return []
    # Trailing stop check every bar: exit a name 7% below its post-entry peak.
    orders = []
    stopped = set()
    for sym, holding in sorted(state.positions.items()):
        closes = HIST.get(sym, [])
        if not closes:
            continue
        ENTRY_PEAK[sym] = max(ENTRY_PEAK.get(sym, closes[-1]), closes[-1])
        if closes[-1] < ENTRY_PEAK[sym] * 0.93 and len(closes) >= 6:
            orders.append({"side": "sell", "symbol": sym, "qty": holding.qty,
                           "max_slippage_bps": 90})
            stopped.add(sym)
            ENTRY_PEAK.pop(sym, None)
    if orders:
        return orders
    if state.seq % 4 != 3 and state.seq >= 8:
        return []  # rebalance every 4 bars (early bars: act sooner)
    targets = target_weights(state)
    if not targets:
        return []
    equity = max(state.equity, 1)
    sells, buys = [], []
    cash_left = state.cash
    for sym in sorted(set(list(targets) + list(state.positions))):
        holding = state.positions.get(sym)
        cur_val = state.value(sym, holding.qty) if holding else 0
        cur_w = cur_val / equity
        tgt_w = targets.get(sym, 0.0)
        tgt_w = cur_w + (tgt_w - cur_w) * 0.55  # partial adjustment: halve turnover/fees
        if abs(tgt_w - cur_w) < 0.035:
            continue  # fee-aware no-trade band
        if tgt_w < cur_w and holding:
            frac = min(1.0, (cur_w - tgt_w) / max(cur_w, 1e-9))
            qty = int(holding.qty * frac)
            if qty > 0:
                sells.append({"side": "sell", "symbol": sym, "qty": qty,
                              "max_slippage_bps": 90})
        elif tgt_w > cur_w:
            notional = int(equity * (tgt_w - cur_w))
            notional = min(notional, cash_left)
            # Depth-aware: skip if modelled impact alone eats the edge.
            try:
                if state.impact_bps(sym, notional) > 30:
                    notional //= 2
            except Exception:
                pass
            if notional >= 1_000_000:
                cash_left -= notional
                buys.append({"side": "buy", "symbol": sym,
                             "notional_quote_units": notional,
                             "max_slippage_bps": 90})
                ENTRY_PEAK[sym] = HIST[sym][-1]
    # Sells first; buys sized against current cash (sell proceeds don't fund
    # same-reply buys in this harness).
    return (sells + buys)[:16]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
