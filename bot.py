"""CRT signal bot. Sends Telegram alerts only. Places no trades. OANDA data only.

Flow per pair and CRT timeframe (daily, 4H):
1. Find a CRT range: candle 1 high/low (CRT H / CRT L), the model, and a sweep that closed back inside.
2. MSS on the lower timeframe (daily CRT: 1H, 4H CRT: 15M).
3. Alert with limit entry on the retest, stop, target and RR.
4. The higher timeframe bias of the market itself is shown on the alert.

Run:  python bot.py                  (normal run)
      python bot.py test             (sends a test message)
      python bot.py compare EURUSD   (prints bid / mid / ask candles to match TradingView)
"""
import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import requests

# ----------------------------------------------------------------- CONFIG
CONFIG = {
    # OANDA instruments are built from these names, e.g. EURUSD -> EUR_USD
    "pairs": ["XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "AUDUSD",
              "USDCAD", "NZDUSD", "EURJPY", "EURGBP", "AUDJPY", "NZDJPY", "USDCHF", "CADJPY"],
    # CRT timeframe -> lower timeframe used for the MSS
    "crt_timeframes": {"1D": "1H", "4H": "15M"},
    # "inside" = sweep candle must close back inside the CRT range
    # "wick"   = a wick beyond the level is enough
    "sweep_confirm": "inside",
    # CRT models the bot may alert on. All four:
    # ["2 candle", "3 candle", "Inside bar", "Multiple candle"]
    "models": ["3 candle"],
    # Rules from the Rowdy FX book:
    # sweep candle must close in the trade direction (down-close for a sell)
    "require_sweep_candle_direction": True,
    # candle 1 body must be at least this share of its range (long body, small wicks)
    "min_body_ratio": 0.5,
    # candle 1 must also be LONG: its range must be at least this multiple of the average
    # range of the 14 candles before it. 0 turns the size rule off.
    "min_range_vs_avg": 1.0,
    # Skip entry alerts whose RR is below this. RR is measured if you enter on a
    # retest of the broken MSS level, with stop at the sweep and target at the
    # opposite CRT level. Set 0 to turn the filter off.
    "min_rr": 2.0,
    # Higher timeframe bias of each market itself:
    # "struct" = daily swing structure (higher highs/lows = bullish, lower = bearish)
    # "week"   = direction of the last closed weekly candle
    # "ma"     = last daily close above/below the 50-day average
    # "none"   = no bias shown
    "bias_mode": "struct",
    # False = scanner mode: the bias is shown on every alert (agrees / against) but does not block it.
    # True  = alerts only fire in the direction of the bias.
    "bias_filter": False,
    # stop: "extreme" = deepest sweep point, "protected" = last swing before the break
    "stop_mode": "extreme",
    "max_between": 5,       # max candles between candle 1 and the sweep candle
    "lookback_sweeps": 2,   # how many recent CRT candles may be the sweep candle
    "swing_n": 2,           # bars each side for a swing high/low
    "alert_on_sweep": True,  # V2: send provisional alert immediately after CRT candle 2 closes
    "confirm_on_either": True,  # MSS OR CISD can trigger the entry alert
    "model1_enabled": True,
    # Higher-timeframe context for confluence: Daily CRT -> Weekly; 4H CRT -> Daily.
    "key_level_timeframes": {"1D": "1W", "4H": "1D"},
    "key_levels_enabled": True,
    "key_level_swing_n": 2,
    "key_level_max_age_bars": 80,
    "key_level_near_atr": 0.35,
    "key_level_displacement_atr": 0.8,
    "tz": "America/New_York",  # daily candle closes 17:00 in this zone (bot logic, do not change)
    # Time zone for the times shown in alerts and charts. Examples: "UTC", "America/New_York", "Africa/Lagos".
    # Set the same zone on your TradingView chart so the times match.
    "display_tz": "America/New_York",
    "oanda_host": "api-fxpractice.oanda.com",  # live account: api-fxtrade.oanda.com
    # Price type of the candles: M = mid, B = bid, A = ask.
    # Run "compare EURUSD" and match one candle against TradingView to see which one it uses.
    "oanda_price": "M",
}

STATE_FILE = "state_v2.json"
AGG = {"open": "first", "high": "max", "low": "min", "close": "last"}
DELTA = {
    "15M": pd.Timedelta(minutes=15),
    "1H": pd.Timedelta(hours=1),
    "4H": pd.Timedelta(hours=4),
    "1D": pd.Timedelta(days=1),
    "1W": pd.Timedelta(days=7),
}
TF_NAME = {"1D": "Daily", "4H": "4H", "1H": "1H", "15M": "15M"}
# Stop buffer beyond the stop level (about 1.5 pips). Price units.
STOP_BUFFER = {"EURUSD": 0.00015, "GBPUSD": 0.00020, "USDJPY": 0.015, "GBPJPY": 0.030,
               "AUDUSD": 0.00015, "USDCAD": 0.00020, "NZDUSD": 0.00020,
               "XAUUSD": 0.50, "XAGUSD": 0.05, "EURJPY": 0.025, "EURGBP": 0.00015,
               "AUDJPY": 0.030, "NZDJPY": 0.035, "USDCHF": 0.00020, "CADJPY": 0.035}


# ------------------------------------------------------------------- DATA
PRICE_NAME = {"M": "mid", "B": "bid", "A": "ask"}


def oanda_get(inst, params):
    """Fetch OANDA candles. Retries 3 times and reports OANDA's own error text."""
    headers = {"Authorization": f"Bearer {os.environ['OANDA_TOKEN']}"}
    url = f"https://{CONFIG['oanda_host']}/v3/instruments/{inst}/candles"
    last = ""
    for attempt in range(3):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=30)
            if r.ok:
                return r.json()["candles"]
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:
            last = str(e)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(last)


def fetch_oanda(pair, gran="H1", price=None):
    """OANDA candles (gran H1 or M15). Index = New York clock, no timezone.

    The newest candle may still be open. drop_forming() removes it where needed.
    """
    if not os.environ.get("OANDA_TOKEN"):
        return None
    price = price or CONFIG["oanda_price"]
    key = PRICE_NAME[price]
    try:
        candles = oanda_get(f"{pair[:3]}_{pair[3:]}",
                            {"granularity": gran, "count": 3000, "price": price})
    except Exception as e:
        print(f"  OANDA error {pair} {gran}: {e}")
        return None
    rows = [
        (c["time"], float(c[key]["o"]), float(c[key]["h"]),
         float(c[key]["l"]), float(c[key]["c"]))
        for c in candles
        if key in c
    ]
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time")
    df.index = df.index.tz_convert(CONFIG["tz"]).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Reject malformed candles before they can generate signals.
    if df.empty or not np.isfinite(df[["open", "high", "low", "close"]].to_numpy()).all():
        return None
    if (df.high < df.low).any() or (df.high < df[["open", "close"]].max(axis=1)).any() or (df.low > df[["open", "close"]].min(axis=1)).any():
        print(f"  invalid OHLC data for {pair}")
        return None
    return df


def fetch_oanda_1h(pair):
    return fetch_oanda(pair, "H1")


def fetch_pair(pair, gran="H1"):
    """Returns (dataframe or None, source label). OANDA only: no other source is used."""
    df = fetch_oanda(pair, gran)
    return df, f"OANDA {PRICE_NAME[CONFIG['oanda_price']]} prices"


def resample(df, tf):
    """Build 1H, 4H or daily candles from finer data, aligned to the 17:00 New York close."""
    if tf == "15M":
        return df
    if tf == "1H":
        step = df.index.to_series().diff().median()
        if pd.isna(step) or step >= pd.Timedelta(hours=1):
            return df
        return df.resample("1h").agg(AGG).dropna()
    if tf == "4H":
        r = df.resample("4h", offset="1h")  # 01,05,09,13,17,21
    else:
        r = df.resample("24h", offset="17h")  # 17:00 to 17:00 (24h, not 1D: pandas 3 ignores offset on 1D)
    return r.agg(AGG).dropna()


def drop_forming(df, tf, now):
    """Remove the last candle if it is still open."""
    if len(df) and df.index[-1] + DELTA[tf] > now:
        return df.iloc[:-1]
    return df


# ------------------------------------------------------------------- BIAS
def week_key(ts):
    """Monday that starts the trading week (week opens Sunday 17:00 New York)."""
    k = ts + pd.Timedelta(hours=7)
    return (k - pd.Timedelta(days=k.weekday())).normalize()


def confirmed_swings(df, n=2):
    """Return confirmed pivot highs/lows as (position, price)."""
    highs, lows = [], []
    hi, lo = df.high.to_numpy(), df.low.to_numpy()
    for k in range(n, len(df)-n):
        if hi[k] > hi[k-n:k].max() and hi[k] > hi[k+1:k+n+1].max():
            highs.append((k, float(hi[k])))
        if lo[k] < lo[k-n:k].min() and lo[k] < lo[k+1:k+n+1].min():
            lows.append((k, float(lo[k])))
    return highs, lows


def resample_weekly(df):
    """Build completed trading weeks from the 17:00 New York trading-day boundary."""
    if df.empty:
        return df.copy()
    daily = resample(df, "1D")
    if daily.empty:
        return daily
    keys = [week_key(t) for t in daily.index]
    weekly = daily.groupby(keys).agg(AGG)
    weekly.index = pd.DatetimeIndex(weekly.index)
    return weekly


def _atr_value(df, period=14):
    if len(df) < 2:
        return float((df.high - df.low).median()) if len(df) else 0.0
    prev = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - prev).abs(), (df.low - prev).abs()], axis=1).max(axis=1)
    value = float(tr.tail(period).median())
    return value if np.isfinite(value) and value > 0 else float((df.high - df.low).tail(period).median())


def detect_key_levels(df, timeframe, source):
    """Mechanical, confirmed-candle ICT/structure zones. Returns price zones and MSnR context.

    OB = last opposing candle before ATR-sized displacement closing through a confirmed swing.
    BB = an OB invalidated by a close through its distal edge, treated as a flipped zone.
    MB = a valid OB subsequently revisited and rejected in its original direction.
    FVG = standard three-candle wick imbalance. Swing levels use confirmed pivots.
    """
    if df is None or len(df) < 12:
        return {"zones": [], "structure": "insufficient data", "timeframe": timeframe}
    d = df.tail(CONFIG["key_level_max_age_bars"]).copy()
    atr = _atr_value(d)
    if not atr or not np.isfinite(atr):
        return {"zones": [], "structure": "unavailable", "timeframe": timeframe}
    highs, lows = confirmed_swings(d, CONFIG["key_level_swing_n"])
    zones = []
    n = CONFIG["key_level_swing_n"]
    # Confirmed swing levels.
    for pos, price in highs[-8:]:
        zones.append({"type": "Swing High", "side": "bearish", "low": price, "high": price,
                      "time": d.index[pos], "source": source, "weight": 1})
    for pos, price in lows[-8:]:
        zones.append({"type": "Swing Low", "side": "bullish", "low": price, "high": price,
                      "time": d.index[pos], "source": source, "weight": 1})
    # FVGs. Only completed candles are supplied by caller.
    for i in range(2, len(d)):
        a, c = d.iloc[i-2], d.iloc[i]
        if float(c.low) > float(a.high):
            # Ignore fully filled bullish gaps; partially filled gaps remain relevant.
            later = d.iloc[i+1:]
            fully_filled = (not later.empty and float(later.low.min()) <= float(a.high))
            if not fully_filled:
                zones.append({"type": "FVG", "side": "bullish", "low": float(a.high), "high": float(c.low),
                              "time": d.index[i], "source": source, "weight": 2})
        elif float(c.high) < float(a.low):
            later = d.iloc[i+1:]
            fully_filled = (not later.empty and float(later.high.max()) >= float(a.low))
            if not fully_filled:
                zones.append({"type": "FVG", "side": "bearish", "low": float(c.high), "high": float(a.low),
                              "time": d.index[i], "source": source, "weight": 2})
    # BOS displacement and originating order block.
    pivot_highs = {pos: price for pos, price in highs}
    pivot_lows = {pos: price for pos, price in lows}
    obs = []
    for i in range(max(n + 1, 2), len(d)):
        row = d.iloc[i]
        body = abs(float(row.close) - float(row.open))
        if body < atr * CONFIG["key_level_displacement_atr"]:
            continue
        prior_highs = [(k, v) for k, v in pivot_highs.items() if k < i-n and k >= i-30]
        prior_lows = [(k, v) for k, v in pivot_lows.items() if k < i-n and k >= i-30]
        bullish_bos = bool(prior_highs and row.close > max(v for _, v in prior_highs))
        bearish_bos = bool(prior_lows and row.close < min(v for _, v in prior_lows))
        side = "bullish" if bullish_bos else "bearish" if bearish_bos else None
        if not side:
            continue
        for j in range(i-1, max(i-6, -1), -1):
            candle = d.iloc[j]
            opposing = (side == "bullish" and candle.close < candle.open) or (side == "bearish" and candle.close > candle.open)
            if opposing:
                z = {"type": "OB", "side": side, "low": float(candle.low), "high": float(candle.high),
                     "time": d.index[j], "source": source, "weight": 2, "origin_pos": j}
                zones.append(z); obs.append(z)
                break
    # Derive breaker and mitigation states from each detected OB.
    for ob in obs:
        j = ob["origin_pos"]
        later = d.iloc[j+1:]
        if later.empty:
            continue
        if ob["side"] == "bullish":
            failed = later[later.close < ob["low"]]
            if not failed.empty:
                ob["invalidated"] = True
                t = failed.index[0]
                zones.append({"type": "BB", "side": "bearish", "low": ob["low"], "high": ob["high"],
                              "time": t, "source": source, "weight": 2})
            else:
                revisits = later[(later.low <= ob["high"]) & (later.high >= ob["low"]) & (later.close > ob["high"])]
                if not revisits.empty:
                    zones.append({"type": "MB", "side": "bullish", "low": ob["low"], "high": ob["high"],
                                  "time": revisits.index[-1], "source": source, "weight": 1})
        else:
            failed = later[later.close > ob["high"]]
            if not failed.empty:
                ob["invalidated"] = True
                t = failed.index[0]
                zones.append({"type": "BB", "side": "bullish", "low": ob["low"], "high": ob["high"],
                              "time": t, "source": source, "weight": 2})
            else:
                revisits = later[(later.high >= ob["low"]) & (later.low <= ob["high"]) & (later.close < ob["low"])]
                if not revisits.empty:
                    zones.append({"type": "MB", "side": "bearish", "low": ob["low"], "high": ob["high"],
                                  "time": revisits.index[-1], "source": source, "weight": 1})
    # Market structure and support/resistance from repeated swing reactions.
    structure = "mixed/unclear"
    if len(highs) >= 2 and len(lows) >= 2:
        if highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1]: structure = "bullish (HH + HL)"
        elif highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1]: structure = "bearish (LH + LL)"
    pivots = [(p, v, "resistance") for p, v in highs] + [(p, v, "support") for p, v in lows]
    tol = max(atr * 0.25, 1e-9)
    for kind in ("support", "resistance"):
        vals = [(p, v) for p, v, k in pivots if k == kind]
        clusters = []
        for pos, val in vals:
            match = next((c for c in clusters if abs(c["level"] - val) <= tol), None)
            if match:
                match["values"].append(val); match["positions"].append(pos)
                match["level"] = float(np.mean(match["values"]))
            else:
                clusters.append({"level": val, "values": [val], "positions": [pos]})
        for c in clusters:
            if len(c["values"]) >= 2:
                zones.append({"type": "MSnR " + kind.title(), "side": "bullish" if kind == "support" else "bearish",
                              "low": c["level"]-tol, "high": c["level"]+tol,
                              "time": d.index[max(c["positions"])], "source": source, "weight": 2})
    # Keep recent zones only and remove duplicate records of the same type/side/price.
    unique, seen = [], set()
    for z in zones:
        if z.get("invalidated"):
            continue
        key = (z["type"], z["side"], round(z["low"] / max(atr*0.05, 1e-9)), round(z["high"] / max(atr*0.05, 1e-9)))
        if key not in seen:
            seen.add(key); unique.append(z)
    return {"zones": unique[-60:], "structure": structure, "timeframe": timeframe, "atr": atr}


def assess_confluence(setup, level_sets, pair):
    """Score independent price clusters; overlapping labels at one price count once."""
    lo, hi = float(setup["L"]), float(setup["H"])
    sweep = setup.get("sweep_extreme")
    if sweep is None:
        sweep = lo if setup["direction"] == "buy" else hi
    sweep_lo, sweep_hi = (min(lo, sweep), max(lo, sweep)) if setup["direction"] == "buy" else (min(hi, sweep), max(hi, sweep))
    direction = setup["direction"]
    candidates = []
    for levels in level_sets:
        atr = levels.get("atr", 0.0)
        near = max(atr * CONFIG["key_level_near_atr"], abs(hi-lo)*0.08, 1e-9)
        for z in levels.get("zones", []):
            zl, zh = float(z["low"]), float(z["high"])
            overlaps_crt = zl <= hi and zh >= lo
            overlaps_sweep = zl <= sweep_hi and zh >= sweep_lo
            distance = max(zl-hi, lo-zh, 0.0)
            if not (overlaps_crt or overlaps_sweep or distance <= near):
                continue
            aligned = z["side"] == ("bullish" if direction == "buy" else "bearish")
            candidates.append({**z, "aligned": aligned, "distance": distance,
                               "relation": "overlaps CRT/sweep" if (overlaps_crt or overlaps_sweep) else "near CRT"})
    # Merge overlapping zones into price clusters so OB+FVG at the same price is not counted twice.
    clusters = []
    for z in sorted(candidates, key=lambda x: (x["low"], x["high"])):
        found = next((c for c in clusters if z["low"] <= c["high"] and z["high"] >= c["low"]), None)
        if found:
            found["low"] = min(found["low"], z["low"]); found["high"] = max(found["high"], z["high"])
            found["items"].append(z)
        else:
            clusters.append({"low": z["low"], "high": z["high"], "items": [z]})
    supporting, opposing = [], []
    score = 0
    for c in clusters:
        aligned_items = [x for x in c["items"] if x["aligned"]]
        opposed_items = [x for x in c["items"] if not x["aligned"]]
        # One independent price cluster contributes at most 2 points.
        if aligned_items:
            score += min(2, max(int(x.get("weight", 1)) for x in aligned_items))
            supporting.append(c)
        if opposed_items:
            opposing.append(c)
    # Opposing nearby clusters reduce, but never erase, a valid CRT signal.
    net = max(0, score - len(opposing))
    rating = "Strong" if net >= 4 else "Moderate" if net >= 2 else "Low/none"
    def describe(c):
        names = sorted({f"{x['type']} ({x['source']})" for x in c["items"]})
        return f"{', '.join(names)} [{fmt(pair, c['low'])}-{fmt(pair, c['high'])}]"
    structures = [f"{x['timeframe']} structure: {x['structure']}" for x in level_sets]
    return {"score": net, "raw_support": score, "rating": rating,
            "supporting": [describe(c) for c in supporting[:8]],
            "opposing": [describe(c) for c in opposing[:8]],
            "structures": structures,
            "zones": [x for c in clusters for x in c["items"]]}


def bias_from_daily(daily, mode, now):
    """Combine overall daily structure with the latest confirmed structural leg."""
    if mode != "struct":
        if mode == "ma" and len(daily) >= 50:
            return 1 if daily.close.iloc[-1] > daily.close.iloc[-50:].mean() else -1
        if mode == "week":
            d = daily.iloc[-60:]
            if d.empty: return 0
            weekly = d.groupby([week_key(t) for t in d.index]).agg(AGG)
            closed = weekly[weekly.index < week_key(now)]
            if closed.empty: return 0
            w = closed.iloc[-1]
            return 1 if w.close > w.open else -1
        return 0
    d = daily.iloc[-120:]
    highs, lows = confirmed_swings(d, 2)
    if len(highs) < 2 or len(lows) < 2:
        return 0
    overall = 1 if highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1] else -1 if highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1] else 0
    events = [(i, 'H') for i, _ in highs] + [(i, 'L') for i, _ in lows]
    events.sort()
    latest_leg = 0
    if events:
        latest_leg = 1 if events[-1][1] == 'L' else -1
    # Overall trend has priority; latest leg is explicitly reported when it disagrees.
    return overall if overall else latest_leg


def mss_stop(ltf, direction, mss, mode, buffer=0.0):
    """Stop price. 'extreme' = deepest sweep point. 'protected' = last swing
    low (high) before the break, if there is one. A small buffer goes beyond it."""
    sg = 1 if direction == "buy" else -1
    stop = mss["extreme"]
    if mode == "protected":
        n = CONFIG["swing_n"]
        lo = ltf.low.values if sg == 1 else -ltf.high.values
        p, q = mss["p"], mss["q"]
        for k in range(q - 1, p, -1):
            if k - n < 0 or k + n > q:
                continue
            if lo[k] < lo[k - n : k].min() and lo[k] < lo[k + 1 : k + n + 1].min():
                stop = lo[k] * sg
                break
    return float(stop - sg * buffer)


def pair_bias(df, now):
    mode = CONFIG["bias_mode"]
    if mode == "none": return None, ""
    daily = drop_forming(resample(df, "1D"), "1D", now)
    b = bias_from_daily(daily, mode, now)
    overall = {1:"bullish", -1:"bearish", 0:"mixed/neutral"}[b]
    highs, lows = confirmed_swings(daily.iloc[-120:], 2) if len(daily) else ([], [])
    leg = "unclear"
    if highs or lows:
        events = [(i,'high') for i,_ in highs] + [(i,'low') for i,_ in lows]
        events.sort()
        leg = "bullish (last confirmed pivot low)" if events[-1][1] == 'low' else "bearish (last confirmed pivot high)"
    return b, f"overall trend: {overall}; latest structural leg: {leg}"


def bias_note(b, text, direction):
    if b is None: return ""
    agrees = (b == 1) == (direction == "buy") if b else None
    relation = "AGREES" if agrees else "CONFLICTS" if agrees is False else "NEUTRAL"
    return f"{text}; {relation} with {direction} setup"


def directions_for(b):
    return {None: {"buy", "sell"}, 1: {"buy"}, -1: {"sell"}, 0: set()}[b]


def find_setup(c, i):
    """Candle i is the sweep candle. Look back for candle 1 (the CRT range).

    Models (book definitions):
    - 3 candle:  candle 2 sweeps and closes back inside, still short of the 50% line.
                 Candle 3 is the move.
    - 2 candle:  candle 2 sweeps and already closed past the 50% line.
    - Inside bar: candle 2 sits fully inside candle 1, candle 3 sweeps.
    - Multiple candle: several candles close inside, then one sweeps.
    """
    s = c.iloc[i]
    # widest range first, so an inside bar is judged against its mother candle
    for m in range(CONFIG["max_between"] + 1, 0, -1):
        j = i - m
        if j < 0:
            continue
        c1 = c.iloc[j]
        H, L = c1.high, c1.low
        if H <= L:
            continue
        ratio = abs(c1.close - c1.open) / (H - L)
        if ratio < CONFIG["min_body_ratio"]:
            continue
        prev = c.iloc[max(0, j - 14) : j]
        avg_rng = float((prev.high - prev.low).mean()) if len(prev) >= 5 else 0.0
        size = (H - L) / avg_rng if avg_rng > 0 else 99.0
        if CONFIG["min_range_vs_avg"] > 0 and size < CONFIG["min_range_vs_avg"]:
            continue
        between = c.iloc[j + 1 : i]
        if len(between) and not ((between.close <= H) & (between.close >= L)).all():
            continue

        closes_inside = L <= s.close <= H
        need_close = CONFIG["sweep_confirm"] == "inside"
        if s.low < L and s.high <= H and (closes_inside or not need_close):
            direction = "buy"
        elif s.high > H and s.low >= L and (closes_inside or not need_close):
            direction = "sell"
        else:
            continue
        buy = direction == "buy"
        dir_ok = bool(s.close > s.open) if buy else bool(s.close < s.open)
        if CONFIG["require_sweep_candle_direction"] and not dir_ok:
            continue

        mid = (H + L) / 2
        if m == 1:
            past_mid = s.close >= mid if buy else s.close <= mid
            model = "2 candle" if past_mid else "3 candle"
        elif m == 2:
            b = between.iloc[0]
            model = "Inside bar" if (b.high <= H and b.low >= L) else "Multiple candle"
        else:
            model = "Multiple candle"
        if model not in CONFIG["models"]:
            continue
        return {
            "model": model,
            "direction": direction,
            "H": float(H),
            "L": float(L),
            "c1_time": c.index[j],
            "times": list(c.index[j : i + 1]),
            "sweep_time": c.index[i],
            "c1_ratio": float(ratio),
            "c1_size": float(size),
            "dir_ok": dir_ok,
        }
    return None


def find_mss(ltf, direction, H, L, start):
    """Chronological MSS: sweep extreme first, then a close through a confirmed opposing swing."""
    if ltf.empty: return None
    n = CONFIG["swing_n"]
    buy = direction == "buy"
    pos0 = int(ltf.index.searchsorted(start))
    if pos0 >= len(ltf): return None
    # Track the deepest manipulation extreme only up to each candidate confirmation.
    for q in range(pos0 + 1, len(ltf)):
        pre = ltf.iloc[pos0:q]
        if pre.empty: continue
        p_rel = int(pre.low.to_numpy().argmin()) if buy else int(pre.high.to_numpy().argmax())
        p = pos0 + p_rel
        # Require an actual sweep beyond the CRT boundary.
        extreme = float(ltf.low.iloc[p] if buy else ltf.high.iloc[p])
        if (buy and extreme >= L) or ((not buy) and extreme <= H):
            continue
        # Find most recent confirmed pivot formed before the manipulation extreme.
        prior = ltf.iloc[:p+1]
        highs, lows = confirmed_swings(prior, n)
        candidates = [x for x in (highs if buy else lows) if x[0] < p]
        if not candidates: continue
        pivot_i, pivot_px = candidates[-1]
        level = float(pivot_px)
        broken = (ltf.close.iloc[q] > level) if buy else (ltf.close.iloc[q] < level)
        if broken:
            return {"time": ltf.index[q], "level": level, "extreme": extreme,
                    "p": p, "q": q, "pivot_index": pivot_i}
    return None


def find_cisd(ltf, direction, start):
    """Practical CISD proxy: close through the open of the last opposing candle after sweep."""
    if ltf.empty: return None
    buy = direction == "buy"
    pos = int(ltf.index.searchsorted(start))
    if pos >= len(ltf): return None
    # Start after the sweep candle; use a confirmed opposing candle's open as delivery threshold.
    for q in range(pos + 1, len(ltf)):
        segment = ltf.iloc[pos:q]
        if segment.empty: continue
        opposing = segment[(segment.close < segment.open) if buy else (segment.close > segment.open)]
        if opposing.empty: continue
        ref_time = opposing.index[-1]
        ref = float(opposing.open.iloc[-1])
        crossed = float(ltf.close.iloc[q]) > ref if buy else float(ltf.close.iloc[q]) < ref
        if crossed:
            return {"time": ltf.index[q], "level": ref, "reference_time": ref_time}
    return None


def find_model1(ltf, direction, sweep_time, crt_tf):
    """Model 1 proxy: last opposing LTF candle inside the CRT manipulation candle; wick extreme is entry."""
    if not CONFIG.get("model1_enabled", True) or ltf.empty: return None
    end = pd.Timestamp(sweep_time) + DELTA[crt_tf]
    window = ltf[(ltf.index >= pd.Timestamp(sweep_time)) & (ltf.index < end)]
    if window.empty: return None
    opposing = window[(window.close < window.open) if direction == "buy" else (window.close > window.open)]
    if opposing.empty: return None
    t = opposing.index[-1]
    c = opposing.loc[t]
    return {"time": t, "high": float(c.high), "low": float(c.low),
            "entry": float(c.low if direction == "buy" else c.high),
            "label": "Model 1"}


# ----------------------------------------------------------------- OUTPUT
def fmt(pair, x):
    if "JPY" in pair:
        d = 3
    elif pair == "XAUUSD":
        d = 2
    elif pair == "XAGUSD":
        d = 3
    else:
        d = 5
    return f"{x:.{d}f}"


def calc_rr(direction, entry, stop, target):
    sg = 1 if direction == "buy" else -1
    risk = (entry - stop) * sg
    reward = (target - entry) * sg
    return reward / risk if risk > 0 and reward > 0 else 0.0


def setup_prices(setup, mss):
    buy = setup["direction"] == "buy"
    return mss.get("stop", mss["extreme"]), (setup["H"] if buy else setup["L"])


def to_local(ts):
    """Bot candle time (New York clock) -> your clock (Lagos), no tz attached."""
    t = pd.Timestamp(ts).tz_localize(CONFIG["tz"], ambiguous=True,
                                     nonexistent="shift_forward")
    return t.tz_convert(CONFIG["display_tz"]).tz_localize(None)


def tz_label():
    z = CONFIG["display_tz"]
    return {"UTC": "UTC", "Africa/Lagos": "Lagos time (UTC+1)",
            "America/New_York": "New York time"}.get(z, z)


def local_time(ts):
    try:
        return to_local(ts).strftime("%a %d %b %H:%M")
    except Exception:
        return str(ts)


def build_message(pair, tf, ltf_tf, setup, mss, price, bias, source="", closes_at=None, cisd=None, model1=None, stage="SETUP", confluence=None):
    buy = setup["direction"] == "buy"
    lines = [f"{'BUY' if buy else 'SELL'} {pair} | {TF_NAME[tf]} CRT | {stage}",
             f"CRT H: {fmt(pair, setup['H'])} | CRT L: {fmt(pair, setup['L'])}",
             f"CRT model: {setup['model']}",
             f"Candle 1: {local_time(setup['c1_time'])}",
             f"Manipulation candle: {local_time(setup['sweep_time'])}"]
    if closes_at is not None: lines.append(f"Second candle closed: {local_time(closes_at)}")
    lines.append(f"Confirmations: MSS {'YES' if mss else 'NO'} | CISD {'YES' if cisd else 'NO'}")
    lines.append(f"Model 1: {'DETECTED' if model1 else 'not detected'}")
    if model1:
        lines.append(f"Model 1 wick-extreme entry: {fmt(pair, model1['entry'])}")
        lines.append(f"Model 1 candle: {local_time(model1['time'])}")
    chosen = mss or cisd
    if chosen:
        entry = float(chosen['level'])
        stop = float(mss.get('stop', mss['extreme'])) if mss else (float(setup['L']) if buy else float(setup['H']))
        target = float(setup['H'] if buy else setup['L'])
        rr = calc_rr(setup['direction'], entry, stop, target)
        lines += [f"Entry basis: {'MSS' if mss else 'CISD'} level {fmt(pair, entry)}",
                  f"Stop reference: {fmt(pair, stop)}", f"CRT target: {fmt(pair, target)}",
                  f"Indicative RR: {rr:.2f}", f"Price now: {fmt(pair, price)}"]
    else:
        lines.append("Provisional CRT setup. Waiting for MSS or CISD.")
    if bias: lines.append(f"Market bias: {bias}")
    if confluence:
        lines.append(f"KEY-LEVEL CONFLUENCE: {confluence['rating']} | Score {confluence['score']}")
        lines.append("Supporting: " + ("; ".join(confluence["supporting"]) if confluence["supporting"] else "none nearby"))
        lines.append("Opposing: " + ("; ".join(confluence["opposing"]) if confluence["opposing"] else "none nearby"))
        if confluence.get("structures"):
            lines.append("Structure: " + "; ".join(confluence["structures"]))
    lines.append(f"Times: {tz_label()}")
    if source: lines.append(f"Data: {source}")
    return "\n".join(lines)


def draw_candles(ax, df, x0=0, alpha=1.0):
    from matplotlib.patches import Rectangle

    for k, (o, h, l, c) in enumerate(zip(df.open, df.high, df.low, df.close), start=x0):
        col = "#26a69a" if c >= o else "#ef5350"
        ax.plot([k, k], [l, h], color=col, lw=1, zorder=2, alpha=alpha)
        body = max(abs(c - o), (h - l) * 0.02)
        ax.add_patch(Rectangle((k - 0.3, min(o, c)), 0.6, body, color=col, zorder=3, alpha=alpha))


def set_time_axis(ax, df, step):
    pos = list(range(0, len(df), step))
    ax.set_xticks(pos)
    ax.set_xticklabels([to_local(df.index[k]).strftime("%d %b\n%H:%M") for k in pos], fontsize=7)
    ax.set_xlim(-1, len(df) + 4)
    ax.grid(alpha=0.2)


def make_chart(pair, tf, ltf_tf, crt, ltf, setup, mss, forming, path, crt_live=None, cisd=None, model1=None, confluence=None):
    """Picture of what the bot sees: candles 1-3, CRT H/L, sweep, MSS."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buy = setup["direction"] == "buy"
    H, L = setup["H"], setup["L"]
    times = setup["times"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 9.5), dpi=110)

    # top: the CRT timeframe, candles numbered
    a = max(crt.index.get_loc(times[0]) - 4, 0)
    top = crt.iloc[a:]
    draw_candles(ax1, top)
    live = crt_live.iloc[len(crt):] if (crt_live is not None and len(crt_live) > len(crt)) else None
    if live is not None and len(live):
        draw_candles(ax1, live, x0=len(top), alpha=0.35)      # the candle that is still open
        ax1.text(len(top), live.high.max(), "live", ha="center", va="bottom", fontsize=8, color="gray")
    ax1.axhline(H, color="#1565c0", ls="--", lw=1)
    ax1.axhline(L, color="#6a1b9a", ls="--", lw=1)
    if confluence:
        from matplotlib.patches import Rectangle
        palette = {"bullish": "#2e7d32", "bearish": "#c62828"}
        shown = 0
        for z in confluence.get("zones", []):
            if shown >= 14: break
            zl, zh = float(z["low"]), float(z["high"])
            if zh < min(top.low.min(), L) or zl > max(top.high.max(), H): continue
            color = palette["bullish" if z["aligned"] else "bearish"]
            if abs(zh-zl) < (H-L)*0.002:
                ax1.axhline((zl+zh)/2, color=color, alpha=0.65, lw=0.9, ls=":")
            else:
                ax1.axhspan(zl, zh, color=color, alpha=0.09, zorder=0)
            label = f"{z['type']} {z['source']}"
            ax1.text(len(top) + 0.15, (zl + zh) / 2, label, fontsize=6, color=color,
                     va="center", alpha=0.9, clip_on=True)
            shown += 1
    ax1.text(len(top) + 1.5, H, " CRT H", color="#1565c0", fontsize=8, va="center")
    ax1.text(len(top) + 1.5, L, " CRT L", color="#6a1b9a", fontsize=8, va="center")
    rng = H - L
    for k, t in enumerate(times):
        x = top.index.get_loc(t)
        ax1.text(x, top.high.iloc[x] + rng * 0.04, str(k + 1), ha="center",
                 fontsize=11, fontweight="bold", color="black")
    sx = top.index.get_loc(times[-1])
    ext = top.low.iloc[sx] if buy else top.high.iloc[sx]
    ax1.plot([sx], [ext], marker="x", color="black", ms=8, zorder=5)
    ax1.set_ylim(min(L, top.low.min()) - rng * 0.15, max(H, top.high.max()) + rng * 0.2)
    note = " (sweep candle still open)" if forming else ""
    ax1.set_title(f"{'BUY' if buy else 'SELL'} {pair} | {TF_NAME[tf]} CRT ({setup['model']}){note} | {tz_label()}", fontsize=10)
    set_time_axis(ax1, top, max(len(top) // 6, 1))

    # bottom: lower timeframe, sweep and MSS
    start = int(ltf.index.searchsorted(setup["sweep_time"]))
    bot = ltf.iloc[max(start - 12, 0):]
    if len(bot) > 110:
        bot = bot.iloc[-110:]
    if len(bot):
        draw_candles(ax2, bot)
        swept, swept_name = (L, "CRT L") if buy else (H, "CRT H")
        ax2.axhline(swept, color="#6a1b9a" if buy else "#1565c0", ls="--", lw=1)
        ax2.text(len(bot) + 0.5, swept, f" {swept_name}", fontsize=8, va="center")
        if model1:
            ax2.axhline(model1["entry"], color="#8e24aa", ls="-.", lw=1.4)
            ax2.text(0, model1["entry"], " MODEL 1 wick entry", color="#8e24aa", fontsize=8, va="bottom")
            if model1["time"] in bot.index:
                mi = bot.index.get_loc(model1["time"])
                ax2.annotate("MODEL 1", xy=(mi, model1["entry"]), xytext=(mi, model1["entry"]),
                             fontsize=9, color="#8e24aa", ha="center")
        if cisd:
            ax2.axhline(cisd["level"], color="#00897b", ls="--", lw=1.2)
            ax2.text(0, cisd["level"], " CISD level", color="#00897b", fontsize=8, va="bottom")
        if mss:
            ax2.axhline(mss["level"], color="#ef6c00", ls=":", lw=1.2)
            ax2.text(0, mss["level"], " MSS level = limit entry", color="#ef6c00", fontsize=8, va="bottom")
            stop_px = mss.get("stop", mss["extreme"])
            ax2.axhline(stop_px, color="black", ls=":", lw=1)
            ax2.text(0, stop_px, " stop", fontsize=8, va="top")
            if mss["time"] in bot.index:
                mx = bot.index.get_loc(mss["time"])
                ax2.annotate("MSS", xy=(mx, bot.close.iloc[mx]), xytext=(mx, mss["level"]),
                             ha="center", fontsize=9, color="#ef6c00",
                             arrowprops=dict(arrowstyle="->", color="#ef6c00"))
        set_time_axis(ax2, bot, max(len(bot) // 6, 1))
        ax2.set_title(f"{ltf_tf} view ({tz_label()})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def send(text, photo=None):
    tok = os.environ.get("TELEGRAM_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print("[no Telegram keys] " + text)
        return False
    if photo:
        try:
            with open(photo, "rb") as f:
                r = requests.post(
                    f"https://api.telegram.org/bot{tok}/sendPhoto",
                    data={"chat_id": chat, "caption": text[:1000]},
                    files={"photo": f},
                    timeout=60,
                )
            if r.ok:
                return True
        except Exception as e:
            print(f"  photo error: {e}")
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            json={"chat_id": chat, "text": text},
            timeout=20,
        )
        return r.ok
    except Exception as e:
        print(f"  telegram error: {e}")
        return False


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {"sent": {}, "setups": {}}


def save_state(state, now):
    cutoff = (now - pd.Timedelta(days=30)).isoformat()
    state["sent"] = {k: v for k, v in state["sent"].items() if v >= cutoff}
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=1)


# -------------------------------------------------------------------- RUN
def alert(pair, tf, ltf_tf, crt, ltf, setup, mss, price, bias, source, now,
          crt_live=None, cisd=None, model1=None, stage="SETUP", confluence=None):
    msg = build_message(pair, tf, ltf_tf, setup, mss, price, bias, source,
                        cisd=cisd, model1=model1, stage=stage, confluence=confluence)
    photo = None
    try:
        path = os.path.join(tempfile.gettempdir(), "crt_chart_v2.png")
        photo = make_chart(pair, tf, ltf_tf, crt, ltf, setup, mss, False, path,
                           crt_live, cisd=cisd, model1=model1, confluence=confluence)
    except Exception as e:
        print(f"  chart error: {e}")
    return send(msg, photo)


def run():
    now = pd.Timestamp.now(tz=CONFIG["tz"]).tz_localize(None)
    state = load_state()
    state.setdefault("setups", {})
    need15 = "15M" in CONFIG["crt_timeframes"].values()
    failed = []
    for pair in CONFIG["pairs"]:
        df, source = fetch_pair(pair, "H1")
        df15 = fetch_pair(pair, "M15")[0] if (need15 and df is not None) else None
        if df is None or (need15 and df15 is None):
            failed.append(pair); print(f"{pair}: no OANDA data, skipped"); continue
        b, bias_txt = pair_bias(df, now)
        dirs = {"buy", "sell"}  # bias is contextual, not a hard direction filter
        price = float((df15 if df15 is not None else df).close.iloc[-1])
        for tf, ltf_tf in CONFIG["crt_timeframes"].items():
            base = df15 if ltf_tf == "15M" else df
            crt_all = resample(df, tf)
            crt = drop_forming(crt_all, tf, now)
            ltf = drop_forming(resample(base, ltf_tf), ltf_tf, now)
            if len(crt) < 20 or len(ltf) < 30: continue
            level_sets = []
            if CONFIG.get("key_levels_enabled", True):
                htf_name = CONFIG["key_level_timeframes"].get(tf)
                if htf_name == "1W":
                    htf_df = drop_forming(resample_weekly(df), "1W", now) if len(df) else df.iloc[:0]
                elif htf_name:
                    htf_df = drop_forming(resample(df, htf_name), htf_name, now)
                else:
                    htf_df = df.iloc[:0]
                if htf_name and len(htf_df) >= 12:
                    level_sets.append(detect_key_levels(htf_df, htf_name, htf_name))
                if len(crt) >= 12:
                    level_sets.append(detect_key_levels(crt, tf, tf))
            # Search recent completed sweep candles. A setup alert is sent on candle-2 close.
            for i in range(max(1, len(crt)-CONFIG["lookback_sweeps"]), len(crt)):
                setup = find_setup(crt, i)
                if not setup or setup["direction"] not in dirs: continue
                sweep_bar_for_levels = crt.loc[setup["sweep_time"]]
                setup["sweep_extreme"] = float(sweep_bar_for_levels.low if setup["direction"] == "buy" else sweep_bar_for_levels.high)
                confluence = assess_confluence(setup, level_sets, pair) if level_sets else None
                key = f"{pair}|{tf}|{setup['c1_time']}|{setup['direction']}"
                btxt = bias_note(b, bias_txt, setup["direction"])
                rec = state["setups"].setdefault(key, {"created": now.isoformat(), "sent": {}})
                # Invalidate if the manipulation extreme is decisively breached later.
                later = ltf[ltf.index > setup["sweep_time"]]
                sweep_bar = crt.loc[setup["sweep_time"]]
                sweep_extreme = float(sweep_bar.low if setup["direction"] == "buy" else sweep_bar.high)
                invalid = (not later.empty and (later.low.min() < sweep_extreme if setup["direction"] == "buy" else later.high.max() > sweep_extreme))
                if invalid:
                    if not rec["sent"].get("invalid"):
                        if send(f"CRT SETUP INVALIDATED | {pair} {tf} | {setup['direction'].upper()} | manipulation boundary breached."):
                            rec["sent"]["invalid"] = now.isoformat()
                    continue
                model1 = find_model1(ltf, setup["direction"], setup["sweep_time"], tf)
                # Stage 1: immediate provisional CRT notification after candle 2 has closed.
                if not rec["sent"].get("setup"):
                    if alert(pair, tf, ltf_tf, crt, ltf, setup, None, price, btxt, source, now,
                             crt_all, model1=model1, stage="INITIAL CRT SETUP", confluence=confluence):
                        rec["sent"]["setup"] = now.isoformat()
                        if model1: rec["sent"]["model1_initial"] = now.isoformat()
                mss = find_mss(ltf, setup["direction"], setup["H"], setup["L"], setup["sweep_time"])
                cisd = find_cisd(ltf, setup["direction"], setup["sweep_time"])
                if mss:
                    mss["stop"] = mss_stop(ltf, setup["direction"], mss, CONFIG["stop_mode"], STOP_BUFFER.get(pair, 0.0))
                triggered = bool(mss or cisd)
                # A first qualifying MSS or CISD is sufficient. No Model 1 requirement.
                if triggered and not rec["sent"].get("entry"):
                    if alert(pair, tf, ltf_tf, crt, ltf, setup, mss, price, btxt, source, now,
                             crt_all, cisd=cisd, model1=model1, stage="ENTRY CONFIRMATION", confluence=confluence):
                        rec["sent"]["entry"] = now.isoformat()
                        rec["entry_basis"] = "MSS" if mss else "CISD"
                # Send one later update if Model 1 becomes identifiable after entry alert.
                if model1 and rec.get("sent", {}).get("setup") and not rec["sent"].get("model1_initial") and not rec["sent"].get("model1_update"):
                    if alert(pair, tf, ltf_tf, crt, ltf, setup, mss, price, btxt, source, now,
                             crt_all, cisd=cisd, model1=model1, stage="MODEL 1 UPDATE", confluence=confluence):
                        rec["sent"]["model1_update"] = now.isoformat()
                # Update when the alternate confirmation arrives later.
                if mss and cisd and rec.get("sent", {}).get("entry") and not rec["sent"].get("both_update"):
                    if alert(pair, tf, ltf_tf, crt, ltf, setup, mss, price, btxt, source, now,
                             crt_all, cisd=cisd, model1=model1, stage="BOTH CONFIRMATIONS", confluence=confluence):
                        rec["sent"]["both_update"] = now.isoformat()
            print(f"{pair} {tf}: checked")
    if failed:
        last = state.get("warned")
        if len(failed) >= 3 and (not last or pd.Timestamp(last) < now - pd.Timedelta(hours=6)):
            if send("DATA PROBLEM: no OANDA data for " + ", ".join(failed) + ". Check the OANDA_TOKEN secret."):
                state["warned"] = now.isoformat()
    cutoff = (now - pd.Timedelta(days=45)).isoformat()
    state["setups"] = {k:v for k,v in state["setups"].items() if v.get("created", cutoff) >= cutoff}
    save_state(state, now)



def backtest_frame(crt_df, ltf_df, pair, tf, horizon=100):
    """Simple historical signal audit. Entry is confirmation level; stop is sweep extreme; target is opposite CRT edge."""
    trades = []
    for i in range(1, len(crt_df)):
        setup = find_setup(crt_df, i)
        if not setup: continue
        mss = find_mss(ltf_df, setup["direction"], setup["H"], setup["L"], setup["sweep_time"])
        cisd = find_cisd(ltf_df, setup["direction"], setup["sweep_time"])
        if not (mss or cisd): continue
        chosen = mss or cisd
        entry = float(chosen["level"])
        stop = float(mss["extreme"] if mss else (setup["L"] if setup["direction"] == "buy" else setup["H"]))
        target = float(setup["H"] if setup["direction"] == "buy" else setup["L"])
        t0 = chosen["time"]
        future = ltf_df[ltf_df.index > t0].iloc[:horizon]
        outcome = "open"
        exit_px = float(future.close.iloc[-1]) if not future.empty else entry
        for _, candle in future.iterrows():
            stop_hit = candle.low <= stop if setup["direction"] == "buy" else candle.high >= stop
            target_hit = candle.high >= target if setup["direction"] == "buy" else candle.low <= target
            if stop_hit and target_hit:
                outcome = "ambiguous_same_candle"; break
            if stop_hit:
                outcome = "loss"; exit_px = stop; break
            if target_hit:
                outcome = "win"; exit_px = target; break
        risk = abs(entry-stop)
        reward = abs(target-entry)
        rr = reward/risk if risk else 0.0
        trades.append({"pair":pair,"timeframe":tf,"time":str(t0),"direction":setup["direction"],
                       "confirmation":"MSS" if mss else "CISD","entry":entry,"stop":stop,
                       "target":target,"rr":rr,"outcome":outcome,"exit":exit_px})
    decided=[x for x in trades if x["outcome"] in ("win","loss")]
    wins=sum(x["outcome"]=="win" for x in decided); losses=len(decided)-wins
    gross_profit=sum(x["rr"] for x in decided if x["outcome"]=="win")
    gross_loss=sum(1 for x in decided if x["outcome"]=="loss")
    summary={"signals":len(trades),"decided":len(decided),"wins":wins,"losses":losses,
             "win_rate":(wins/len(decided)*100 if decided else 0),
             "profit_factor_R":(gross_profit/gross_loss if gross_loss else None),
             "open_or_ambiguous":len(trades)-len(decided)}
    return summary, trades


def compare(pair):
    """Last closed 4H candles under bid, mid and ask. Match one against TradingView."""
    now = pd.Timestamp.now(tz=CONFIG["tz"]).tz_localize(None)
    frames = {}
    for code, name in PRICE_NAME.items():
        d = fetch_oanda(pair, "H1", code)
        if d is not None:
            frames[name] = drop_forming(resample(d, "4H"), "4H", now).iloc[-3:]
    if not frames:
        return f"No OANDA data for {pair}. Check the OANDA_TOKEN secret."
    out = [f"{pair}: last 3 closed 4H candles, {tz_label()}.",
           "Find the same candle on TradingView and see which row matches O H L C.", ""]
    ref = next(iter(frames.values()))
    for t in ref.index:
        out.append(f"Candle opened {to_local(t):%a %d %b %H:%M}")
        for name in ("bid", "mid", "ask"):
            f = frames.get(name)
            if f is not None and t in f.index:
                r = f.loc[t]
                out.append(f"  {name}: O {fmt(pair, r.open)}  H {fmt(pair, r.high)}  L {fmt(pair, r.low)}  C {fmt(pair, r.close)}")
        out.append("")
    out.append(f"The bot now uses: {PRICE_NAME[CONFIG['oanda_price']]}. Change oanda_price in bot.py to B, M or A if another row matches.")
    return "\n".join(out)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "test":
        ok = send("CRT bot connected. Telegram works.")
        print("sent" if ok else "FAILED: check TELEGRAM_TOKEN and TELEGRAM_CHAT_ID")
    elif mode == "compare":
        text = compare((sys.argv[2] if len(sys.argv) > 2 else "EURUSD").upper())
        print(text)
        send(text)
    elif mode == "backtest":
        pair = (sys.argv[2] if len(sys.argv) > 2 else "EURUSD").upper()
        tf = (sys.argv[3] if len(sys.argv) > 3 else "4H").upper()
        df, _ = fetch_pair(pair, "H1")
        if df is None:
            print("No OANDA data. Check OANDA_TOKEN.")
        else:
            ltf_tf = CONFIG["crt_timeframes"].get(tf)
            if not ltf_tf:
                print("Timeframe must be 1D or 4H.")
            else:
                ltf_base = fetch_pair(pair, "M15")[0] if ltf_tf == "15M" else df
                summary, trades = backtest_frame(drop_forming(resample(df, tf), tf, pd.Timestamp.now(tz=CONFIG["tz"]).tz_localize(None)),
                                                 drop_forming(resample(ltf_base, ltf_tf), ltf_tf, pd.Timestamp.now(tz=CONFIG["tz"]).tz_localize(None)), pair, tf)
                print(json.dumps({"summary":summary,"trades":trades}, indent=2))
    else:
        run()
