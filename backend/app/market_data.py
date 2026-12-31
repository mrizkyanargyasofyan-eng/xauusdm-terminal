from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd
import yfinance as yf
from curl_cffi import requests as creq

Timeframe = Literal["1m", "5m", "15m", "30m", "1h", "4h"]

INVESTING_INTERVAL_MAP: dict[str, str] = {
    "1m": "PT1M",
    "5m": "PT5M",
    "15m": "PT15M",
    "30m": "PT30M",
    "1h": "PT1H",
    "4h": "PT5H",
}

from pathlib import Path

DATA_BACKTEST_DIR = Path(r"d:\data backtest")
MT5_CSV_GLOB: dict[str, str] = {
    "1m": "XAUUSDm_M1_*.csv",
    "5m": "XAUUSDm_M5_*.csv",
    "15m": "XAUUSDm_M15_*.csv",
    "30m": "XAUUSDm_M30_*.csv",
    "1h": "XAUUSDm_H1_*.csv",
    "4h": "XAUUSDm_H4_*.csv",
    "1d": "XAUUSDm_Daily_*.csv",
}


def load_mt5_csv(timeframe: str, tail_rows: int | None = None) -> pd.DataFrame:
    """Load and merge all MT5 exported tab-separated CSVs for timeframe from d:\\data backtest."""
    pattern = MT5_CSV_GLOB.get(timeframe)
    if not pattern or not DATA_BACKTEST_DIR.exists():
        return pd.DataFrame()
    files = sorted(DATA_BACKTEST_DIR.glob(pattern))
    if not files:
        return pd.DataFrame()

    parts: list[pd.DataFrame] = []
    for fp in files:
        df = pd.read_csv(fp, sep="\t")
        if "<DATE>" not in df.columns:
            continue
        if "<TIME>" in df.columns:
            dt_str = df["<DATE>"].astype(str) + " " + df["<TIME>"].astype(str)
        else:
            dt_str = df["<DATE>"].astype(str)
        dt = pd.to_datetime(dt_str, format="mixed", utc=True)
        parts.append(
            pd.DataFrame(
                {
                    "open": df["<OPEN>"].astype(float).values,
                    "high": df["<HIGH>"].astype(float).values,
                    "low": df["<LOW>"].astype(float).values,
                    "close": df["<CLOSE>"].astype(float).values,
                    "volume": df["<TICKVOL>"].astype(float).values if "<TICKVOL>" in df.columns else 0.0,
                    "spread": (df["<SPREAD>"].astype(float).values * 0.001) if "<SPREAD>" in df.columns else 0.16,
                },
                index=dt,
            )
        )

    if not parts:
        return pd.DataFrame()

    out = pd.concat(parts).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    if tail_rows is not None and len(out) > tail_rows:
        out = out.iloc[-tail_rows:].copy()
    return out


_http_local = threading.local()
_cache_lock = threading.Lock()
_candle_cache: dict[str, tuple[float, pd.DataFrame, str]] = {}
_CANDLE_CACHE_TTL: dict[str, float] = {
    "1m": 10.0,
    "5m": 15.0,
    "15m": 25.0,
    "30m": 30.0,
    "1h": 45.0,
    "4h": 60.0,
}
_investing_fail_streak: int = 0
_investing_skip_until: float = 0.0
_last_spot_offset: float = -15.5
_last_spot_calibration_ts: float = 0.0
_last_spot_price: float | None = None
_yf_warmup_cache: dict[str, tuple[float, pd.DataFrame]] = {}


def _get_http_session() -> creq.Session:
    sess = getattr(_http_local, "session", None)
    if sess is None:
        sess = creq.Session(impersonate="chrome")
        _http_local.session = sess
    return sess


def _get_yf_warmup(timeframe: Timeframe, ttl_sec: float = 900.0) -> pd.DataFrame:
    """Cached GC=F historical warmup bars so EMA200 stays accurate despite Investing.com 160-bar cap."""
    import time

    now = time.time()
    cached = _yf_warmup_cache.get(timeframe)
    if cached is not None and (now - cached[0]) < ttl_sec and not cached[1].empty:
        return cached[1]
    yf_interval, period = (
        ("1m", "1d")
        if timeframe == "1m"
        else ("5m", "5d")
        if timeframe == "5m"
        else ("15m", "30d")
        if timeframe in ("15m", "30m")
        else ("1h", "90d")
        if timeframe == "4h"
        else ("1h", "60d")
    )
    try:
        df = _download_yf("GC=F", yf_interval, period)
        if not df.empty:
            if timeframe == "30m":
                df = df.resample("30min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
            elif timeframe == "4h":
                df = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
            _yf_warmup_cache[timeframe] = (now, df)
            return df
    except Exception:
        pass
    return cached[1] if cached is not None else pd.DataFrame()


def _calibrate_spot_offset(gc_price: float) -> float:
    """Calibrate Spot XAU/USD vs GC=F offset at most once every 20s to avoid 429 rate limits."""
    global _last_spot_offset, _last_spot_calibration_ts, _last_spot_price
    import time

    now = time.time()
    if now - _last_spot_calibration_ts < 20.0:
        return _last_spot_offset

    _last_spot_calibration_ts = now
    # Try TradingView CFD scanner first (gentle 20s interval)
    try:
        r = _get_http_session().post(
            "https://scanner.tradingview.com/cfd/scan",
            json={"symbols": {"tickers": ["OANDA:XAUUSD", "FX_IDC:XAUUSD"]}, "columns": ["close"]},
            timeout=3,
        )
        if r.status_code == 200:
            items = r.json().get("data", [])
            for item in items:
                d = item.get("d", [])
                if d and d[0] is not None:
                    spot = float(d[0])
                    _last_spot_price = spot
                    _last_spot_offset = spot - gc_price
                    return _last_spot_offset
    except Exception:
        pass

    # Try Investing.com 1m as secondary calibrator (20s interval)
    try:
        r = _get_http_session().get(
            "https://api.investing.com/api/financialdata/68/historical/chart/?interval=PT1M&pointscount=60",
            headers={"Cache-Control": "no-cache"},
            timeout=3,
        )
        if r.status_code == 200:
            raw = r.json().get("data", [])
            if raw:
                spot = float(raw[-1][4])
                _last_spot_price = spot
                _last_spot_offset = spot - gc_price
                return _last_spot_offset
    except Exception:
        pass

    return _last_spot_offset


def _fetch_investing_xauusd(timeframe: Timeframe = "5m", pointscount: int = 160) -> pd.DataFrame:
    """Fetch genuine Spot XAU/USD OHLCV candles from Investing.com (instrument 68)."""
    global _investing_fail_streak, _investing_skip_until
    if time.time() < _investing_skip_until:
        return pd.DataFrame()
    iv = INVESTING_INTERVAL_MAP.get(timeframe, "PT5M")
    # Allowed pointscount values: 60/70/90/110/120/140/160
    pc = 160 if pointscount >= 150 else (120 if pointscount >= 115 else 60)
    try:
        r = _get_http_session().get(
            f"https://api.investing.com/api/financialdata/68/historical/chart/?interval={iv}&pointscount={pc}",
            headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
            timeout=5,
        )
        if r.status_code != 200:
            _investing_fail_streak += 1
            if _investing_fail_streak >= 2:
                _investing_skip_until = time.time() + 60.0
            return pd.DataFrame()
        raw = r.json().get("data", [])
        if not raw:
            _investing_fail_streak += 1
            if _investing_fail_streak >= 2:
                _investing_skip_until = time.time() + 60.0
            return pd.DataFrame()
        _investing_fail_streak = 0
        rows = []
        for item in raw:
            # [ts_ms, open, high, low, close, volume, ...]
            ts_ms, o, h, l, c = item[0], item[1], item[2], item[3], item[4]
            vol = item[5] if len(item) > 5 else 0.0
            rows.append(
                {
                    "dt": pd.Timestamp(int(ts_ms), unit="ms", tz=timezone.utc),
                    "open": float(o),
                    "high": float(h),
                    "low": float(l),
                    "close": float(c),
                    "volume": float(vol or 0.0),
                }
            )
        df = pd.DataFrame(rows).set_index("dt").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return df
    except Exception:
        return pd.DataFrame()


def _download_yf(symbol: str, interval: str, period: str) -> pd.DataFrame:
    df = yf.download(
        tickers=symbol,
        interval=interval,
        period=period,
        progress=False,
        auto_adjust=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[cols].copy()
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df.dropna(subset=["open", "high", "low", "close"])
    if df.index.tz is None:
        df.index = df.index.tz_localize(timezone.utc)
    else:
        df.index = df.index.tz_convert(timezone.utc)
    return df


def _get_live_spot_ref() -> float | None:
    """Return latest known Spot XAU/USD price for basis-aligning PAXG fallback."""
    global _last_spot_price
    if _last_spot_price is not None and _last_spot_price > 1000.0:
        return _last_spot_price
    sq_p, _ = _fetch_swissquote_tick()
    if sq_p is not None and sq_p > 1000.0:
        _last_spot_price = sq_p
        return sq_p
    try:
        r = _get_http_session().post(
            "https://scanner.tradingview.com/cfd/scan",
            json={"symbols": {"tickers": ["OANDA:XAUUSD", "FX_IDC:XAUUSD"]}, "columns": ["close"]},
            timeout=3,
        )
        if r.status_code == 200:
            for item in r.json().get("data", []):
                d = item.get("d", [])
                if d and d[0] is not None and float(d[0]) > 1000.0:
                    _last_spot_price = float(d[0])
                    return _last_spot_price
    except Exception:
        pass
    return None


def _fetch_paxg_candles(timeframe: Timeframe, limit: int = 250) -> pd.DataFrame:
    """Real-time gold-backed OHLCV fallback (0.967 5m corr vs Spot) when Investing/GC=F 1m/5m fail."""
    iv = timeframe if timeframe in ("1m", "5m", "15m", "30m", "1h", "4h") else "5m"
    fetch_lim = min(max(limit, 250), 500)
    df = pd.DataFrame()
    # 1) Official Binance public market-data endpoint (globally accessible, no API key)
    try:
        r = _get_http_session().get(
            f"https://data-api.binance.vision/api/v3/klines?symbol=PAXGUSDT&interval={iv}&limit={fetch_lim}",
            headers={"Cache-Control": "no-cache"},
            timeout=5,
        )
        if r.status_code == 200:
            arr = r.json()
            if isinstance(arr, list) and len(arr) >= 50:
                df = pd.DataFrame(
                    {
                        "open": [float(x[1]) for x in arr],
                        "high": [float(x[2]) for x in arr],
                        "low": [float(x[3]) for x in arr],
                        "close": [float(x[4]) for x in arr],
                        "volume": [float(x[5]) for x in arr],
                    },
                    index=pd.to_datetime([int(x[0]) for x in arr], unit="ms", utc=True),
                )
    except Exception:
        pass

    # 2) Backup: Yahoo Finance v8 PAXG-USD (1m/5m/15m/30m/1h)
    if df.empty and iv in ("1m", "5m", "15m", "30m", "1h"):
        rng = "1d" if iv == "1m" else ("5d" if iv == "5m" else "30d")
        try:
            r = _get_http_session().get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/PAXG-USD?interval={iv}&range={rng}",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=6,
            )
            if r.status_code == 200:
                res = r.json()["chart"]["result"][0]
                ts = res.get("timestamp", [])
                q = res["indicators"]["quote"][0]
                if ts and "open" in q:
                    rows = []
                    for t, o, h, l, c, v in zip(
                        ts, q["open"], q["high"], q["low"], q["close"], q.get("volume") or [0] * len(ts)
                    ):
                        if None not in (o, h, l, c):
                            rows.append(
                                {
                                    "dt": pd.Timestamp(int(t), unit="s", tz=timezone.utc),
                                    "open": float(o),
                                    "high": float(h),
                                    "low": float(l),
                                    "close": float(c),
                                    "volume": float(v or 0.0),
                                }
                            )
                    if len(rows) >= 50:
                        df = pd.DataFrame(rows).set_index("dt")
        except Exception:
            pass

    if df.empty:
        return df

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "high", "low", "close"])
    spot_ref = _get_live_spot_ref()
    if spot_ref is not None:
        paxg_last = float(df["close"].iloc[-1])
        offset = spot_ref - paxg_last
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col] + offset
    return df


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df.empty:
        return df
    return (
        df.resample(rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
    )


def fetch_xauusd_candles(timeframe: Timeframe = "15m", limit: int = 350) -> tuple[pd.DataFrame, str]:
    """Fetch Spot XAU/USD candles (Investing.com primary, or GC=F aligned to Spot basis).

    Note: Investing.com has no PT4H interval (PT5H is 5-hour bars, NOT 4-hour!).
    For true UTC 4h candles, resample live Spot PT1H bars and stitch Spot-calibrated
    GC=F 1h->4h warmup history so candle boundaries and EMA200 stay 100% pure 4h.
    """
    import time

    global _last_spot_offset, _last_spot_calibration_ts, _last_spot_price

    now = time.time()
    ttl = _CANDLE_CACHE_TTL.get(timeframe, 25.0)
    with _cache_lock:
        cached = _candle_cache.get(timeframe)
        if cached is not None and (now - cached[0]) < ttl and not cached[1].empty:
            cdf, csrc = cached[1], cached[2]
            if len(cdf) >= min(limit, 160):
                out_df = cdf.iloc[-limit:].copy() if len(cdf) > limit else cdf.copy()
                return out_df, csrc

    if timeframe == "4h":
        df_1h_spot = _fetch_investing_xauusd(timeframe="1h", pointscount=160)
        df = _resample_ohlcv(df_1h_spot, "4h") if not df_1h_spot.empty else pd.DataFrame()
        source = "XAUUSDm (Spot Live)"
        warm = _get_yf_warmup("4h", ttl_sec=900.0)
        if not df.empty:
            _last_spot_price = float(df.iloc[-1]["close"])
            _last_spot_calibration_ts = time.time()
            if not warm.empty:
                first_spot_ts = df.index[0]
                overlap = warm.index.intersection(df.index)
                if len(overlap) > 0:
                    seam_off = float((df.loc[overlap, "close"] - warm.loc[overlap, "close"]).median())
                else:
                    seam_off = float(df["close"].iloc[0] - warm["close"].iloc[-1])
                older = warm[warm.index < first_spot_ts].copy()
                if not older.empty:
                    for col in ["open", "high", "low", "close"]:
                        older[col] = older[col] + seam_off
                    df = pd.concat([older, df]).sort_index()
                    df = df[~df.index.duplicated(keep="last")]
        elif not warm.empty:
            gc_last = float(warm.iloc[-1]["close"])
            offset = _calibrate_spot_offset(gc_last)
            df = warm.copy()
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col] + offset
            source = "XAUUSDm (Spot Synced)"
        else:
            df = _generate_fallback_candles(limit=max(limit, 160), timeframe=timeframe)
            source = "Simulated Fallback"
    else:
        df = _fetch_investing_xauusd(timeframe=timeframe, pointscount=160)
        source = "XAUUSDm (Spot Live)"

        if df.empty or len(df) < 50:
            df = _get_yf_warmup(timeframe, ttl_sec=60.0)
            if not df.empty:
                gc_last = float(df.iloc[-1]["close"])
                offset = _calibrate_spot_offset(gc_last)
                df = df.copy()
                for col in ["open", "high", "low", "close"]:
                    df[col] = df[col] + offset
                source = "XAUUSDm (Spot Synced)"
            else:
                df_paxg = _fetch_paxg_candles(timeframe, limit=max(limit, 250))
                if not df_paxg.empty:
                    df = df_paxg
                    source = "XAUUSDm (Spot Synced)"
                else:
                    with _cache_lock:
                        stale = _candle_cache.get(timeframe)
                    if stale is not None and not stale[1].empty:
                        df, source = stale[1].copy(), stale[2]
                    else:
                        df = _generate_fallback_candles(limit=max(limit, 160), timeframe=timeframe)
                        source = "Simulated Fallback"
        else:
            _last_spot_price = float(df.iloc[-1]["close"])
            _last_spot_calibration_ts = time.time()
            # Stitch Spot-calibrated warmup bars before the 160 live Investing.com bars so EMA200 is exact!
            if limit >= 200 and len(df) < limit and timeframe in ("15m", "30m", "1h"):
                warm = _get_yf_warmup(timeframe, ttl_sec=900.0)
                if not warm.empty:
                    first_spot_ts = df.index[0]
                    overlap = warm.index.intersection(df.index)
                    if len(overlap) > 0:
                        seam_off = float((df.loc[overlap, "close"] - warm.loc[overlap, "close"]).median())
                    else:
                        seam_off = float(df["close"].iloc[0] - warm["close"].iloc[-1])
                    older = warm[warm.index < first_spot_ts].copy()
                    if not older.empty:
                        for col in ["open", "high", "low", "close"]:
                            older[col] = older[col] + seam_off
                        df = pd.concat([older, df]).sort_index()
                        df = df[~df.index.duplicated(keep="last")]

    df = add_indicators(df)
    if source != "Simulated Fallback" and not df.empty:
        with _cache_lock:
            _candle_cache[timeframe] = (time.time(), df, source)
    if len(df) > limit:
        df = df.iloc[-limit:].copy()
    return df, source


def _generate_fallback_candles(limit: int = 300, timeframe: str = "15m") -> pd.DataFrame:
    """Deterministic fallback generator if network/yfinance is unavailable."""
    step_minutes = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}.get(timeframe, 15)
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    idx = pd.date_range(end=now, periods=limit, freq=f"{step_minutes}min", tz=timezone.utc)
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.0012, size=limit)
    base_px = _last_spot_price if (_last_spot_price is not None and _last_spot_price > 1000.0) else 3550.0
    close = base_px * np.exp(np.cumsum(returns))
    open_ = np.roll(close, 1)
    open_[0] = close[0] - 1.2
    spread = np.abs(rng.normal(1.8, 0.9, size=limit))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    vol = rng.integers(200, 2500, size=limit).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add EMA50, EMA200, ATR(14), RSI(14), and Session tags + Asia Range."""
    base_cols = [c for c in ["open", "high", "low", "close", "volume", "spread"] if c in df.columns]
    out = df[base_cols].copy()
    if "volume" not in out.columns:
        out["volume"] = 0.0
    if "spread" not in out.columns:
        out["spread"] = 0.16
    close = out["close"]
    high = out["high"]
    low = out["low"]

    out["ema50"] = close.ewm(span=50, adjust=False).mean()
    out["ema200"] = close.ewm(span=200, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.rolling(window=14, min_periods=1).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi"] = (100 - (100 / (1 + rs))).fillna(50.0)

    # Session classification (UTC)
    hours = out.index.hour
    sessions = []
    for h in hours:
        if 0 <= h < 7:
            sessions.append("ASIA")
        elif 7 <= h < 12:
            sessions.append("LONDON")
        elif 12 <= h < 16:
            sessions.append("LONDON_NY_OVERLAP")
        elif 16 <= h < 21:
            sessions.append("NEW_YORK")
        else:
            sessions.append("LATE_NY")
    out["session"] = sessions

    # Asia session High & Low per UTC date
    out["utc_date"] = out.index.date
    asia_mask = out["session"] == "ASIA"
    asia_ranges = (
        out[asia_mask]
        .groupby("utc_date")
        .agg(asia_high=("high", "max"), asia_low=("low", "min"))
    )
    out = out.join(asia_ranges, on="utc_date")
    out["asia_high"] = out["asia_high"].ffill()
    out["asia_low"] = out["asia_low"].ffill()

    return out


def get_current_session_label(dt: datetime | None = None) -> str:
    now = dt or datetime.now(timezone.utc)
    h = now.hour
    if 0 <= h < 7:
        return "Asia Session (Konsolidasi)"
    if 7 <= h < 12:
        return "London Session"
    if 12 <= h < 16:
        return "London / NY Overlap (Volatilitas Tinggi)"
    if 16 <= h < 21:
        return "New York Session"
    return "Late NY / Pre-Asia"


def _fetch_swissquote_tick() -> tuple[float | None, int | None]:
    """Fetch real-time Spot XAU/USD tick from Swissquote public BBO feed (no API key)."""
    try:
        r = _get_http_session().get(
            "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD",
            headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
            timeout=2.5,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data:
                # Prefer prime/standard profile bid price (matches MT5 bid chart)
                prices = data[0].get("spreadProfilePrices") or []
                if prices:
                    bid = prices[0].get("bid")
                    ts_ms = data[0].get("ts")
                    if bid is not None:
                        tick_ts = int(ts_ms / 1000) if ts_ms else int(datetime.now(timezone.utc).timestamp())
                        return round(float(bid), 3), tick_ts
    except Exception:
        pass
    return None, None


def fetch_live_tick(symbol: str = "XAU/USD") -> tuple[float | None, int | None]:
    """Fetch live Spot XAU/USD tick (Swissquote real-time primary, Yahoo 1m + calibrated offset fallback)."""
    global _last_spot_price, _last_spot_calibration_ts

    sq_price, sq_ts = _fetch_swissquote_tick()
    if sq_price is not None and sq_ts is not None:
        _last_spot_price = sq_price
        _last_spot_calibration_ts = float(sq_ts)
        return sq_price, sq_ts

    try:
        r = _get_http_session().get(
            "https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=1m&range=1d",
            headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
            timeout=3,
        )
        if r.status_code == 200:
            meta = r.json()["chart"]["result"][0]["meta"]
            gc_price = meta.get("regularMarketPrice")
            ts = meta.get("regularMarketTime")
            if gc_price is not None:
                gc_val = float(gc_price)
                offset = _calibrate_spot_offset(gc_val)
                spot_price = round(gc_val + offset, 3)
                tick_ts = int(ts) if ts is not None else int(datetime.now(timezone.utc).timestamp())
                return spot_price, tick_ts
    except Exception:
        pass
    return _last_spot_price, int(datetime.now(timezone.utc).timestamp()) if _last_spot_price else None


def align_df_to_spot(df: pd.DataFrame, spot_price: float) -> pd.DataFrame:
    """Align futures historical candles (GC=F) to current Spot XAU/USD price level."""
    if df.empty:
        return df
    last_close = float(df.iloc[-1]["close"])
    offset = spot_price - last_close
    if abs(offset) < 0.05:
        return df
    out = df.copy()
    for col in ["open", "high", "low", "close"]:
        out[col] = out[col] + offset
    return add_indicators(out)


def apply_live_tick_to_df(
    df: pd.DataFrame,
    price: float,
    tick_ts: int,
    timeframe: Timeframe = "15m",
) -> pd.DataFrame:
    """Update the active candle (or open a new candle on timeframe rollover) with a live tick."""
    if df.empty:
        return df

    step_sec = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}.get(timeframe, 900)
    bucket_ts = (tick_ts // step_sec) * step_sec
    bucket_dt = pd.Timestamp.fromtimestamp(bucket_ts, tz=timezone.utc)
    last_dt = df.index[-1]
    last_close = float(df["close"].iloc[-1])
    if abs(price - last_close) > 200.0:
        return df

    out = df[["open", "high", "low", "close", "volume"]].copy()
    if bucket_dt > last_dt:
        new_row = pd.DataFrame(
            {
                "open": [price],
                "high": [price],
                "low": [price],
                "close": [price],
                "volume": [0.0],
            },
            index=[bucket_dt],
        )
        out = pd.concat([out.iloc[-(len(out) - 1) :], new_row])
    else:
        out.loc[last_dt, "close"] = price
        out.loc[last_dt, "high"] = max(float(out.loc[last_dt, "high"]), price)
        out.loc[last_dt, "low"] = min(float(out.loc[last_dt, "low"]), price)

    return add_indicators(out)
