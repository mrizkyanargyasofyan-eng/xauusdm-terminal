from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .market_data import (
    Timeframe,
    apply_live_tick_to_df,
    fetch_live_tick,
    fetch_xauusd_candles,
    get_current_session_label,
)
from .news_filter import get_news_guard
from .five_brains import LiveFiveBrainTracker
from .triple_edge import TRIPLE_CFG, get_live_trades_stats

_bg_task: asyncio.Task[Any] | None = None


async def _background_monitor() -> None:
    """Pantau sinyal & TP/SL otomatis di background meski tab browser ditutup."""
    global _last_live_tick
    while True:
        try:
            df_m5 = (await asyncio.to_thread(fetch_xauusd_candles, "5m", 250))[0]
            df_m15 = (await asyncio.to_thread(fetch_xauusd_candles, "15m", 320))[0]
            df_m30 = (await asyncio.to_thread(fetch_xauusd_candles, "30m", 320))[0]
            df_h1 = (await asyncio.to_thread(fetch_xauusd_candles, "1h", 320))[0]
            df_h4 = (await asyncio.to_thread(fetch_xauusd_candles, "4h", 320))[0]
            tick_price, tick_ts = await asyncio.to_thread(fetch_live_tick)
            if tick_price is not None and tick_ts is not None:
                _last_live_tick = (tick_price, tick_ts)
            elif _last_live_tick is not None:
                tick_price, tick_ts = _last_live_tick
            if tick_price is not None and tick_ts is not None:
                df_m5 = apply_live_tick_to_df(df_m5, tick_price, tick_ts, "5m")
                df_m15 = apply_live_tick_to_df(df_m15, tick_price, tick_ts, "15m")
                df_m30 = apply_live_tick_to_df(df_m30, tick_price, tick_ts, "30m")
                df_h1 = apply_live_tick_to_df(df_h1, tick_price, tick_ts, "1h")
                df_h4 = apply_live_tick_to_df(df_h4, tick_price, tick_ts, "4h")
            ng = await asyncio.to_thread(get_news_guard)
            tracker.evaluate(df_m5, df_m15, df_h1, df_h4, df_m30, news_guard=ng)
        except Exception:
            pass
        await asyncio.sleep(5.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _bg_task
    _bg_task = asyncio.create_task(_background_monitor())
    try:
        yield
    finally:
        if _bg_task is not None:
            _bg_task.cancel()


app = FastAPI(title="XAUUSDm 5-Brain Terminal", version="8.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tracker = LiveFiveBrainTracker(TRIPLE_CFG)
_last_live_tick: tuple[float, int] | None = None
REPORT_PATH = Path(__file__).resolve().parent.parent / "models" / "triple_edge_report.json"

STEP_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400}


def _build_payload(
    df_chart: pd.DataFrame,
    df_m5: pd.DataFrame,
    df_m15: pd.DataFrame,
    df_m30: pd.DataFrame,
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
    source: str,
    timeframe: str,
) -> dict[str, Any]:
    candles = []
    ema20_line = []
    ema50_line = []

    ema20_series = df_chart["close"].ewm(span=20, adjust=False).mean()
    for (ts_idx, row), e20_val in zip(df_chart.iterrows(), ema20_series.values):
        ts = int(ts_idx.timestamp())
        candles.append(
            {
                "time": ts,
                "open": round(float(row["open"]), 3),
                "high": round(float(row["high"]), 3),
                "low": round(float(row["low"]), 3),
                "close": round(float(row["close"]), 3),
                "volume": float(row.get("volume", 0.0)),
            }
        )
        ema20_line.append({"time": ts, "value": round(float(e20_val), 3)})
        ema50_line.append({"time": ts, "value": round(float(row["ema50"]), 3)})

    ng = get_news_guard()
    ev = tracker.evaluate(df_m5, df_m15, df_h1, df_h4, df_m30, news_guard=ng)

    last_row = df_chart.iloc[-1]
    prev_row = df_chart.iloc[-2] if len(df_chart) > 1 else last_row
    last_close = float(last_row["close"])
    prev_close = float(prev_row["close"])
    change = last_close - prev_close
    change_pct = (change / prev_close * 100.0) if prev_close else 0.0

    step_sec = STEP_SECONDS.get(timeframe, 300)
    now_ts = int(datetime.now(timezone.utc).timestamp())
    candle_seconds_left = step_sec - (now_ts % step_sec)

    return {
        "symbol": "XAUUSDm",
        "timeframe": timeframe,
        "source": source,
        "session_label": get_current_session_label(),
        "price": round(last_close, 3),
        "change": round(change, 2),
        "change_pct": round(change_pct, 3),
        "candle_seconds_left": candle_seconds_left,
        "server_time": now_ts,
        "candles": candles,
        "ema20": ema20_line,
        "ema50": ema50_line,
        "regime": ev["regime"],
        "session": ev["session"],
        "h4_bias": ev["h4_bias"],
        "four_tf_label": ev.get("four_tf_label", ""),
        "spread": ev["spread"],
        "max_spread": ev["max_spread"],
        "base_high": ev["base_high"],
        "base_low": ev["base_low"],
        "base_m5_high": ev.get("base_m5_high"),
        "base_m5_low": ev.get("base_m5_low"),
        "supply_zone": ev["supply_zone"],
        "demand_zone": ev["demand_zone"],
        "fvg_zone": ev["fvg_zone"],
        "signal": ev["signal"],
        "tp1": ev["tp1"],
        "tp2": ev["tp2"],
        "tp1_hit": ev["tp1_hit"],
        "aba_aba": ev["aba_aba"],
        "slots": ev.get("slots", []),
        "alerts": ev.get("alerts", []),
        "news_guard": ev.get("news_guard"),
        "open_monday_blocked": ev.get("open_monday_blocked", False),
    }


@app.get("/api/news")
def news_status() -> dict[str, Any]:
    return get_news_guard()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": "8.0-five-brains-c3-sl10"}


@app.post("/api/reset-trade")
def reset_trade() -> dict[str, Any]:
    return {"status": "disabled", "message": "Gunakan tombol Tutup Layer pada slot yang sedang berjalan."}


@app.post("/api/close-slot/{slot_id}")
def close_slot(slot_id: str) -> dict[str, Any]:
    global _last_live_tick
    tick_price, tick_ts = fetch_live_tick()
    if tick_price is not None and tick_ts is not None:
        _last_live_tick = (tick_price, tick_ts)
    elif _last_live_tick is not None:
        tick_price, _ = _last_live_tick
    else:
        df_m5, _ = fetch_xauusd_candles(timeframe="5m", limit=20)
        if df_m5.empty:
            raise HTTPException(status_code=503, detail="Harga live belum tersedia.")
        tick_price = float(df_m5["close"].iloc[-1])

    res = tracker.close_slot(slot_id, float(tick_price))
    if res is None:
        raise HTTPException(status_code=404, detail=f"Slot {slot_id.upper()} tidak sedang RUNNING.")
    return res


@app.get("/api/live-trades")
def live_trades() -> dict[str, Any]:
    return get_live_trades_stats()


@app.post("/api/live-trades/reset")
def reset_live_trades() -> dict[str, Any]:
    return {"status": "disabled", "message": "Riwayat trade live bersifat permanen."}


@app.get("/api/market")
def get_market(
    timeframe: Timeframe = Query("15m"),
    limit: int = Query(250, ge=80, le=500),
) -> dict[str, Any]:
    global _last_live_tick
    df_chart, source = fetch_xauusd_candles(timeframe=timeframe, limit=limit)
    df_m5 = df_chart if timeframe == "5m" else fetch_xauusd_candles(timeframe="5m", limit=250)[0]
    df_m15 = df_chart if timeframe == "15m" else fetch_xauusd_candles(timeframe="15m", limit=320)[0]
    df_m30 = df_chart if timeframe == "30m" else fetch_xauusd_candles(timeframe="30m", limit=320)[0]
    df_h1 = df_chart if timeframe == "1h" else fetch_xauusd_candles(timeframe="1h", limit=320)[0]
    df_h4 = df_chart if timeframe == "4h" else fetch_xauusd_candles(timeframe="4h", limit=320)[0]

    tick_price, tick_ts = fetch_live_tick()
    if tick_price is not None and tick_ts is not None:
        _last_live_tick = (tick_price, tick_ts)
    elif _last_live_tick is not None:
        tick_price, tick_ts = _last_live_tick

    if tick_price is not None and tick_ts is not None:
        df_chart = apply_live_tick_to_df(df_chart, tick_price, tick_ts, timeframe)
        df_m5 = apply_live_tick_to_df(df_m5, tick_price, tick_ts, "5m")
        df_m15 = apply_live_tick_to_df(df_m15, tick_price, tick_ts, "15m")
        df_m30 = apply_live_tick_to_df(df_m30, tick_price, tick_ts, "30m")
        df_h1 = apply_live_tick_to_df(df_h1, tick_price, tick_ts, "1h")
        df_h4 = apply_live_tick_to_df(df_h4, tick_price, tick_ts, "4h")

    return _build_payload(df_chart, df_m5, df_m15, df_m30, df_h1, df_h4, source, timeframe)


@app.get("/api/backtest")
def backtest() -> dict[str, Any]:
    if REPORT_PATH.exists():
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"error": "Report not generated yet. Run train_triple_edge.py."}


@app.websocket("/ws/stream")
async def stream_market(
    websocket: WebSocket,
    timeframe: Timeframe = "15m",
) -> None:
    global _last_live_tick
    await websocket.accept()
    try:
        df_chart, source = await asyncio.to_thread(fetch_xauusd_candles, timeframe, 250)
        df_m5 = df_chart if timeframe == "5m" else (await asyncio.to_thread(fetch_xauusd_candles, "5m", 250))[0]
        df_m15 = df_chart if timeframe == "15m" else (await asyncio.to_thread(fetch_xauusd_candles, "15m", 320))[0]
        df_m30 = df_chart if timeframe == "30m" else (await asyncio.to_thread(fetch_xauusd_candles, "30m", 320))[0]
        df_h1 = df_chart if timeframe == "1h" else (await asyncio.to_thread(fetch_xauusd_candles, "1h", 320))[0]
        df_h4 = df_chart if timeframe == "4h" else (await asyncio.to_thread(fetch_xauusd_candles, "4h", 320))[0]
        tick_count = 0

        while True:
            try:
                if tick_count > 0 and tick_count % 120 == 0:
                    new_c, new_src = await asyncio.to_thread(fetch_xauusd_candles, timeframe, 250)
                    if "Spot" in new_src:
                        df_chart, source = new_c, new_src
                    new_m5, s5 = await asyncio.to_thread(fetch_xauusd_candles, "5m", 250)
                    if "Spot" in s5:
                        df_m5 = new_m5
                    new_m15, s15 = await asyncio.to_thread(fetch_xauusd_candles, "15m", 320)
                    if "Spot" in s15:
                        df_m15 = new_m15
                    new_m30, s30 = await asyncio.to_thread(fetch_xauusd_candles, "30m", 320)
                    if "Spot" in s30:
                        df_m30 = new_m30
                    new_h1, sh1 = await asyncio.to_thread(fetch_xauusd_candles, "1h", 320)
                    if "Spot" in sh1:
                        df_h1 = new_h1
                    new_h4, sh4 = await asyncio.to_thread(fetch_xauusd_candles, "4h", 320)
                    if "Spot" in sh4:
                        df_h4 = new_h4

                tick_price, tick_ts = await asyncio.to_thread(fetch_live_tick)
                if tick_price is not None and tick_ts is not None:
                    _last_live_tick = (tick_price, tick_ts)
                elif _last_live_tick is not None:
                    tick_price, tick_ts = _last_live_tick

                if tick_price is not None and tick_ts is not None:
                    df_chart = apply_live_tick_to_df(df_chart, tick_price, tick_ts, timeframe)
                    df_m5 = apply_live_tick_to_df(df_m5, tick_price, tick_ts, "5m")
                    df_m15 = apply_live_tick_to_df(df_m15, tick_price, tick_ts, "15m")
                    df_m30 = apply_live_tick_to_df(df_m30, tick_price, tick_ts, "30m")
                    df_h1 = apply_live_tick_to_df(df_h1, tick_price, tick_ts, "1h")
                    df_h4 = apply_live_tick_to_df(df_h4, tick_price, tick_ts, "4h")

                payload = _build_payload(df_chart, df_m5, df_m15, df_m30, df_h1, df_h4, source, timeframe)
                await websocket.send_json(payload)
                tick_count += 1
            except WebSocketDisconnect:
                break
            except Exception:
                pass
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass
