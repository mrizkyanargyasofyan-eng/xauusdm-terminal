from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class MethodCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class TradeSignal:
    timestamp: int
    time_iso: str
    direction: str  # "BUY", "SELL", "STANDBY_BUY", "STANDBY_SELL", "WAIT"
    entry: float | None
    sl: float | None
    tp: float | None
    risk_reward: float | None
    ai_confidence: float
    method_score: int  # 0-3 methods aligned
    checks: list[MethodCheck]
    reason: str
    setup_type: str
    features: dict[str, float]
    trigger_price: float | None = None
    aba_aba_condition: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["checks"] = [asdict(c) for c in self.checks]
        return d


def _find_swing_levels(df: pd.DataFrame, idx: int, lookback: int = 35) -> tuple[float | None, float | None]:
    """Find most recent confirmed swing high and swing low before `idx`."""
    start = max(2, idx - lookback)
    end = idx - 2
    if end <= start:
        return None, None

    swing_high = None
    swing_low = None
    highs = df["high"].values
    lows = df["low"].values

    for i in range(end, start, -1):
        if swing_high is None:
            if highs[i] > highs[i - 1] and highs[i] > highs[i - 2] and highs[i] > highs[i + 1] and highs[i] > highs[i + 2]:
                swing_high = float(highs[i])
        if swing_low is None:
            if lows[i] < lows[i - 1] and lows[i] < lows[i - 2] and lows[i] < lows[i + 1] and lows[i] < lows[i + 2]:
                swing_low = float(lows[i])
        if swing_high is not None and swing_low is not None:
            break

    return swing_high, swing_low


def evaluate_candle(df: pd.DataFrame, idx: int, ai_predictor: Any = None) -> TradeSignal:
    """
    Evaluate the 3 methods at bar `idx`:
      1. Breakout + Retest (Swing S/R break with candle close + pullback retest)
      2. Session / Opening Range Breakout (Asia Range High/Low breakout in London/NY)
      3. Trend & Volatility Confluence (EMA50/200 + ATR momentum + RSI)
    """
    row = df.iloc[idx]
    prev = df.iloc[idx - 1] if idx > 0 else row
    ts = int(df.index[idx].timestamp())
    time_iso = df.index[idx].isoformat()

    close = float(row["close"])
    open_ = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])
    atr = max(float(row["atr"]), 0.5)
    rsi = float(row["rsi"])
    session = str(row["session"])
    asia_high = float(row["asia_high"]) if pd.notna(row["asia_high"]) else None
    asia_low = float(row["asia_low"]) if pd.notna(row["asia_low"]) else None

    body = abs(close - open_)
    bullish_candle = close > open_
    bearish_candle = close < open_

    # --- METHOD 1: Breakout + Retest ---
    swing_high, swing_low = _find_swing_levels(df, idx, lookback=40)
    m1_dir = None
    m1_passed = False
    m1_detail = "Menunggu breakout & retest level Swing S/R"

    if swing_high is not None and swing_low is not None and idx >= 6:
        recent_closes = df["close"].iloc[max(0, idx - 5) : idx]
        # Bullish breakout happened in last 5 bars, now price retests near swing_high and rejects upward
        broke_up = bool((recent_closes > swing_high).any())
        retest_up = low <= swing_high + 0.45 * atr and close > swing_high and bullish_candle
        # Or fresh strong breakout close above swing_high
        fresh_up = float(prev["close"]) <= swing_high and close > swing_high and body >= 0.55 * atr

        broke_down = bool((recent_closes < swing_low).any())
        retest_down = high >= swing_low - 0.45 * atr and close < swing_low and bearish_candle
        fresh_down = float(prev["close"]) >= swing_low and close < swing_low and body >= 0.55 * atr

        if broke_up and retest_up:
            m1_dir = "BUY"
            m1_passed = True
            m1_detail = f"Breakout + Retest Resistance ({swing_high:.2f}) terkonfirmasi"
        elif fresh_up:
            m1_dir = "BUY"
            m1_passed = True
            m1_detail = f"Breakout kuat di atas Resistance ({swing_high:.2f})"
        elif broke_down and retest_down:
            m1_dir = "SELL"
            m1_passed = True
            m1_detail = f"Breakout + Retest Support ({swing_low:.2f}) terkonfirmasi"
        elif fresh_down:
            m1_dir = "SELL"
            m1_passed = True
            m1_detail = f"Breakout kuat di bawah Support ({swing_low:.2f})"

    # --- METHOD 2: Session / Opening Range Breakout (Asia Range -> London/NY) ---
    m2_dir = None
    m2_passed = False
    active_orb_session = session in ("LONDON", "LONDON_NY_OVERLAP", "NEW_YORK")
    m2_detail = "Di luar jam aktif London/NY atau belum breakout Asia Range"

    if asia_high is not None and asia_low is not None:
        if active_orb_session:
            if close > asia_high and bullish_candle:
                m2_dir = "BUY"
                m2_passed = True
                m2_detail = f"Breakout Asia High ({asia_high:.2f}) pada sesi {session}"
            elif close < asia_low and bearish_candle:
                m2_dir = "SELL"
                m2_passed = True
                m2_detail = f"Breakout Asia Low ({asia_low:.2f}) pada sesi {session}"
            else:
                m2_detail = f"Harga masih di dalam Asia Range ({asia_low:.2f} - {asia_high:.2f})"
        else:
            m2_detail = f"Sesi {session}: membentuk range ({asia_low:.2f} - {asia_high:.2f})"

    # --- METHOD 3: Trend & Volatility Confluence (EMA + ATR + RSI) ---
    trend_bull = close > ema200 and ema50 >= ema200 * 0.999
    trend_bear = close < ema200 and ema50 <= ema200 * 1.001
    momentum_ok = body >= 0.35 * atr
    rsi_buy_ok = 45.0 <= rsi <= 74.0
    rsi_sell_ok = 26.0 <= rsi <= 55.0

    m3_dir = None
    m3_passed = False
    if trend_bull and momentum_ok and rsi_buy_ok and bullish_candle:
        m3_dir = "BUY"
        m3_passed = True
        m3_detail = f"Tren Bullish (EMA50/200), Momentum ATR OK, RSI {rsi:.1f}"
    elif trend_bear and momentum_ok and rsi_sell_ok and bearish_candle:
        m3_dir = "SELL"
        m3_passed = True
        m3_detail = f"Tren Bearish (EMA50/200), Momentum ATR OK, RSI {rsi:.1f}"
    else:
        m3_detail = f"Confluence belum selaras (RSI {rsi:.1f}, Body/ATR {body/atr:.2f})"

    # Combine directions
    votes_buy = sum(1 for d in (m1_dir, m2_dir, m3_dir) if d == "BUY")
    votes_sell = sum(1 for d in (m1_dir, m2_dir, m3_dir) if d == "SELL")

    direction = "WAIT"
    if votes_buy >= 2 and votes_sell == 0 and m3_dir == "BUY":
        direction = "BUY"
    elif votes_sell >= 2 and votes_buy == 0 and m3_dir == "SELL":
        direction = "SELL"

    # Build feature vector for AI model
    features = {
        "ema50_dist_atr": (close - ema50) / atr,
        "ema200_dist_atr": (close - ema200) / atr,
        "ema_spread_atr": (ema50 - ema200) / atr,
        "body_atr": body / atr,
        "range_atr": (high - low) / atr,
        "rsi": rsi,
        "m1_passed": 1.0 if m1_passed else 0.0,
        "m2_passed": 1.0 if m2_passed else 0.0,
        "m3_passed": 1.0 if m3_passed else 0.0,
        "is_london_ny": 1.0 if active_orb_session else 0.0,
        "dir_sign": 1.0 if direction == "BUY" else (-1.0 if direction == "SELL" else 0.0),
    }

    checks = [
        MethodCheck(name="1. Breakout + Retest", passed=m1_passed, detail=m1_detail),
        MethodCheck(name="2. Session Range Breakout", passed=m2_passed, detail=m2_detail),
        MethodCheck(name="3. Filter Tren & Volatilitas", passed=m3_passed, detail=m3_detail),
    ]

    method_score = votes_buy if direction == "BUY" else (votes_sell if direction == "SELL" else max(votes_buy, votes_sell))

    if direction == "WAIT":
        # Check 1-candle "ABA-ABA" (Pre-Entry Standby) near breakout/retest levels
        buy_levels = [lvl for lvl in (swing_high, asia_high if active_orb_session else None) if lvl is not None]
        sell_levels = [lvl for lvl in (swing_low, asia_low if active_orb_session else None) if lvl is not None]

        near_buy_lvl = min(buy_levels, key=lambda l: abs(close - l)) if buy_levels else None
        near_sell_lvl = min(sell_levels, key=lambda l: abs(close - l)) if sell_levels else None

        standby_buy = (
            near_buy_lvl is not None
            and (trend_bull or votes_buy >= 1)
            and abs(close - near_buy_lvl) <= 1.35 * atr
        )
        standby_sell = (
            near_sell_lvl is not None
            and (trend_bear or votes_sell >= 1)
            and abs(close - near_sell_lvl) <= 1.35 * atr
        )

        if standby_buy and not standby_sell and near_buy_lvl is not None:
            proj_entry = round(max(close, near_buy_lvl), 2)
            sl_dist = round(1.5 * atr, 2)
            proj_sl = round(proj_entry - sl_dist, 2)
            proj_tp = round(proj_entry + 2.0 * sl_dist, 2)
            cond = (
                f"ABA-ABA BUY (Pantau 1 Candle Ini): Jika candle saat ini close di atas "
                f"{near_buy_lvl:.2f} dengan body bullish (atau retest ke {near_buy_lvl:.2f} lalu memantul), "
                f"bersiap ENTRY BUY di ~{proj_entry:.2f}, SL {proj_sl:.2f}, TP {proj_tp:.2f}."
            )
            return TradeSignal(
                timestamp=ts,
                time_iso=time_iso,
                direction="STANDBY_BUY",
                entry=proj_entry,
                sl=proj_sl,
                tp=proj_tp,
                risk_reward=2.0,
                ai_confidence=round(float(ai_predictor.predict_confidence(features)) if ai_predictor else 55.0, 1),
                method_score=method_score,
                checks=checks,
                reason=cond,
                setup_type="ABA_ABA_BUY",
                features=features,
                trigger_price=round(near_buy_lvl, 2),
                aba_aba_condition=cond,
            )

        if standby_sell and not standby_buy and near_sell_lvl is not None:
            proj_entry = round(min(close, near_sell_lvl), 2)
            sl_dist = round(1.5 * atr, 2)
            proj_sl = round(proj_entry + sl_dist, 2)
            proj_tp = round(proj_entry - 2.0 * sl_dist, 2)
            cond = (
                f"ABA-ABA SELL (Pantau 1 Candle Ini): Jika candle saat ini close di bawah "
                f"{near_sell_lvl:.2f} dengan body bearish (atau retest ke {near_sell_lvl:.2f} lalu reject), "
                f"bersiap ENTRY SELL di ~{proj_entry:.2f}, SL {proj_sl:.2f}, TP {proj_tp:.2f}."
            )
            return TradeSignal(
                timestamp=ts,
                time_iso=time_iso,
                direction="STANDBY_SELL",
                entry=proj_entry,
                sl=proj_sl,
                tp=proj_tp,
                risk_reward=2.0,
                ai_confidence=round(float(ai_predictor.predict_confidence(features)) if ai_predictor else 55.0, 1),
                method_score=method_score,
                checks=checks,
                reason=cond,
                setup_type="ABA_ABA_SELL",
                features=features,
                trigger_price=round(near_sell_lvl, 2),
                aba_aba_condition=cond,
            )

        lvl_info = []
        if swing_high is not None:
            lvl_info.append(f"Resistance {swing_high:.2f}")
        if swing_low is not None:
            lvl_info.append(f"Support {swing_low:.2f}")
        lvl_text = " | ".join(lvl_info) if lvl_info else "level terdekat"
        return TradeSignal(
            timestamp=ts,
            time_iso=time_iso,
            direction="WAIT",
            entry=None,
            sl=None,
            tp=None,
            risk_reward=None,
            ai_confidence=0.0,
            method_score=method_score,
            checks=checks,
            reason=f"Belum ada aba-aba entry. Pantau breakout/retest di {lvl_text}.",
            setup_type="NO_SETUP",
            features=features,
        )

    # Calculate Entry, SL, TP
    entry = round(close, 2)
    if direction == "BUY":
        struct_sl = (swing_low - 0.3 * atr) if swing_low is not None else (entry - 1.5 * atr)
        atr_sl = entry - 1.5 * atr
        # Keep SL reasonable (between 0.8*ATR and 2.5*ATR)
        sl_dist = min(max(entry - max(struct_sl, atr_sl), 0.9 * atr), 2.4 * atr)
        sl = round(entry - sl_dist, 2)
        tp = round(entry + 2.0 * sl_dist, 2)
    else:
        struct_sl = (swing_high + 0.3 * atr) if swing_high is not None else (entry + 1.5 * atr)
        atr_sl = entry + 1.5 * atr
        sl_dist = min(max(min(struct_sl, atr_sl) - entry, 0.9 * atr), 2.4 * atr)
        sl = round(entry + sl_dist, 2)
        tp = round(entry - 2.0 * sl_dist, 2)

    rr = 2.0
    if ai_predictor is not None:
        ai_conf = float(ai_predictor.predict_confidence(features))
    else:
        # Heuristic baseline before AI model is trained
        ai_conf = round(min(88.0, 52.0 + method_score * 10.0 + min(body / atr, 1.5) * 6.0), 1)

    active_methods = [c.name for c in checks if c.passed]
    setup_type = " + ".join(active_methods)
    reason = (
        f"Sinyal {direction} terdeteksi ({method_score}/3 metode aktif). "
        f"Entry di {entry:.2f}, SL di {sl:.2f} (berbasis struktur/ATR), "
        f"TP di {tp:.2f} (RR 1:{rr:.1f}). Probabilitas AI: {ai_conf:.1f}%."
    )

    return TradeSignal(
        timestamp=ts,
        time_iso=time_iso,
        direction=direction,
        entry=entry,
        sl=sl,
        tp=tp,
        risk_reward=rr,
        ai_confidence=round(ai_conf, 1),
        method_score=method_score,
        checks=checks,
        reason=reason,
        setup_type=setup_type,
        features=features,
    )


def scan_historical_signals(df: pd.DataFrame, ai_predictor: Any = None, min_cooldown: int = 4) -> list[TradeSignal]:
    """Scan historical dataframe for all valid BUY/SELL signals with a cooldown between entries."""
    signals: list[TradeSignal] = []
    last_signal_idx = -min_cooldown
    for i in range(45, len(df)):
        if i - last_signal_idx < min_cooldown:
            continue
        sig = evaluate_candle(df, i, ai_predictor=ai_predictor)
        if sig.direction in ("BUY", "SELL"):
            signals.append(sig)
            last_signal_idx = i
    return signals


class LiveAbaAbaTracker:
    """
    Tracks a strict 1-candle Aba-Aba (pre-entry) per timeframe.
    - Valid ONLY for the current candle (`candle_ts`).
    - When that candle closes:
      * If trigger condition is met -> converts to BUY / SELL entry.
      * If NOT met -> immediately expires/deletes the Aba-Aba and puts that level on cooldown.
    """

    def __init__(self) -> None:
        self._active: dict[str, dict[str, Any]] = {}
        self._cooldown: dict[str, dict[float, int]] = {}
        self._running_trade: dict[str, TradeSignal] = {}

    def reset_running_trade(self, timeframe: str) -> None:
        self._running_trade.pop(timeframe, None)
        self._active.pop(timeframe, None)

    def evaluate_live(
        self,
        df: pd.DataFrame,
        timeframe: str,
        ai_predictor: Any = None,
    ) -> TradeSignal:
        idx = len(df) - 1
        current_ts = int(df.index[idx].timestamp())
        current_close = float(df.iloc[idx]["close"])
        current_high = float(df.iloc[idx]["high"])
        current_low = float(df.iloc[idx]["low"])

        # Clean old cooldowns
        cd_map = self._cooldown.setdefault(timeframe, {})
        cd_map = {lvl: exp_ts for lvl, exp_ts in cd_map.items() if current_ts < exp_ts}
        self._cooldown[timeframe] = cd_map

        # 1. If a trade is currently RUNNING, stay focused on it until TP or SL is hit!
        running = self._running_trade.get(timeframe)
        just_finished_msg: str | None = None
        if running is not None and running.entry is not None and running.sl is not None and running.tp is not None:
            hit_tp = False
            hit_sl = False
            if running.direction == "BUY":
                if current_close >= running.tp or current_high >= running.tp:
                    hit_tp = True
                elif current_close <= running.sl or current_low <= running.sl:
                    hit_sl = True
            else:  # SELL
                if current_close <= running.tp or current_low <= running.tp:
                    hit_tp = True
                elif current_close >= running.sl or current_high >= running.sl:
                    hit_sl = True

            if hit_tp or hit_sl:
                outcome_lbl = "TAKE PROFIT (WIN)" if hit_tp else "STOP LOSS (LOSS)"
                just_finished_msg = (
                    f"Posisi {running.direction} (Entry {running.entry:.2f}) selesai: kena {outcome_lbl} "
                    f"di {running.tp:.2f}. Kembali memantau setup baru."
                    if hit_tp
                    else f"Posisi {running.direction} (Entry {running.entry:.2f}) selesai: kena {outcome_lbl} "
                    f"di {running.sl:.2f}. Kembali memantau setup baru."
                )
                self._running_trade.pop(timeframe, None)
            else:
                pnl_pts = (current_close - running.entry) if running.direction == "BUY" else (running.entry - current_close)
                sign = "+" if pnl_pts >= 0 else ""
                running.setup_type = "RUNNING_TRADE"
                running.reason = (
                    f"POSISI {running.direction} SEDANG RUNNING ({sign}{pnl_pts:.2f} pts). "
                    f"Fokus posisi ini: Entry {running.entry:.2f} | TP {running.tp:.2f} | SL {running.sl:.2f} "
                    f"(tidak ada sinyal baru sampai kena TP/SL)."
                )
                return running

        active = self._active.get(timeframe)
        just_cancelled_msg: str | None = just_finished_msg

        if active is not None:
            if current_ts > active["candle_ts"]:
                # The 1 candle has closed! Check the closed candle (idx - 1)
                closed_row = df.iloc[idx - 1]
                closed_close = float(closed_row["close"])
                closed_open = float(closed_row["open"])
                trig = float(active["trigger_price"])

                if active["direction"] == "STANDBY_BUY" and closed_close > trig and closed_close > closed_open:
                    sig = TradeSignal(
                        timestamp=current_ts,
                        time_iso=df.index[idx].isoformat(),
                        direction="BUY",
                        entry=round(current_close, 2),
                        sl=active["sl"],
                        tp=active["tp"],
                        risk_reward=2.0,
                        ai_confidence=active["ai_confidence"],
                        method_score=max(2, active["method_score"]),
                        checks=active["checks"],
                        reason=(
                            f"ENTRY BUY RUNNING: Candle sebelumnya close di atas {trig:.2f} ({closed_close:.2f}). "
                            f"Entry {current_close:.2f} | TP {active['tp']:.2f} | SL {active['sl']:.2f}."
                        ),
                        setup_type="RUNNING_TRADE",
                        features=active["features"],
                    )
                    self._active.pop(timeframe, None)
                    self._running_trade[timeframe] = sig
                    return sig

                if active["direction"] == "STANDBY_SELL" and closed_close < trig and closed_close < closed_open:
                    sig = TradeSignal(
                        timestamp=current_ts,
                        time_iso=df.index[idx].isoformat(),
                        direction="SELL",
                        entry=round(current_close, 2),
                        sl=active["sl"],
                        tp=active["tp"],
                        risk_reward=2.0,
                        ai_confidence=active["ai_confidence"],
                        method_score=max(2, active["method_score"]),
                        checks=active["checks"],
                        reason=(
                            f"ENTRY SELL RUNNING: Candle sebelumnya close di bawah {trig:.2f} ({closed_close:.2f}). "
                            f"Entry {current_close:.2f} | TP {active['tp']:.2f} | SL {active['sl']:.2f}."
                        ),
                        setup_type="RUNNING_TRADE",
                        features=active["features"],
                    )
                    self._active.pop(timeframe, None)
                    self._running_trade[timeframe] = sig
                    return sig

                # Failed -> delete Aba-Aba & cooldown this level for 2 candles
                step_sec = max(60, current_ts - active["candle_ts"])
                cd_map[round(trig, 1)] = current_ts + step_sec * 2
                self._active.pop(timeframe, None)
                just_cancelled_msg = (
                    f"Aba-aba {active['direction'].replace('STANDBY_', '')} di {trig:.2f} DIBATALKAN & DIHAPUS "
                    f"karena candle close ({closed_close:.2f}) tidak memenuhi syarat."
                )
            else:
                # Still inside the same 1 candle: check invalidation (e.g. hit projected SL)
                if active["direction"] == "STANDBY_BUY" and current_close <= active["sl"]:
                    step_sec = 300
                    cd_map[round(float(active["trigger_price"]), 1)] = current_ts + step_sec * 2
                    self._active.pop(timeframe, None)
                    just_cancelled_msg = f"Aba-aba BUY dibatalkan (harga menembus SL {active['sl']:.2f})."
                elif active["direction"] == "STANDBY_SELL" and current_close >= active["sl"]:
                    step_sec = 300
                    cd_map[round(float(active["trigger_price"]), 1)] = current_ts + step_sec * 2
                    self._active.pop(timeframe, None)
                    just_cancelled_msg = f"Aba-aba SELL dibatalkan (harga menembus SL {active['sl']:.2f})."
                else:
                    # Keep the locked 1-candle Aba-Aba
                    return active["signal"]

        # Evaluate current candle
        sig = evaluate_candle(df, idx, ai_predictor=ai_predictor)

        if sig.direction in ("BUY", "SELL"):
            sig.setup_type = "RUNNING_TRADE"
            self._running_trade[timeframe] = sig
            return sig

        if sig.direction in ("STANDBY_BUY", "STANDBY_SELL") and sig.trigger_price is not None:
            # Skip if this level was just cancelled on cooldown
            if round(sig.trigger_price, 1) in cd_map:
                sig.direction = "WAIT"
                sig.entry = None
                sig.sl = None
                sig.tp = None
                sig.trigger_price = None
                sig.aba_aba_condition = None
                sig.reason = just_cancelled_msg or "Aba-aba sebelumnya dibatalkan. Menunggu setup baru."
                return sig

            # Lock this Aba-Aba for THIS 1 candle only
            self._active[timeframe] = {
                "candle_ts": current_ts,
                "direction": sig.direction,
                "trigger_price": sig.trigger_price,
                "sl": sig.sl,
                "tp": sig.tp,
                "ai_confidence": sig.ai_confidence,
                "method_score": sig.method_score,
                "checks": sig.checks,
                "features": sig.features,
                "signal": sig,
            }
            return sig

        if just_cancelled_msg:
            sig.reason = just_cancelled_msg
        return sig


def _summarize_htf(df: pd.DataFrame, label: str) -> dict[str, Any]:
    """Summarize higher timeframe (H4 / H1) bias, structure levels, and setup direction."""
    row = df.iloc[-1]
    close = float(row["close"])
    ema50 = float(row["ema50"])
    ema200 = float(row["ema200"])
    bias = (
        "BULLISH"
        if close > ema200 and ema50 >= ema200 * 0.999
        else ("BEARISH" if close < ema200 and ema50 <= ema200 * 1.001 else "NETRAL")
    )
    sh, sl = _find_swing_levels(df, len(df) - 1, lookback=35)
    sig = evaluate_candle(df, len(df) - 1, ai_predictor=None)
    action = (
        "BUY"
        if sig.direction in ("BUY", "STANDBY_BUY")
        else ("SELL" if sig.direction in ("SELL", "STANDBY_SELL") else "WAIT")
    )
    if action != "WAIT":
        trig = sig.trigger_price or sig.entry or close
        instr = f"{label} ({bias}): Potensi {action} di area {trig:.2f} | TP {sig.tp:.2f} | SL {sig.sl:.2f}"
    else:
        lvl_txt = f"Res {sh:.2f} / Sup {sl:.2f}" if (sh and sl) else "konsolidasi"
        instr = f"{label} Bias {bias}: Struktur utama di {lvl_txt}."

    return {
        "bias": bias,
        "action": action,
        "trigger_price": round(sh if bias == "BULLISH" and sh else (sl if sl else close), 2),
        "sl": sig.sl,
        "tp": sig.tp,
        "instruction": instr,
    }


def evaluate_mtf_plan(
    df_m15: pd.DataFrame,
    df_m5: pd.DataFrame,
    ai_predictor: Any = None,
    df_h4: pd.DataFrame | None = None,
    df_h1: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build Top-Down Multi-Timeframe (H4 -> H1 -> M15 -> M5) analysis plan."""
    h4_summary = _summarize_htf(df_h4, "H4") if df_h4 is not None and len(df_h4) > 40 else None
    h1_summary = _summarize_htf(df_h1, "H1") if df_h1 is not None and len(df_h1) > 40 else None

    sig_m15 = evaluate_candle(df_m15, len(df_m15) - 1, ai_predictor=ai_predictor)
    sig_m5 = evaluate_candle(df_m5, len(df_m5) - 1, ai_predictor=ai_predictor)

    m15_row = df_m15.iloc[-1]
    m15_close = float(m15_row["close"])
    m15_ema50 = float(m15_row["ema50"])
    m15_ema200 = float(m15_row["ema200"])
    m15_atr = max(float(m15_row["atr"]), 0.5)
    m15_bias = "BULLISH" if m15_close > m15_ema200 and m15_ema50 >= m15_ema200 * 0.999 else (
        "BEARISH" if m15_close < m15_ema200 else "NETRAL"
    )
    m15_sh, m15_sl = _find_swing_levels(df_m15, len(df_m15) - 1, lookback=35)

    if sig_m15.direction in ("BUY", "STANDBY_BUY"):
        m15_action = "BUY"
        m15_trig = sig_m15.trigger_price or sig_m15.entry or m15_close
        m15_sl_lvl = sig_m15.sl or round(m15_trig - 1.5 * m15_atr, 2)
        m15_tp_lvl = sig_m15.tp or round(m15_trig + 3.0 * m15_atr, 2)
        m15_text = (
            f"M15 Aba-Aba BUY: Jika candle M15 menyentuh/retest {m15_trig:.2f} atau close di atasnya → BUY | "
            f"TP {m15_tp_lvl:.2f} | SL {m15_sl_lvl:.2f}"
        )
    elif sig_m15.direction in ("SELL", "STANDBY_SELL"):
        m15_action = "SELL"
        m15_trig = sig_m15.trigger_price or sig_m15.entry or m15_close
        m15_sl_lvl = sig_m15.sl or round(m15_trig + 1.5 * m15_atr, 2)
        m15_tp_lvl = sig_m15.tp or round(m15_trig - 3.0 * m15_atr, 2)
        m15_text = (
            f"M15 Aba-Aba SELL: Jika candle M15 menyentuh/reject di {m15_trig:.2f} atau close di bawahnya → SELL | "
            f"TP {m15_tp_lvl:.2f} | SL {m15_sl_lvl:.2f}"
        )
    else:
        m15_action = "WAIT"
        m15_trig = m15_sl if m15_bias == "BEARISH" else m15_sh
        m15_sl_lvl = None
        m15_tp_lvl = None
        m15_text = (
            f"M15 Bias {m15_bias}: Pantau area Resistance {m15_sh:.2f} / Support {m15_sl:.2f}."
            if (m15_sh and m15_sl)
            else "M15 sedang konsolidasi, menunggu level struktur baru."
        )

    m5_row = df_m5.iloc[-1]
    m5_close = float(m5_row["close"])
    m5_ema200 = float(m5_row["ema200"])
    m5_bias = "BULLISH" if m5_close > m5_ema200 else "BEARISH"

    if sig_m5.direction in ("BUY", "STANDBY_BUY"):
        m5_action = "BUY"
        m5_trig = sig_m5.trigger_price or sig_m5.entry or m5_close
        m5_text = (
            f"M5 (1 Candle Ini): Jika candle M5 close di atas {m5_trig:.2f} → ENTRY BUY | "
            f"TP {sig_m5.tp:.2f} | SL {sig_m5.sl:.2f} (batal otomatis jika close gagal)"
        )
    elif sig_m5.direction in ("SELL", "STANDBY_SELL"):
        m5_action = "SELL"
        m5_trig = sig_m5.trigger_price or sig_m5.entry or m5_close
        m5_text = (
            f"M5 (1 Candle Ini): Jika candle M5 close di bawah {m5_trig:.2f} → ENTRY SELL | "
            f"TP {sig_m5.tp:.2f} | SL {sig_m5.sl:.2f} (batal otomatis jika close gagal)"
        )
    else:
        m5_action = "WAIT"
        m5_trig = None
        m5_text = "M5: Belum ada trigger close 1 candle yang valid (WAIT)."

    htf_bias = h4_summary["bias"] if h4_summary else (h1_summary["bias"] if h1_summary else m15_bias)
    if m15_action == m5_action and m15_action in ("BUY", "SELL"):
        expected_bias = "BULLISH" if m15_action == "BUY" else "BEARISH"
        if htf_bias == expected_bias:
            confluence = f"TOP-DOWN SELARAS {m15_action} (H4/H1 + M15 + M5)"
        else:
            confluence = f"SELARAS {m15_action} (M15 + M5) • HTF {htf_bias}"
    elif m15_action != "WAIT" and m5_action == "WAIT":
        confluence = f"HTF {htf_bias} • M15 SIAP {m15_action} • Tunggu M5"
    elif m5_action != "WAIT" and m15_action == "WAIT":
        confluence = f"HTF {htf_bias} • M5 SIAP {m5_action} (tunggu M15)"
    else:
        confluence = f"WAIT • Bias Besar (H4/H1): {htf_bias}"

    return {
        "confluence": confluence,
        "h4": h4_summary,
        "h1": h1_summary,
        "m15": {
            "bias": m15_bias,
            "action": m15_action,
            "trigger_price": round(m15_trig, 2) if m15_trig else None,
            "sl": m15_sl_lvl,
            "tp": m15_tp_lvl,
            "instruction": m15_text,
        },
        "m5": {
            "bias": m5_bias,
            "action": m5_action,
            "trigger_price": round(m5_trig, 2) if m5_trig else None,
            "sl": sig_m5.sl,
            "tp": sig_m5.tp,
            "instruction": m5_text,
        },
    }
