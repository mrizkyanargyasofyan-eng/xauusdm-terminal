"""
Metode 1: Scalping Breakout Multi-Timeframe (H4 bias -> H1 rintangan/ATR -> M15 tren -> M5 Squeeze/OR).
Dijalankan secara independen (terpisah dari Metode 2 Supply-Demand).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .strategy import MethodCheck, TradeSignal

TZ_LONDON = ZoneInfo("Europe/London")
TZ_NY = ZoneInfo("America/New_York")


@dataclass
class ScalpingConfig:
    n_range: int = 12
    squeeze_min: float = 1.0
    squeeze_max: float = 3.0
    or_min: float = 1.5
    or_max: float = 6.0
    range_expire_bars: int = 24
    break_buf_atr: float = 0.10
    break_body_min_atr: float = 0.80
    break_body_ratio: float = 0.50
    break_range_max_atr: float = 2.50
    m15_max_ext_atr: float = 2.0
    sl_min_atr: float = 0.80
    sl_max_usd: float = 10.00
    min_rr: float = 1.5
    max_spread: float = 0.35
    slippage: float = 0.10
    cost_max_r: float = 0.18
    max_trades_day: int = 6
    cooldown_bars: int = 3
    max_sl_streak: int = 3
    time_stop_bars: int = 12
    use_breakeven: bool = False
    swing_n: int = 3


SCALP_CFG = ScalpingConfig()


def _atr14(df: pd.DataFrame) -> pd.Series:
    hi, lo, cl = df["high"], df["low"], df["close"]
    pc = cl.shift(1)
    tr = pd.concat([(hi - lo), (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(14, min_periods=1).mean()


def compute_h4_bias_series(df_h4: pd.DataFrame) -> pd.DataFrame:
    """Bias H4 (BULL=1, BEAR=-1, NETRAL=0) tanpa look-ahead."""
    h = df_h4[["open", "high", "low", "close"]].copy()
    e50 = h["close"].ewm(span=50, adjust=False).mean()
    e200 = h["close"].ewm(span=200, adjust=False).mean()
    hi = h["high"].values
    lo = h["low"].values
    cl = h["close"].values
    n = len(h)
    sw_n = 3

    sh_list: list[float] = []
    sl_list: list[float] = []
    biases = np.zeros(n, dtype=int)
    last_sh = np.nan
    last_sl = np.nan

    for i in range(n):
        # Swing terkonfirmasi sw_n bar sebelumnya (candle i - sw_n punya sw_n candle kanan selesai pada i)
        c = i - sw_n
        if c >= sw_n:
            if all(hi[c] > hi[c - k] and hi[c] > hi[c + k] for k in range(1, sw_n + 1)):
                sh_list.append(float(hi[c]))
                last_sh = float(hi[c])
            if all(lo[c] < lo[c - k] and lo[c] < lo[c + k] for k in range(1, sw_n + 1)):
                sl_list.append(float(lo[c]))
                last_sl = float(lo[c])

        hh_rising = len(sh_list) >= 2 and sh_list[-1] > sh_list[-2]
        hl_rising = len(sl_list) >= 2 and sl_list[-1] > sl_list[-2]
        lh_falling = len(sh_list) >= 2 and sh_list[-1] < sh_list[-2]
        ll_falling = len(sl_list) >= 2 and sl_list[-1] < sl_list[-2]

        bull = e50.iloc[i] > e200.iloc[i] and cl[i] > e50.iloc[i] and (hh_rising or hl_rising)
        bear = e50.iloc[i] < e200.iloc[i] and cl[i] < e50.iloc[i] and (lh_falling or ll_falling)

        if bull and (np.isnan(last_sl) or cl[i] >= last_sl):
            biases[i] = 1
        elif bear and (np.isnan(last_sh) or cl[i] <= last_sh):
            biases[i] = -1
        else:
            biases[i] = 0

    return pd.DataFrame(
        {"h4_bias": biases, "h4_sh": last_sh, "h4_sl": last_sl},
        index=h.index + pd.Timedelta(hours=4),
    )


def compute_h1_context(df_h1: pd.DataFrame) -> pd.DataFrame:
    """Level rintangan H1 (swing N=3, PDH/PDL, Asia H/L) dan persentil ATR_H1 (250 hari)."""
    h = df_h1[["open", "high", "low", "close"]].copy()
    atr_h1 = _atr14(h)
    # 250 hari H1 ~ 6000 bar; gunakan min_periods=100 agar tetap jalan di dataset lebih pendek
    pct_rank = atr_h1.rolling(6000, min_periods=100).rank(pct=True)
    vol_ok = (pct_rank >= 0.20) & (pct_rank <= 0.95)

    hi = h["high"].values
    lo = h["low"].values
    n = len(h)
    sw_n = 3
    sh = np.full(n, np.nan)
    sl = np.full(n, np.nan)
    cur_sh = np.nan
    cur_sl = np.nan
    for i in range(n):
        c = i - sw_n
        if c >= sw_n:
            if all(hi[c] > hi[c - k] and hi[c] > hi[c + k] for k in range(1, sw_n + 1)):
                cur_sh = float(hi[c])
            if all(lo[c] < lo[c - k] and lo[c] < lo[c + k] for k in range(1, sw_n + 1)):
                cur_sl = float(lo[c])
        sh[i] = cur_sh
        sl[i] = cur_sl

    dates = h.index.normalize()
    daily = h.groupby(dates).agg(dh=("high", "max"), dl=("low", "min"), cnt=("high", "size"))
    daily = daily[daily["cnt"] >= 6]
    pd_tbl = pd.DataFrame(
        {"pdh": daily["dh"].values, "pdl": daily["dl"].values},
        index=daily.index + pd.Timedelta(days=1),
    )

    asia_mask = h.index.hour < 7
    asia = h[asia_mask].groupby(dates[asia_mask]).agg(ah=("high", "max"), al=("low", "min"))
    asia_tbl = pd.DataFrame(
        {"asia_h": asia["ah"].values, "asia_l": asia["al"].values},
        index=asia.index + pd.Timedelta(hours=7),
    )

    out = pd.DataFrame(
        {
            "atr_h1": atr_h1.values,
            "h1_vol_ok": vol_ok.fillna(True).values,
            "h1_sh": sh,
            "h1_sl": sl,
        },
        index=h.index + pd.Timedelta(hours=1),
    )
    out = pd.merge_asof(
        out.assign(t=out.index).sort_values("t"),
        pd_tbl.assign(t=pd_tbl.index).sort_values("t"),
        on="t",
        direction="backward",
    ).set_index("t")
    out.index.name = None
    out = pd.merge_asof(
        out.assign(t=out.index).sort_values("t"),
        asia_tbl.assign(t=asia_tbl.index).sort_values("t"),
        on="t",
        direction="backward",
    ).set_index("t")
    out.index.name = None
    return out


def compute_m15_context(df_m15: pd.DataFrame) -> pd.DataFrame:
    m = df_m15[["open", "high", "low", "close"]].copy()
    e20 = m["close"].ewm(span=20, adjust=False).mean()
    e50 = m["close"].ewm(span=50, adjust=False).mean()
    atr15 = _atr14(m).clip(lower=0.2)
    cl = m["close"]
    ext = (cl - e20) / atr15
    dir15 = np.where((e20 > e50) & (cl > e20), 1, np.where((e20 < e50) & (cl < e20), -1, 0))
    return pd.DataFrame(
        {"m15_dir": dir15, "m15_ext": ext.values},
        index=m.index + pd.Timedelta(minutes=15),
    )


def prepare_scalping_df(
    df_m5: pd.DataFrame,
    df_m15: pd.DataFrame,
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
) -> pd.DataFrame:
    out = df_m5.copy()
    if "spread" not in out.columns:
        out["spread"] = 0.16
    out["atr_m5"] = _atr14(out).clip(lower=0.2)

    close_t = pd.DataFrame({"t": out.index + pd.Timedelta(minutes=5)}, index=out.index)
    h4_ctx = compute_h4_bias_series(df_h4)
    h1_ctx = compute_h1_context(df_h1)
    m15_ctx = compute_m15_context(df_m15)

    for tbl in (h4_ctx, h1_ctx, m15_ctx):
        t = tbl.copy()
        t["t"] = t.index
        merged = pd.merge_asof(close_t.sort_values("t"), t.sort_values("t"), on="t", direction="backward")
        for col in tbl.columns:
            out[col] = merged[col].values

    out["h4_bias"] = out["h4_bias"].fillna(0).astype(int)
    out["m15_dir"] = out["m15_dir"].fillna(0).astype(int)
    out["m15_ext"] = out["m15_ext"].fillna(0.0)
    out["h1_vol_ok"] = out["h1_vol_ok"].fillna(True).astype(bool)
    return out


def _in_entry_hours(ts: pd.Timestamp) -> bool:
    tl = ts.tz_convert(TZ_LONDON)
    if tl.weekday() == 4 and (tl.hour > 18 or (tl.hour == 18 and tl.minute >= 0)):
        return False
    hm = tl.hour * 60 + tl.minute
    return (8 * 60 <= hm < 11 * 60 + 30) or (13 * 60 + 30 <= hm < 16 * 60 + 30)


def _is_force_close_london(ts: pd.Timestamp) -> bool:
    tl = ts.tz_convert(TZ_LONDON)
    return tl.hour >= 21


def _room_to_target(
    side: int,
    entry: float,
    tp: float,
    atr_m5: float,
    row: pd.Series,
) -> bool:
    obstacles = [row.get("h1_sh"), row.get("h1_sl"), row.get("pdh"), row.get("pdl"), row.get("asia_h"), row.get("asia_l")]
    buf = 0.2 * atr_m5
    for obs in obstacles:
        if obs is None or pd.isna(obs):
            continue
        obs_f = float(obs)
        if side == 1 and obs_f > entry and obs_f < tp + buf:
            return False
        if side == -1 and obs_f < entry and obs_f > tp - buf:
            return False
    return True


@dataclass
class MicroRange:
    kind: str  # "SQUEEZE" | "OR_LONDON" | "OR_NY"
    high: float
    low: float
    created_idx: int

    @property
    def height(self) -> float:
        return self.high - self.low

    @property
    def midpoint(self) -> float:
        return (self.high + self.low) / 2.0


def run_scalping_backtest(
    df_ctx: pd.DataFrame,
    cfg: ScalpingConfig = SCALP_CFG,
    range_mode: str = "BOTH",  # "SQUEEZE", "OR", "BOTH"
) -> dict[str, Any]:
    """Event loop backtest untuk Metode 1 (Scalping Breakout MTF) dengan spread + slippage."""
    n = len(df_ctx)
    if n < 100:
        return {"total_trades": 0, "wins": 0, "losses": 0, "timeouts": 0, "win_rate": 0.0, "profit_factor": 0.0, "net_r": 0.0, "expectancy_r": 0.0, "max_drawdown_r": 0.0, "trades": []}

    op = df_ctx["open"].values
    hi = df_ctx["high"].values
    lo = df_ctx["low"].values
    cl = df_ctx["close"].values
    atr5 = df_ctx["atr_m5"].values
    spr = df_ctx["spread"].values
    h4_b = df_ctx["h4_bias"].values
    m15_d = df_ctx["m15_dir"].values
    m15_e = df_ctx["m15_ext"].values
    vol_ok = df_ctx["h1_vol_ok"].values

    active_range: MicroRange | None = None
    last_range_discard_idx = -1
    pos: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []

    cur_day = None
    trades_today = 0
    sl_streak = 0
    cooldown_until = -1

    # Opening range trackers
    or_lon_bars: list[int] = []
    or_ny_bars: list[int] = []
    or_lon_done_day = None
    or_ny_done_day = None

    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    total_cost_r = 0.0
    gross_profit_r = 0.0

    for i in range(cfg.n_range + 5, n - 1):
        ts = df_ctx.index[i]
        tl = ts.tz_convert(TZ_LONDON)
        tny = ts.tz_convert(TZ_NY)
        day_lon = tl.date()

        if cur_day != day_lon:
            cur_day = day_lon
            trades_today = 0
            sl_streak = 0
            or_lon_bars = []
            or_ny_bars = []

        # Collect Opening Range candles
        if range_mode in ("OR", "BOTH"):
            hm_lon = tl.hour * 60 + tl.minute
            if 8 * 60 <= hm_lon < 8 * 60 + 30:
                or_lon_bars.append(i)
            elif hm_lon >= 8 * 60 + 30 and or_lon_done_day != day_lon and len(or_lon_bars) >= 4:
                or_lon_done_day = day_lon
                rh = float(np.max(hi[or_lon_bars]))
                rl = float(np.min(lo[or_lon_bars]))
                r_h = rh - rl
                if cfg.or_min * atr5[i] <= r_h <= cfg.or_max * atr5[i] and active_range is None:
                    active_range = MicroRange("OR_LONDON", rh, rl, i)

            hm_ny = tny.hour * 60 + tny.minute
            if 9 * 60 + 30 <= hm_ny < 10 * 60:
                or_ny_bars.append(i)
            elif hm_ny >= 10 * 60 and or_ny_done_day != tny.date() and len(or_ny_bars) >= 4:
                or_ny_done_day = tny.date()
                rh = float(np.max(hi[or_ny_bars]))
                rl = float(np.min(lo[or_ny_bars]))
                r_h = rh - rl
                if cfg.or_min * atr5[i] <= r_h <= cfg.or_max * atr5[i] and active_range is None:
                    active_range = MicroRange("OR_NY", rh, rl, i)

        # 1) Manage open position on closed candle i
        if pos is not None:
            d = pos["dir"]
            hit_sl = (lo[i] <= pos["sl"]) if d == 1 else (hi[i] >= pos["sl"])
            hit_tp = (hi[i] >= pos["tp"]) if d == 1 else (lo[i] <= pos["tp"])
            bars_held = i - pos["entry_idx"]
            closed_outcome = None
            exit_price = cl[i]

            if hit_sl:
                closed_outcome = "BE" if pos["be"] else "LOSS"
                exit_price = pos["sl"]
            elif hit_tp:
                closed_outcome = "WIN"
                exit_price = pos["tp"]
            elif bars_held >= cfg.time_stop_bars or _is_force_close_london(ts):
                closed_outcome = "TIMEOUT"
                exit_price = cl[i]
            elif cfg.use_breakeven and not pos["be"]:
                fav = (hi[i] - pos["entry"]) if d == 1 else (pos["entry"] - lo[i])
                if fav >= pos["risk"]:
                    pos["sl"] = pos["entry"] + d * pos["spread"]
                    pos["be"] = True

            if closed_outcome is not None:
                pnl_gross = d * (exit_price - pos["entry"]) / pos["risk"]
                pnl_net = pnl_gross - pos["cost_r"]
                if pnl_gross > 0:
                    gross_profit_r += pnl_gross
                total_cost_r += pos["cost_r"]
                eq += pnl_net
                peak = max(peak, eq)
                max_dd = max(max_dd, peak - eq)

                if closed_outcome == "LOSS":
                    sl_streak += 1
                elif closed_outcome in ("WIN", "BE"):
                    sl_streak = 0
                cooldown_until = i + cfg.cooldown_bars

                trades.append(
                    {
                        "timestamp": int(pos["entry_ts"].timestamp()),
                        "time_iso": pos["entry_ts"].isoformat(),
                        "direction": "BUY" if d == 1 else "SELL",
                        "entry": round(pos["entry"], 2),
                        "sl": round(pos["sl"], 2),
                        "tp": round(pos["tp"], 2),
                        "outcome": closed_outcome,
                        "pnl_r": round(pnl_net, 2),
                        "ai_confidence": 0.0,
                        "setup_type": pos["kind"],
                        "risk_usd": round(pos["risk"], 2),
                    }
                )
                pos = None
            continue

        # 2) Check filters before scanning/entering
        if i < cooldown_until or sl_streak >= cfg.max_sl_streak or trades_today >= cfg.max_trades_day:
            continue
        if not _in_entry_hours(ts) or not vol_ok[i]:
            continue

        # 3) Detect squeeze range if none active
        if active_range is None:
            if range_mode in ("SQUEEZE", "BOTH") and i - last_range_discard_idx >= cfg.n_range:
                w_start = i - cfg.n_range + 1
                rh = float(np.max(hi[w_start : i + 1]))
                rl = float(np.min(lo[w_start : i + 1]))
                r_h = rh - rl
                a = atr5[i]
                if cfg.squeeze_min * a <= r_h <= cfg.squeeze_max * a:
                    slope = abs(cl[i] - cl[w_start])
                    if slope <= 0.5 * r_h:
                        active_range = MicroRange("SQUEEZE", rh, rl, i)
            continue

        # 4) Expire old range
        if i - active_range.created_idx > cfg.range_expire_bars:
            active_range = None
            last_range_discard_idx = i
            continue

        # 5) Check breakout candle on M5 close
        a = atr5[i]
        rng_c = max(hi[i] - lo[i], 1e-6)
        body = abs(cl[i] - op[i])
        if body < cfg.break_body_min_atr * a or body < cfg.break_body_ratio * rng_c or rng_c > cfg.break_range_max_atr * a:
            continue

        buf = cfg.break_buf_atr * a
        side = 0
        if cl[i] > active_range.high + buf:
            side = 1
        elif cl[i] < active_range.low - buf:
            side = -1
        if side == 0:
            continue

        # Context check: H4 not neutral & aligned, M15 aligned & not overextended
        if h4_b[i] != side or m15_d[i] != side:
            active_range = None
            last_range_discard_idx = i
            continue
        if side == 1 and m15_e[i] > cfg.m15_max_ext_atr:
            active_range = None
            last_range_discard_idx = i
            continue
        if side == -1 and m15_e[i] < -cfg.m15_max_ext_atr:
            active_range = None
            last_range_discard_idx = i
            continue

        spread_now = float(spr[i])
        if spread_now > cfg.max_spread:
            active_range = None
            last_range_discard_idx = i
            continue

        entry_price = float(op[i + 1]) + side * cfg.slippage
        sl_buf = 0.10 * a + spread_now
        raw_sl = (active_range.midpoint - sl_buf) if side == 1 else (active_range.midpoint + sl_buf)
        sl_dist = abs(entry_price - raw_sl)
        sl_dist = max(sl_dist, cfg.sl_min_atr * a)
        if sl_dist > cfg.sl_max_usd:
            active_range = None
            last_range_discard_idx = i
            continue

        cost_r = (spread_now + cfg.slippage) / sl_dist
        if cost_r > cfg.cost_max_r:
            active_range = None
            last_range_discard_idx = i
            continue

        sl_price = entry_price - side * sl_dist
        tp_price = entry_price + side * cfg.min_rr * sl_dist

        if not _room_to_target(side, entry_price, tp_price, a, df_ctx.iloc[i]):
            active_range = None
            last_range_discard_idx = i
            continue

        pos = {
            "dir": side,
            "entry": entry_price,
            "sl": sl_price,
            "tp": tp_price,
            "risk": sl_dist,
            "cost_r": cost_r,
            "spread": spread_now,
            "entry_idx": i + 1,
            "entry_ts": df_ctx.index[i + 1],
            "be": False,
            "kind": active_range.kind,
        }
        trades_today += 1
        active_range = None
        last_range_discard_idx = i

    nt = len(trades)
    wins = sum(1 for t in trades if t["outcome"] == "WIN")
    losses = sum(1 for t in trades if t["outcome"] == "LOSS")
    timeouts = sum(1 for t in trades if t["outcome"] == "TIMEOUT")
    gp = sum(t["pnl_r"] for t in trades if t["pnl_r"] > 0)
    gl = -sum(t["pnl_r"] for t in trades if t["pnl_r"] < 0)
    days_span = max(1.0, (df_ctx.index[-1] - df_ctx.index[0]).total_seconds() / 86400.0)

    # Monthly consistency
    pos_months_pct = 0.0
    if trades:
        tdf = pd.DataFrame(trades)
        tdf["ym"] = pd.to_datetime(tdf["time_iso"]).dt.to_period("M")
        m_pnl = tdf.groupby("ym")["pnl_r"].sum()
        pos_months_pct = round(float((m_pnl > 0).mean()) * 100.0, 1)

    return {
        "total_trades": nt,
        "closed_trades": nt,
        "wins": wins,
        "losses": losses,
        "timeouts": timeouts,
        "win_rate": round(wins / nt * 100.0, 1) if nt else 0.0,
        "profit_factor": round(gp / gl, 2) if gl > 0 else round(gp, 2),
        "net_r": round(eq, 2),
        "expectancy_r": round(eq / nt, 3) if nt else 0.0,
        "max_drawdown_r": round(max_dd, 2),
        "trades_per_day": round(nt / days_span, 2),
        "cost_pct_of_gross": round(total_cost_r / gross_profit_r * 100.0, 1) if gross_profit_r > 0 else 0.0,
        "positive_months_pct": pos_months_pct,
        "trades": list(reversed(trades)),
    }


class LiveScalpingTracker:
    """Pelacak sinyal live untuk Metode 1 (Scalping Breakout MTF)."""

    def __init__(self, cfg: ScalpingConfig = SCALP_CFG) -> None:
        self.cfg = cfg
        self._running: dict[str, Any] | None = None
        self._last_msg: str | None = None

    def reset_running(self) -> None:
        self._running = None

    def evaluate(self, df_ctx: pd.DataFrame) -> TradeSignal:
        row = df_ctx.iloc[-1]
        ts = int(df_ctx.index[-1].timestamp())
        iso = df_ctx.index[-1].isoformat()
        price = float(row["close"])
        a = float(row["atr_m5"])
        h4_b = int(row["h4_bias"])
        m15_d = int(row["m15_dir"])
        m15_e = float(row["m15_ext"])
        vol_ok = bool(row["h1_vol_ok"])

        # 1) Manage running position
        if self._running is not None:
            r = self._running
            d = r["dir"]
            # Guard against anomalous feed spikes (> $30 in one tick)
            if abs(price - r["entry"]) <= 30.0:
                hit_tp = (price >= r["tp"]) if d == 1 else (price <= r["tp"])
                hit_sl = (price <= r["sl"]) if d == 1 else (price >= r["sl"])
                if hit_tp or hit_sl:
                    res = "TAKE PROFIT" if hit_tp else "STOP LOSS"
                    self._last_msg = f"Scalping {'BUY' if d==1 else 'SELL'} selesai: {res}."
                    self._running = None
                    return self.evaluate(df_ctx)
            pnl = d * (price - r["entry"])
            return TradeSignal(
                timestamp=ts,
                time_iso=iso,
                direction="BUY" if d == 1 else "SELL",
                entry=round(r["entry"], 2),
                sl=round(r["sl"], 2),
                tp=round(r["tp"], 2),
                risk_reward=self.cfg.min_rr,
                ai_confidence=0.0,
                method_score=3,
                checks=r["checks"],
                reason=f"POSISI SCALPING RUNNING ({pnl:+.2f}$). Entry {r['entry']:.2f} | TP {r['tp']:.2f} | SL {r['sl']:.2f}.",
                setup_type="RUNNING_TRADE",
                features={},
            )

        # Evaluate last closed M5 candle & squeeze range
        closed = df_ctx.iloc[:-1]
        last_i = len(closed) - 1
        h4_txt = "BULL" if h4_b == 1 else ("BEAR" if h4_b == -1 else "NETRAL")
        m15_txt = "BULL" if m15_d == 1 else ("BEAR" if m15_d == -1 else "NETRAL")

        # Detect current micro squeeze on closed M5 bars
        w_start = max(0, last_i - self.cfg.n_range + 1)
        rh = float(closed["high"].iloc[w_start : last_i + 1].max())
        rl = float(closed["low"].iloc[w_start : last_i + 1].min())
        r_h = rh - rl
        mid = (rh + rl) / 2.0
        a_c = float(closed["atr_m5"].iloc[last_i])
        slope = abs(float(closed["close"].iloc[last_i]) - float(closed["close"].iloc[w_start]))
        squeeze_ok = (self.cfg.squeeze_min * a_c <= r_h <= self.cfg.squeeze_max * a_c) and (slope <= 0.5 * r_h)

        c_row = closed.iloc[last_i]
        body = abs(float(c_row["close"]) - float(c_row["open"]))
        rng_c = max(float(c_row["high"]) - float(c_row["low"]), 1e-6)
        buf = self.cfg.break_buf_atr * a_c
        prev_rh = float(closed["high"].iloc[max(0, last_i - self.cfg.n_range) : last_i].max())
        prev_rl = float(closed["low"].iloc[max(0, last_i - self.cfg.n_range) : last_i].min())
        prev_mid = (prev_rh + prev_rl) / 2.0

        broke_side = 0
        if float(c_row["close"]) > prev_rh + buf:
            broke_side = 1
        elif float(c_row["close"]) < prev_rl - buf:
            broke_side = -1

        candle_ok = (
            body >= self.cfg.break_body_min_atr * a_c
            and body >= self.cfg.break_body_ratio * rng_c
            and rng_c <= self.cfg.break_range_max_atr * a_c
        )
        ctx_aligned = (h4_b != 0 and h4_b == m15_d and abs(m15_e) <= self.cfg.m15_max_ext_atr and vol_ok)

        checks = [
            MethodCheck(
                name="1. Konteks H4 & M15",
                passed=ctx_aligned,
                detail=f"H4: {h4_txt} | M15: {m15_txt} (Ext {m15_e:+.2f} ATR) | ATR H1 {'OK' if vol_ok else 'Ekstrem'}",
            ),
            MethodCheck(
                name="2. Squeeze Mikro M5 (12 bar)",
                passed=squeeze_ok or broke_side != 0,
                detail=f"Range {rl:.2f}–{rh:.2f} ({r_h/a_c:.1f} ATR)" + (" • Terkompresi" if squeeze_ok else " • Belum squeeze"),
            ),
            MethodCheck(
                name="3. Breakout & Ruang Target H1",
                passed=broke_side != 0 and candle_ok and ctx_aligned,
                detail="Breakout valid terkonfirmasi" if (broke_side != 0 and candle_ok) else "Menunggu candle breakout M5 close",
            ),
        ]

        if broke_side != 0 and candle_ok and broke_side == h4_b and broke_side == m15_d and abs(m15_e) <= self.cfg.m15_max_ext_atr and vol_ok:
            sl_dist = min(max(abs(price - prev_mid) + 0.1 * a_c + 0.16, self.cfg.sl_min_atr * a_c), self.cfg.sl_max_usd)
            sl_p = round(price - broke_side * sl_dist, 2)
            tp_p = round(price + broke_side * self.cfg.min_rr * sl_dist, 2)
            if _room_to_target(broke_side, price, tp_p, a_c, row):
                self._running = {
                    "dir": broke_side,
                    "entry": price,
                    "sl": sl_p,
                    "tp": tp_p,
                    "checks": checks,
                }
                return TradeSignal(
                    timestamp=ts,
                    time_iso=iso,
                    direction="BUY" if broke_side == 1 else "SELL",
                    entry=round(price, 2),
                    sl=sl_p,
                    tp=tp_p,
                    risk_reward=self.cfg.min_rr,
                    ai_confidence=0.0,
                    method_score=3,
                    checks=checks,
                    reason=f"ENTRY SCALPING {'BUY' if broke_side==1 else 'SELL'}: Breakout M5 searah H4 ({h4_txt}) & M15 ({m15_txt}). Entry {price:.2f} | SL {sl_p:.2f} | TP {tp_p:.2f}.",
                    setup_type="RUNNING_TRADE",
                    features={},
                )

        # Aba-aba if context & squeeze are both ready
        if ctx_aligned and squeeze_ok:
            side = h4_b
            trig = round(rh + 0.1 * a_c, 2) if side == 1 else round(rl - 0.1 * a_c, 2)
            proj_sl = round(mid - side * max(0.1 * a_c + 0.16, self.cfg.sl_min_atr * a_c), 2)
            proj_risk = min(abs(trig - proj_sl), self.cfg.sl_max_usd)
            proj_tp = round(trig + side * self.cfg.min_rr * proj_risk, 2)
            side_txt = "BUY" if side == 1 else "SELL"
            cond = (
                f"ABA-ABA SCALPING {side_txt}: H4 & M15 {h4_txt}, M5 Squeeze terbentuk ({rl:.2f}–{rh:.2f}). "
                f"Jika candle M5 ini close {'>' if side==1 else '<'} {trig:.2f} dengan body kuat → ENTRY {side_txt} "
                f"(SL ~{proj_sl:.2f}, TP ~{proj_tp:.2f})."
            )
            return TradeSignal(
                timestamp=ts,
                time_iso=iso,
                direction="STANDBY_BUY" if side == 1 else "STANDBY_SELL",
                entry=trig,
                sl=proj_sl,
                tp=proj_tp,
                risk_reward=self.cfg.min_rr,
                ai_confidence=0.0,
                method_score=2,
                checks=checks,
                reason=cond,
                setup_type="ABA_ABA",
                features={},
                trigger_price=trig,
                aba_aba_condition=cond,
            )

        msg = self._last_msg or f"Menunggu setup Scalping M5. H4={h4_txt}, M15={m15_txt}, Squeeze={'YA' if squeeze_ok else 'TIDAK'}."
        self._last_msg = None
        return TradeSignal(
            timestamp=ts,
            time_iso=iso,
            direction="WAIT",
            entry=None,
            sl=None,
            tp=None,
            risk_reward=None,
            ai_confidence=0.0,
            method_score=1 if ctx_aligned else 0,
            checks=checks,
            reason=msg,
            setup_type="NO_SETUP",
            features={},
        )
