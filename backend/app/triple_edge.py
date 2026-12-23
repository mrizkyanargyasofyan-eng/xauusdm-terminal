"""
Dual-Edge XAUUSDm Engine (v6.1):
  1. M1: Momentum Break Base (M15, H4_ALIGNED, 24 jam, cost_r <= 5%, R:R 1:1.2)
  2. M3: FVG Pullback (M15, gap >= 0.70 ATR, searah MS, SL <= 2.4 ATR,
     cost_r <= 11%, Sel-Jum 00:00-17:00 UTC / 07:00-00:00 WIB, R:R 1:1.2)

Dilengkapi ABA-ABA (pre-alert sebelum harga masuk zona) + Syarat Batal (invalidation).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .scalping_m5 import _atr14, compute_h4_bias_series
from .strategy import MethodCheck, TradeSignal

LIVE_TRADES_PATH = Path(__file__).resolve().parent.parent / "models" / "live_trades.json"

SETUP_NAMES = {
    "M1": "M1: Momentum Break Base (M15)",
    "M3": "M3: FVG Pullback (M15)",
    "M4": "M4: SNR Bounce H4 (dalam pengembangan)",
}


def _read_live_trades() -> list[dict[str, Any]]:
    if not LIVE_TRADES_PATH.exists():
        return []
    try:
        with open(LIVE_TRADES_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _append_live_trade(record: dict[str, Any]) -> None:
    trades = _read_live_trades()
    trades.append(record)
    LIVE_TRADES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LIVE_TRADES_PATH, "w", encoding="utf-8") as fh:
        json.dump(trades, fh, indent=2)


def clear_live_trades() -> None:
    LIVE_TRADES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LIVE_TRADES_PATH, "w", encoding="utf-8") as fh:
        json.dump([], fh, indent=2)


def get_live_trades_stats() -> dict[str, Any]:
    trades = _read_live_trades()
    n = len(trades)
    if n == 0:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_r": 0.0,
            "expectancy_r": 0.0,
            "max_drawdown_r": 0.0,
            "trades_per_day": 0.0,
            "by_setup": [],
            "by_year": [],
            "trades": [],
        }
    rs = np.array([float(t["pnl_r"]) for t in trades], dtype=float)
    wins = sum(int(t["win"]) for t in trades)
    gp = float(rs[rs > 0].sum())
    gl = float(abs(rs[rs < 0].sum()))
    eq = peak = max_dd = 0.0
    for r in rs:
        eq += float(r)
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)

    by_setup = []
    for sid in ("M1", "M3", "M4"):
        sub = [t for t in trades if t["setup"] == sid]
        if not sub:
            continue
        srs = np.array([float(t["pnl_r"]) for t in sub], dtype=float)
        by_setup.append(
            {
                "setup": sid,
                "name": SETUP_NAMES.get(sid, sid),
                "trades": len(sub),
                "wr": round(sum(int(t["win"]) for t in sub) / len(sub) * 100.0, 1),
                "net_r": round(float(srs.sum()), 2),
                "exp_r": round(float(srs.mean()), 3),
            }
        )

    return {
        "total_trades": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate": round(wins / n * 100.0, 1),
        "profit_factor": round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0),
        "net_r": round(float(rs.sum()), 2),
        "expectancy_r": round(float(rs.mean()), 3),
        "max_drawdown_r": round(max_dd, 2),
        "trades_per_day": round(n, 2),
        "by_setup": by_setup,
        "by_year": [],
        # Tampilkan 50 trade terbaru saja; statistik WR/total/NetR dihitung dari SEMUA data
        "trades": list(reversed(trades[-50:])),
    }


@dataclass
class TripleConfig:
    m1_hour_start: int = 0       # 24 jam penuh (tanpa BLOCK)
    m1_hour_end: int = 24
    m1_max_cost_r: float = 0.05  # Filter biaya spread+slippage <= 5% SL
    m3_hour_start: int = 0       # 07:00-00:00 WIB (tanpa LATE_NY)
    m3_hour_end: int = 17
    m3_skip_monday: bool = True
    m3_require_ms: bool = True
    m3_max_risk_atr: float = 2.4
    m3_max_cost_r: float = 0.11
    m3_min_gap_atr: float = 0.70
    m3_rr: float = 1.2
    m3_max_age_bars: int = 24
    max_spread: float = 0.25
    slippage: float = 0.10
    # M1 params
    m1_base_bars: int = 8
    m1_body_ratio: float = 0.65
    m1_rr: float = 1.2
    # M4 (SNR Bounce searah H4 dalam pengembangan) params
    m4_enabled: bool = True
    m4_require_h4: bool = True
    m4_tol: float = 1.50
    m4_max_entry_dist: float = 5.50
    m4_sl_usd: float = 12.00
    m4_rr: float = 1.0
    m4_max_bars: int = 48
    ms_fractal_k: int = 4
    time_stop_m15: int = 24


TRIPLE_CFG = TripleConfig()


def _get_snr_pivots(df: pd.DataFrame, k: int = 3, shift_hours: int = 1) -> list[tuple[pd.Timestamp, int, float]]:
    """Extract causal H1/H4 pivot levels: (available_time, +1 support / -1 resistance, price)."""
    if df.empty or len(df) < 2 * k + 1:
        return []
    hi = df["high"].values
    lo = df["low"].values
    out: list[tuple[pd.Timestamp, int, float]] = []
    for i in range(k, len(df) - k):
        wh = hi[i - k : i + k + 1]
        wl = lo[i - k : i + k + 1]
        t_av = df.index[i + k] + pd.Timedelta(hours=shift_hours)
        if hi[i] == np.max(wh) and np.sum(wh == hi[i]) == 1:
            out.append((t_av, -1, float(hi[i])))
        if lo[i] == np.min(wl) and np.sum(wl == lo[i]) == 1:
            out.append((t_av, 1, float(lo[i])))
    return out


def _attach_h4_bias(df: pd.DataFrame, df_h4: pd.DataFrame, step_min: int) -> pd.DataFrame:
    out = df.copy()
    if "spread" not in out.columns:
        out["spread"] = 0.16
    out["atr"] = _atr14(out).clip(lower=0.2)
    out["e20"] = out["close"].ewm(span=20, adjust=False).mean()
    out["e50"] = out["close"].ewm(span=50, adjust=False).mean()

    h4_b = compute_h4_bias_series(df_h4)
    h4_tbl = h4_b.assign(t=h4_b.index).sort_values("t")
    key = pd.DataFrame({"t": out.index + pd.Timedelta(minutes=step_min)}).sort_values("t")
    merged = pd.merge_asof(key, h4_tbl[["t", "h4_bias"]], on="t", direction="backward")
    out["h4_bias"] = merged["h4_bias"].fillna(0).astype(int).values
    return out


def _compute_ms_series(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, k: int = 4) -> np.ndarray:
    """Causal fractal swing Market Structure: +1 BULL, -1 BEAR, 0 NETRAL."""
    n = len(cl)
    piv_hi = np.full(n, np.nan)
    piv_lo = np.full(n, np.nan)
    for i in range(k, n - k):
        wh = hi[i - k : i + k + 1]
        wl = lo[i - k : i + k + 1]
        if hi[i] == np.max(wh) and np.sum(wh == hi[i]) == 1:
            piv_hi[i + k] = hi[i]
        if lo[i] == np.min(wl) and np.sum(wl == lo[i]) == 1:
            piv_lo[i + k] = lo[i]

    ms_arr = np.zeros(n, dtype=int)
    last_sh = last_sl = np.nan
    ms_dir = 0
    for i in range(min(30, n), n):
        if not np.isnan(piv_hi[i]):
            last_sh = piv_hi[i]
        if not np.isnan(piv_lo[i]):
            last_sl = piv_lo[i]
        if not np.isnan(last_sh) and not np.isnan(last_sl):
            if cl[i] > last_sh and cl[i - 1] <= last_sh:
                ms_dir = 1
            elif cl[i] < last_sl and cl[i - 1] >= last_sl:
                ms_dir = -1
        ms_arr[i] = ms_dir
    return ms_arr


def _sim_fixed_rr(
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    idx: int,
    d: int,
    entry: float,
    sl: float,
    rr: float,
    cost_r: float,
    time_stop: int,
) -> tuple[int, float, str, int]:
    risk = abs(entry - sl)
    if risk <= 1e-6:
        return 0, 0.0, "INVALID", idx
    tp = entry + d * rr * risk
    end = min(len(hi), idx + 1 + time_stop)
    for j in range(idx + 1, end):
        if (lo[j] <= sl) if d == 1 else (hi[j] >= sl):
            return 0, -1.0 - cost_r, "LOSS", j
        if (hi[j] >= tp) if d == 1 else (lo[j] <= tp):
            return 1, rr - cost_r, "WIN_TP", j
    last = min(max(idx + 1, end - 1), len(cl) - 1)
    rem = d * (float(cl[last]) - entry) / risk
    return (1 if rem > 0 else 0), rem - cost_r, "TIMEOUT", last


def backtest_triple_edge(
    df_m5_raw: pd.DataFrame,
    df_m15_raw: pd.DataFrame,
    df_h1_raw: pd.DataFrame,
    df_h4_raw: pd.DataFrame,
    cfg: TripleConfig = TRIPLE_CFG,
) -> dict[str, Any]:
    df15 = _attach_h4_bias(df_m15_raw, df_h4_raw, 15)
    all_trades: list[dict[str, Any]] = []

    op = df15["open"].values
    hi = df15["high"].values
    lo = df15["low"].values
    cl = df15["close"].values
    atr = df15["atr"].values
    e20 = df15["e20"].values
    e50 = df15["e50"].values
    spr = df15["spread"].values
    h4b = df15["h4_bias"].values
    hrs = df15.index.hour.values
    dows = df15.index.day_of_week.values
    ms_arr = _compute_ms_series(hi, lo, cl, cfg.ms_fractal_k)

    active_fvgs: list[tuple[int, float, float, int]] = []
    pivs = sorted(
        _get_snr_pivots(df_h1_raw, k=3, shift_hours=1) + _get_snr_pivots(df_h4_raw, k=3, shift_hours=4),
        key=lambda x: x[0],
    )
    p_ptr = 0
    sup_lvls: list[tuple[float, pd.Timestamp]] = []
    res_lvls: list[tuple[float, pd.Timestamp]] = []
    busy_m1 = -1
    busy_m3 = -1
    busy_m4 = -1
    for i in range(30, len(df15) - 2):
        ts = df15.index[i]
        hr = int(hrs[i])
        dw = int(dows[i])
        sp = float(spr[i])
        a = float(atr[i])

        while p_ptr < len(pivs) and pivs[p_ptr][0] <= ts:
            pt, kind, lvl = pivs[p_ptr]
            if kind == 1:
                sup_lvls.append((lvl, pt))
            else:
                res_lvls.append((lvl, pt))
            p_ptr += 1
        cut = ts - pd.Timedelta(days=20)
        if len(sup_lvls) > 25:
            sup_lvls = [x for x in sup_lvls if x[1] >= cut][-20:]
        if len(res_lvls) > 25:
            res_lvls = [x for x in res_lvls if x[1] >= cut][-20:]

        if abs(cl[i - 1] - op[i - 1]) >= 0.8 * a:
            if lo[i] > hi[i - 2] and (lo[i] - hi[i - 2]) >= cfg.m3_min_gap_atr * a and e20[i] > e50[i]:
                active_fvgs.append((1, float(lo[i]), float(hi[i - 2]), i))
            elif hi[i] < lo[i - 2] and (lo[i - 2] - hi[i]) >= cfg.m3_min_gap_atr * a and e20[i] < e50[i]:
                active_fvgs.append((-1, float(lo[i - 2]), float(hi[i]), i))
        if len(active_fvgs) > 15:
            active_fvgs = [f for f in active_fvgs if i - f[3] <= cfg.m3_max_age_bars]

        if sp > cfg.max_spread:
            continue

        rng = max(hi[i] - lo[i], 1e-6)
        br = abs(cl[i] - op[i]) / rng
        eb = float(op[i + 1])

        # M1: Momentum Break Base (24 jam, H4_ALIGNED, cost_r <= 5%, R:R 1:1.2)
        if cfg.m1_hour_start <= hr < cfg.m1_hour_end and i > busy_m1:
            bh = float(np.max(hi[i - cfg.m1_base_bars : i]))
            bl = float(np.min(lo[i - cfg.m1_base_bars : i]))
            if 0.8 * a <= (bh - bl) <= 3.2 * a and br >= cfg.m1_body_ratio and 0.8 * a <= rng <= 2.3 * a:
                d = 1 if (cl[i] > bh and cl[i] > op[i] and e20[i] > e50[i] and h4b[i] == 1) else (
                    -1 if (cl[i] < bl and cl[i] < op[i] and e20[i] < e50[i] and h4b[i] == -1) else 0
                )
                if d != 0:
                    entry = eb + d * cfg.slippage
                    sl = (bl - 0.15 * a - sp) if d == 1 else (bh + 0.15 * a + sp)
                    risk = d * (entry - sl)
                    cr = (sp + cfg.slippage) / risk if risk > 0 else 9.9
                    if 0.5 * a <= risk <= 3.5 * a and cr <= cfg.m1_max_cost_r:
                        w, pnl_r, out_str, _ = _sim_fixed_rr(hi, lo, cl, i + 1, d, entry, sl, cfg.m1_rr, cr, cfg.time_stop_m15)
                        all_trades.append(
                            {
                                "timestamp": int(ts.timestamp()),
                                "time_iso": ts.isoformat(),
                                "year": int(ts.year),
                                "setup": "M1",
                                "setup_type": SETUP_NAMES["M1"],
                                "direction": "BUY" if d == 1 else "SELL",
                                "timeframe": "15m",
                                "entry": round(entry, 2),
                                "sl": round(sl, 2),
                                "tp1": round(entry + d * risk, 2),
                                "tp2": round(entry + d * cfg.m1_rr * risk, 2),
                                "outcome": out_str,
                                "win": w,
                                "pnl_r": round(pnl_r, 3),
                                "entry_reason": f"Break Base M15 {bl:.2f}–{bh:.2f} searah H4, body {br*100:.0f}% (≥65%), biaya ≤5%",
                            }
                        )
                        busy_m1 = i + 4

        # M3: FVG Pullback (Sel-Jum 00-17 UTC, gap >= 0.70 ATR, MS aligned, SL <= 2.4 ATR, cost_r <= 11%)
        kept = []
        trig = False
        for d, top, bot, cidx in active_fvgs:
            age = i - cidx
            if age > cfg.m3_max_age_bars:
                continue
            if (d == 1 and cl[i] < bot) or (d == -1 and cl[i] > top):
                continue
            hit = (lo[i] <= top and cl[i] > bot and cl[i] > op[i]) if d == 1 else (hi[i] >= bot and cl[i] < top and cl[i] < op[i])
            ms_ok = (not cfg.m3_require_ms) or (d == ms_arr[i])
            mon_ok = (not cfg.m3_skip_monday) or (dw != 0)
            if (
                cfg.m3_hour_start <= hr < cfg.m3_hour_end
                and age >= 2
                and i > busy_m3
                and not trig
                and hit
                and ms_ok
                and mon_ok
                and ((d == 1 and h4b[i] != -1) or (d == -1 and h4b[i] != 1))
            ):
                entry = eb + d * cfg.slippage
                sl = (bot - 0.2 * a - sp) if d == 1 else (top + 0.2 * a + sp)
                risk = d * (entry - sl)
                cr = (sp + cfg.slippage) / risk if risk > 0 else 9.9
                if 0.5 * a <= risk <= cfg.m3_max_risk_atr * a and cr <= cfg.m3_max_cost_r:
                    w, pnl_r, out_str, _ = _sim_fixed_rr(hi, lo, cl, i + 1, d, entry, sl, cfg.m3_rr, cr, cfg.time_stop_m15)
                    all_trades.append(
                        {
                            "timestamp": int(ts.timestamp()),
                            "time_iso": ts.isoformat(),
                            "year": int(ts.year),
                            "setup": "M3",
                            "setup_type": SETUP_NAMES["M3"],
                            "direction": "BUY" if d == 1 else "SELL",
                            "timeframe": "15m",
                            "entry": round(entry, 2),
                            "sl": round(sl, 2),
                            "tp1": round(entry + d * risk, 2),
                            "tp2": round(entry + d * cfg.m3_rr * risk, 2),
                            "outcome": out_str,
                            "win": w,
                            "pnl_r": round(pnl_r, 3),
                            "entry_reason": f"Pullback FVG {bot:.2f}–{top:.2f} searah MS & tidak lawan H4",
                        }
                    )
                    busy_m3 = i + 4
                    trig = True
                    continue
            kept.append((d, top, bot, cidx))
        active_fvgs = kept

        # M4: SNR Bounce 2-Arah (dalam pengembangan, 24 jam, SL=TP=$8, maks jarak $5.50 dari zona)
        if cfg.m4_enabled and i > busy_m4:
            d4 = 0
            hit_lvl4 = 0.0
            for lvl, _ in reversed(sup_lvls):
                if lvl - cfg.m4_tol <= lo[i] <= lvl + cfg.m4_tol and cl[i] > lvl and cl[i] > op[i]:
                    d4, hit_lvl4 = 1, lvl
                    break
            if d4 == 0:
                for lvl, _ in reversed(res_lvls):
                    if lvl - cfg.m4_tol <= hi[i] <= lvl + cfg.m4_tol and cl[i] < lvl and cl[i] < op[i]:
                        d4, hit_lvl4 = -1, lvl
                        break
            if d4 != 0 and cfg.m4_require_h4 and d4 != int(h4b[i]):
                d4 = 0
            if d4 != 0:
                entry = eb + d4 * cfg.slippage
                dist_lvl = abs(entry - hit_lvl4)
                if dist_lvl <= cfg.m4_max_entry_dist:
                    sl = entry - d4 * cfg.m4_sl_usd
                    cr = (sp + cfg.slippage) / cfg.m4_sl_usd
                    w, pnl_r, out_str, _ = _sim_fixed_rr(hi, lo, cl, i + 1, d4, entry, sl, cfg.m4_rr, cr, cfg.m4_max_bars)
                    all_trades.append(
                        {
                            "timestamp": int(ts.timestamp()),
                            "time_iso": ts.isoformat(),
                            "year": int(ts.year),
                            "setup": "M4",
                            "setup_type": SETUP_NAMES["M4"],
                            "direction": "BUY" if d4 == 1 else "SELL",
                            "timeframe": "15m",
                            "entry": round(entry, 2),
                            "sl": round(sl, 2),
                            "tp1": round(entry + d4 * cfg.m4_sl_usd, 2),
                            "tp2": round(entry + d4 * cfg.m4_rr * cfg.m4_sl_usd, 2),
                            "outcome": out_str,
                            "win": w,
                            "pnl_r": round(pnl_r, 3),
                            "entry_reason": f"Pantulan {'Support' if d4==1 else 'Resistance'} {hit_lvl4:.2f} searah H4 (jarak ${dist_lvl:.2f})",
                        }
                    )
                    busy_m4 = i + 4

    all_trades.sort(key=lambda t: t["timestamp"])
    total_days = max((df15.index[-1] - df15.index[0]).days * 5.0 / 7.0, 1.0)

    def _stats(tr_list: list[dict[str, Any]], days: float) -> dict[str, Any]:
        n = len(tr_list)
        if n == 0:
            return {
                "total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                "profit_factor": 0.0, "net_r": 0.0, "expectancy_r": 0.0,
                "max_drawdown_r": 0.0, "trades_per_day": 0.0,
                "by_setup": [], "by_year": [], "trades": [],
            }
        rs = np.array([t["pnl_r"] for t in tr_list], dtype=float)
        wins = sum(t["win"] for t in tr_list)
        gp = float(rs[rs > 0].sum())
        gl = float(abs(rs[rs < 0].sum()))
        eq = peak = max_dd = 0.0
        for r in rs:
            eq += float(r)
            peak = max(peak, eq)
            max_dd = max(max_dd, peak - eq)

        by_setup = []
        for sid in ("M1", "M3", "M4"):
            sub = [t for t in tr_list if t["setup"] == sid]
            if not sub:
                continue
            srs = np.array([t["pnl_r"] for t in sub], dtype=float)
            by_setup.append(
                {
                    "setup": sid,
                    "name": SETUP_NAMES[sid],
                    "trades": len(sub),
                    "wr": round(sum(t["win"] for t in sub) / len(sub) * 100.0, 1),
                    "net_r": round(float(srs.sum()), 2),
                    "exp_r": round(float(srs.mean()), 3),
                }
            )

        years_map: dict[int, list[dict[str, Any]]] = {}
        for t in tr_list:
            years_map.setdefault(t["year"], []).append(t)
        by_year = [
            {
                "year": yr,
                "trades": len(g),
                "wr": round(sum(t["win"] for t in g) / len(g) * 100.0, 1),
                "net_r": round(float(sum(t["pnl_r"] for t in g)), 2),
            }
            for yr, g in sorted(years_map.items())
        ]

        return {
            "total_trades": n,
            "wins": wins,
            "losses": n - wins,
            "win_rate": round(wins / n * 100.0, 1),
            "profit_factor": round(gp / gl, 2) if gl > 0 else 99.0,
            "net_r": round(float(rs.sum()), 2),
            "expectancy_r": round(float(rs.mean()), 3),
            "max_drawdown_r": round(max_dd, 2),
            "trades_per_day": round(n / max(days, 1.0), 2),
            "by_setup": by_setup,
            "by_year": by_year,
            "trades": list(reversed(tr_list[-50:])),
        }

    k_split = int(len(all_trades) * 0.80)
    full_stats = _stats(all_trades, total_days)
    test_stats = _stats(all_trades[k_split:], max(total_days * 0.20, 1.0))

    return {
        "engine": "6.1-dual-edge",
        "date_range": f"{df15.index[0].strftime('%Y-%m-%d')} s/d {df15.index[-1].strftime('%Y-%m-%d')}",
        "bars": {"m5": len(df_m5_raw), "m15": len(df15), "h1": len(df_h1_raw), "h4": len(df_h4_raw)},
        "full": full_stats,
        "test_20": test_stats,
    }


class LiveTripleTracker:
    """Pelacak sinyal live Dual-Edge v6.1 dengan 4 filter tambahan & ABA-ABA."""

    def __init__(self, cfg: TripleConfig = TRIPLE_CFG) -> None:
        self.cfg = cfg
        self._running: dict[str, Any] | None = None
        self._last_msg: str | None = None

    def reset_running(self) -> None:
        self._running = None

    def evaluate(
        self,
        df_m5_raw: pd.DataFrame,
        df_m15_raw: pd.DataFrame,
        df_h1_raw: pd.DataFrame,
        df_h4_raw: pd.DataFrame,
    ) -> dict[str, Any]:
        df15 = _attach_h4_bias(df_m15_raw.iloc[-180:], df_h4_raw.iloc[-120:], 15)
        r15 = df15.iloc[-2]  # last closed M15 candle
        live_row = df15.iloc[-1]
        ts = df15.index[-1]
        ts_int = int(ts.timestamp())
        iso = ts.isoformat()
        price = float(live_row["close"])
        hr = int(ts.hour)
        dw = int(ts.dayofweek)
        sess_label = "ASIA" if hr < 7 else ("LONDON" if hr < 12 else ("OVERLAP" if hr < 17 else "LATE_NY"))
        m3_open = (self.cfg.m3_hour_start <= hr < self.cfg.m3_hour_end) and ((not self.cfg.m3_skip_monday) or dw != 0)
        sp = float(live_row.get("spread", 0.16))
        h4_b = int(r15["h4_bias"])
        h4_txt = "BULL" if h4_b == 1 else ("BEAR" if h4_b == -1 else "NETRAL")
        e20_15, e50_15 = float(r15["e20"]), float(r15["e50"])
        a15 = float(r15["atr"])
        regime = "TREND_UP" if e20_15 > e50_15 else "TREND_DOWN"

        op15, hi15, lo15, cl15, atr15, e20s, e50s = (
            df15["open"].values, df15["high"].values, df15["low"].values,
            df15["close"].values, df15["atr"].values, df15["e20"].values, df15["e50"].values,
        )
        ms_arr = _compute_ms_series(hi15[:-1], lo15[:-1], cl15[:-1], self.cfg.ms_fractal_k)
        ms_now = int(ms_arr[-1]) if len(ms_arr) else 0
        ms_txt = "BULL" if ms_now == 1 else ("BEAR" if ms_now == -1 else "NETRAL")

        # M1 8-bar M15 base
        win_prev = df15.iloc[-(self.cfg.m1_base_bars + 2) : -2]
        bh_prev, bl_prev = float(win_prev["high"].max()), float(win_prev["low"].min())
        win_now = df15.iloc[-(self.cfg.m1_base_bars + 1) : -1]
        bh_now, bl_now = float(win_now["high"].max()), float(win_now["low"].min())
        base_span = bh_now - bl_now
        base_ok = 0.8 * a15 <= base_span <= 3.2 * a15

        # M3 latest active strong FVG (gap >= 0.70 * ATR) aligned with MS
        fvg_zone: dict[str, Any] | None = None
        fvgs: list[tuple[int, float, float, int]] = []
        n15 = len(df15) - 1
        for i in range(max(2, n15 - 30), n15):
            if abs(cl15[i - 1] - op15[i - 1]) >= 0.8 * atr15[i]:
                if lo15[i] > hi15[i - 2] and (lo15[i] - hi15[i - 2]) >= self.cfg.m3_min_gap_atr * atr15[i] and e20s[i] > e50s[i]:
                    fvgs.append((1, float(lo15[i]), float(hi15[i - 2]), i))
                elif hi15[i] < lo15[i - 2] and (lo15[i - 2] - hi15[i]) >= self.cfg.m3_min_gap_atr * atr15[i] and e20s[i] < e50s[i]:
                    fvgs.append((-1, float(lo15[i - 2]), float(hi15[i]), i))
        valid_fvgs = []
        for d, top, bot, cidx in fvgs:
            if (n15 - 1) - cidx > self.cfg.m3_max_age_bars:
                continue
            if (d == 1 and h4_b == -1) or (d == -1 and h4_b == 1):
                continue
            if self.cfg.m3_require_ms and d != ms_now:
                continue
            broken = any((cl15[k] < bot) if d == 1 else (cl15[k] > top) for k in range(cidx + 1, n15))
            if not broken:
                valid_fvgs.append((d, top, bot, cidx))
        if valid_fvgs:
            fd, ftop, fbot, fcidx = min(valid_fvgs, key=lambda f: abs(price - (f[1] + f[2]) / 2.0))
            fvg_zone = {
                "direction": "BUY" if fd == 1 else "SELL",
                "top": round(ftop, 2),
                "bot": round(fbot, 2),
                "age": (n15 - 1) - fcidx,
            }

        # M4 nearest H1/H4 SNR levels (2-way bounce, experimental)
        pivs_live = sorted(
            _get_snr_pivots(df_h1_raw.iloc[-180:], k=3, shift_hours=1)
            + _get_snr_pivots(df_h4_raw.iloc[-120:], k=3, shift_hours=4),
            key=lambda x: x[0],
        )
        sup_live = [lvl for pt, kind, lvl in pivs_live if pt <= ts and kind == 1][-15:]
        res_live = [lvl for pt, kind, lvl in pivs_live if pt <= ts and kind == -1][-15:]
        sup_below = [lvl for lvl in sup_live if lvl <= price + self.cfg.m4_tol]
        res_above = [lvl for lvl in res_live if lvl >= price - self.cfg.m4_tol]
        near_sup = round(max(sup_below), 2) if sup_below else (round(sup_live[-1], 2) if sup_live else None)
        near_res = round(min(res_above), 2) if res_above else (round(res_live[-1], 2) if res_live else None)

        common_levels = {
            "regime": regime,
            "session": sess_label,
            "h4_bias": f"{h4_txt} • MS {ms_txt}",
            "spread": round(sp, 3),
            "max_spread": self.cfg.max_spread,
            "base_high": round(bh_now, 2),
            "base_low": round(bl_now, 2),
            "supply_zone": {"proximal": near_res, "distal": round(near_res + self.cfg.m4_tol, 2), "score": 1} if near_res is not None else None,
            "demand_zone": {"proximal": near_sup, "distal": round(near_sup - self.cfg.m4_tol, 2), "score": 1} if near_sup is not None else None,
            "fvg_zone": fvg_zone,
        }

        if self._running is not None:
            r = self._running
            d = r["dir"]
            if abs(price - r["entry"]) <= 45.0:
                closed_outcome: str | None = None
                if (d == 1 and price <= r["sl"]) or (d == -1 and price >= r["sl"]):
                    closed_outcome = "LOSS"
                elif (d == 1 and price >= r["tp2"]) or (d == -1 and price <= r["tp2"]):
                    closed_outcome = "WIN_TP"
                if closed_outcome is not None:
                    risk = max(abs(r["entry"] - r["sl"]), 1e-6)
                    exit_p = r["tp2"] if closed_outcome == "WIN_TP" else r["sl"]
                    pnl_usd = d * (exit_p - r["entry"])
                    pnl_r = pnl_usd / risk
                    _append_live_trade(
                        {
                            "timestamp": int(datetime.now(timezone.utc).timestamp()),
                            "time_iso": r.get("entry_time_iso", iso),
                            "exit_time_iso": datetime.now(timezone.utc).isoformat(),
                            "year": int(ts.year),
                            "setup": r["setup"],
                            "setup_type": SETUP_NAMES.get(r["setup"], r["setup"]),
                            "direction": "BUY" if d == 1 else "SELL",
                            "timeframe": "15m",
                            "entry": round(float(r["entry"]), 2),
                            "sl": round(float(r["sl"]), 2),
                            "tp1": round(float(r["tp1"]), 2),
                            "tp2": round(float(r["tp2"]), 2),
                            "outcome": closed_outcome,
                            "win": 1 if closed_outcome == "WIN_TP" else 0,
                            "pnl_r": round(float(pnl_r), 3),
                            "entry_reason": r.get("entry_reason", ""),
                        }
                    )
                    self._last_msg = f"{r['setup']} {'BUY' if d==1 else 'SELL'} selesai otomatis: {'TP HIT!' if closed_outcome == 'WIN_TP' else 'STOP LOSS.'}"
                    self._running = None
            if self._running is not None:
                pnl = d * (price - r["entry"])
                rr_lbl = "1:1" if r["setup"] == "M4" else "1:1.2"
                rr_num = 1.0 if r["setup"] == "M4" else 1.2
                reason_txt = r.get("entry_reason", "")
                return {
                    **common_levels,
                    "signal": TradeSignal(
                        timestamp=ts_int,
                        time_iso=iso,
                        direction="BUY" if d == 1 else "SELL",
                        entry=round(r["entry"], 2),
                        sl=round(r["sl"], 2),
                        tp=round(r["tp2"], 2),
                        risk_reward=rr_num,
                        ai_confidence=0.0,
                        method_score=2,
                        checks=r["checks"],
                        reason=reason_txt or f"RUNNING {r['setup']} ({pnl:+.2f}$). TP {r['tp2']:.2f} ({rr_lbl}) | SL {r['sl']:.2f}.",
                        setup_type="RUNNING_TRADE",
                        features={},
                        trigger_price=round(r["entry"], 2),
                        aba_aba_condition=r.get("invalidation", ""),
                    ).to_dict(),
                    "tp1": round(r["tp1"], 2),
                    "tp2": round(r["tp2"], 2),
                    "tp1_hit": False,
                    "aba_aba": None,
                }

        aba_list: list[dict[str, str]] = []
        triggered: dict[str, Any] | None = None

        # --- M1: Momentum Break Base (M15, 24 jam, H4_ALIGNED, cost_r <= 5%) ---
        m1_detail = ""
        m1_triggered = False
        if h4_b == 0:
            m1_detail = f"H4 Bias NETRAL • Butuh searah H4 (Base {bl_now:.2f}–{bh_now:.2f})"
        elif (h4_b == 1 and e20_15 <= e50_15) or (h4_b == -1 and e20_15 >= e50_15):
            m1_detail = f"EMA M15 belum searah H4 {h4_txt}"
        else:
            d15 = h4_b
            rng15 = max(float(r15["high"]) - float(r15["low"]), 1e-6)
            br15 = abs(float(r15["close"]) - float(r15["open"])) / rng15
            if (
                0.8 * a15 <= (bh_prev - bl_prev) <= 3.2 * a15
                and br15 >= self.cfg.m1_body_ratio
                and 0.8 * a15 <= rng15 <= 2.3 * a15
                and sp <= self.cfg.max_spread
            ):
                if (d15 == 1 and float(r15["close"]) > bh_prev and float(r15["close"]) > float(r15["open"])) or (
                    d15 == -1 and float(r15["close"]) < bl_prev and float(r15["close"]) < float(r15["open"])
                ):
                    sl_p = (bl_prev - 0.15 * a15 - sp) if d15 == 1 else (bh_prev + 0.15 * a15 + sp)
                    risk = d15 * (price - sl_p)
                    if risk > 0 and 0.5 * a15 <= risk <= 3.5 * a15 and (sp + self.cfg.slippage) / risk <= self.cfg.m1_max_cost_r:
                        m1_triggered = True
                        triggered = {
                            "setup": "M1", "dir": d15, "entry": price, "sl": sl_p,
                            "tp1": price + d15 * risk, "tp2": price + d15 * self.cfg.m1_rr * risk,
                            "invalidation": f"SL di luar base {sl_p:.2f} (ditutup otomatis oleh sistem saat TP/SL kena).",
                            "entry_reason": f"Break Base M15 {bl_prev:.2f}–{bh_prev:.2f} searah H4 {h4_txt}, body {br15*100:.0f}% (≥65%), rasio biaya ≤5%.",
                        }
                        m1_detail = f"TERPICU {'BUY' if d15==1 else 'SELL'} breakout base {bl_prev:.2f}–{bh_prev:.2f}"
            if not m1_triggered:
                if base_ok:
                    trig_lvl = bh_now if d15 == 1 else bl_now
                    inv_lvl = bl_now if d15 == 1 else bh_now
                    m1_detail = f"ABA-ABA {'BUY' if d15==1 else 'SELL'} {'>' if d15==1 else '<'} {trig_lvl:.2f} (batal close {'<' if d15==1 else '>'} {inv_lvl:.2f} | biaya ≤5%)"
                    aba_list.append({
                        "setup": "M1",
                        "name": SETUP_NAMES["M1"],
                        "direction": "BUY" if d15 == 1 else "SELL",
                        "zone": f"Base M15 {bl_now:.2f}–{bh_now:.2f}",
                        "reason": f"Arah H4 {h4_txt} & EMA M15 searah; menunggu breakout konsolidasi (Base) dengan biaya spread ≤ 5%.",
                        "trigger": f"Entry jika candle M15 close {'>' if d15==1 else '<'} {trig_lvl:.2f} (body ≥ 65%, rasio biaya ≤ 5%).",
                        "invalidation": f"BATAL jika candle M15 close menembus luar base ({'<' if d15==1 else '>'} {inv_lvl:.2f}) atau tren H4 berubah.",
                    })
                else:
                    m1_detail = f"Menunggu base rapi (lebar {base_span:.2f}$, ideal {0.8*a15:.2f}–{3.2*a15:.2f}$)"

        # --- M3: FVG Pullback (M15, Sel-Jum 07:00-00:00 WIB, gap>=0.70 ATR, MS aligned, SL<=2.4 ATR, cost<=11%) ---
        m3_detail = ""
        m3_triggered = False
        if self.cfg.m3_skip_monday and dw == 0:
            m3_detail = "Libur hari Senin (M1 tetap aktif 24 jam)"
        elif not (self.cfg.m3_hour_start <= hr < self.cfg.m3_hour_end):
            m3_detail = "Istirahat sesi LATE_NY (00:00–07:00 WIB) • M1 tetap aktif 24 jam"
        elif fvg_zone is None:
            m3_detail = f"Belum ada FVG kuat (gap ≥ 0.70×ATR) searah MS {ms_txt} & H4 {h4_txt}"
        else:
            fd = 1 if fvg_zone["direction"] == "BUY" else -1
            ftop, fbot = fvg_zone["top"], fvg_zone["bot"]
            in_fvg = (float(r15["low"]) <= ftop and float(r15["close"]) > fbot and float(r15["close"]) > float(r15["open"])) if fd == 1 else (float(r15["high"]) >= fbot and float(r15["close"]) < ftop and float(r15["close"]) < float(r15["open"]))
            if in_fvg and sp <= self.cfg.max_spread:
                sl_f = (fbot - 0.2 * a15 - sp) if fd == 1 else (ftop + 0.2 * a15 + sp)
                risk = fd * (price - sl_f)
                if risk > 0 and 0.5 * a15 <= risk <= self.cfg.m3_max_risk_atr * a15 and (sp + self.cfg.slippage) / risk <= self.cfg.m3_max_cost_r:
                    m3_triggered = True
                    if triggered is None:
                        triggered = {
                            "setup": "M3", "dir": fd, "entry": price, "sl": sl_f,
                            "tp1": price + fd * risk, "tp2": price + fd * self.cfg.m3_rr * risk,
                            "invalidation": f"SL di luar celah FVG {sl_f:.2f} (ditutup otomatis oleh sistem saat TP/SL kena).",
                            "entry_reason": f"Pullback retest FVG {fbot:.2f}–{ftop:.2f} searah MS {ms_txt} & tidak lawan H4 {h4_txt}.",
                        }
                    m3_detail = f"TERPICU {'BUY' if fd==1 else 'SELL'} retest FVG {fbot:.2f}–{ftop:.2f}"
            if not m3_triggered:
                inv_f = fbot if fd == 1 else ftop
                m3_detail = f"ABA-ABA {'BUY' if fd==1 else 'SELL'} FVG {fbot:.2f}–{ftop:.2f} (MS {ms_txt} | batal close {'<' if fd==1 else '>'} {inv_f:.2f})"
                aba_list.append({
                    "setup": "M3",
                    "name": SETUP_NAMES["M3"],
                    "direction": fvg_zone["direction"],
                    "zone": f"FVG M15 {fbot:.2f}–{ftop:.2f} (MS {ms_txt})",
                    "reason": f"Ada celah FVG kuat (≥ 0.70×ATR) searah Market Structure {ms_txt} & tidak lawan H4 {h4_txt}.",
                    "trigger": f"Entry saat retest FVG & close bertahan {fvg_zone['direction']} (SL ≤ 2.4×ATR, biaya ≤ 11%).",
                    "invalidation": f"BATAL otomatis jika candle M15 close menembus penuh keluar FVG ({'<' if fd==1 else '>'} {inv_f:.2f}).",
                })

        # --- M4: SNR Bounce searah H4 (dalam pengembangan, 24 jam, SL=TP=$12) ---
        m4_detail = ""
        m4_triggered = False
        if not self.cfg.m4_enabled:
            m4_detail = "Nonaktif"
        elif sp > self.cfg.max_spread:
            m4_detail = f"Spread tinggi (${sp:.2f} > ${self.cfg.max_spread:.2f})"
        elif self.cfg.m4_require_h4 and h4_b == 0:
            m4_detail = "H4 Bias NETRAL • Menunggu arah tren H4 jelas"
        else:
            d4 = 0
            hit_lvl = 0.0
            if (not self.cfg.m4_require_h4) or h4_b == 1:
                for lvl in reversed(sup_live):
                    if lvl - self.cfg.m4_tol <= float(r15["low"]) <= lvl + self.cfg.m4_tol and float(r15["close"]) > lvl and float(r15["close"]) > float(r15["open"]):
                        d4, hit_lvl = 1, lvl
                        break
            if d4 == 0 and ((not self.cfg.m4_require_h4) or h4_b == -1):
                for lvl in reversed(res_live):
                    if lvl - self.cfg.m4_tol <= float(r15["high"]) <= lvl + self.cfg.m4_tol and float(r15["close"]) < lvl and float(r15["close"]) < float(r15["open"]):
                        d4, hit_lvl = -1, lvl
                        break
            if d4 != 0 and abs(price - hit_lvl) <= self.cfg.m4_max_entry_dist:
                m4_triggered = True
                dist_lvl = abs(price - hit_lvl)
                if triggered is None:
                    sl4 = price - d4 * self.cfg.m4_sl_usd
                    triggered = {
                        "setup": "M4", "dir": d4, "entry": price, "sl": sl4,
                        "tp1": price + d4 * self.cfg.m4_sl_usd,
                        "tp2": price + d4 * self.cfg.m4_rr * self.cfg.m4_sl_usd,
                        "invalidation": f"SL tetap ${self.cfg.m4_sl_usd:.0f} ({sl4:.2f}) • ditutup otomatis oleh sistem saat TP/SL kena.",
                        "entry_reason": f"Pantulan {'Support' if d4==1 else 'Resistance'} H1/H4 {hit_lvl:.2f} searah tren H4 {h4_txt} (jarak ${dist_lvl:.2f} dari zona).",
                    }
                m4_detail = f"TERPICU {'BUY' if d4==1 else 'SELL'} pantulan SNR {hit_lvl:.2f} searah H4 {h4_txt} (SL/TP ${self.cfg.m4_sl_usd:.0f})"
            elif d4 != 0:
                m4_detail = f"Dilewati: harga sudah terlalu jauh dari SNR {hit_lvl:.2f} (${abs(price - hit_lvl):.2f} > ${self.cfg.m4_max_entry_dist:.1f})"
            else:
                target_lbl = "BUY" if h4_b == 1 else "SELL"
                target_lvl = f"{near_sup:.2f}" if h4_b == 1 and near_sup is not None else (f"{near_res:.2f}" if h4_b == -1 and near_res is not None else "--")
                m4_detail = f"ABA-ABA searah H4 {h4_txt}: {target_lbl} @{target_lvl} (±$1.50, SL/TP ${self.cfg.m4_sl_usd:.0f}, maks $5.50 dari zona)"
                if not aba_list:
                    aba_list.append({
                        "setup": "M4",
                        "name": SETUP_NAMES["M4"],
                        "direction": target_lbl,
                        "zone": f"{'Support' if h4_b==1 else 'Resistance'} {target_lvl} (±$1.50 • H4 {h4_txt})",
                        "reason": f"Mengikuti tren H4 {h4_txt} di level {'Support' if h4_b==1 else 'Resistance'} H1/H4 (tidak lawan arah, SL/TP tetap ${self.cfg.m4_sl_usd:.0f}).",
                        "trigger": f"Entry saat candle M15 menyentuh SNR & close memantul searah H4 (SL/TP tetap ${self.cfg.m4_sl_usd:.0f}, 1:1).",
                        "invalidation": f"BATAL jika candle M15 close menembus keluar zona ±$1.50 atau jarak > ${self.cfg.m4_max_entry_dist:.1f}.",
                    })

        checks = [
            MethodCheck(name=SETUP_NAMES["M1"], passed=m1_triggered, detail=m1_detail),
            MethodCheck(name=SETUP_NAMES["M3"], passed=m3_triggered, detail=m3_detail),
            MethodCheck(name=SETUP_NAMES["M4"], passed=m4_triggered, detail=m4_detail),
        ]

        if triggered is not None:
            rr_lbl = "1:1" if triggered["setup"] == "M4" else "1:1.2"
            rr_num = 1.0 if triggered["setup"] == "M4" else 1.2
            self._running = {
                "setup": triggered["setup"],
                "dir": triggered["dir"],
                "entry": triggered["entry"],
                "entry_time_iso": datetime.now(timezone.utc).isoformat(),
                "sl": triggered["sl"],
                "tp1": triggered["tp1"],
                "tp2": triggered["tp2"],
                "tp1_hit": False,
                "invalidation": triggered["invalidation"],
                "entry_reason": triggered.get("entry_reason", ""),
                "checks": checks,
            }
            return {
                **common_levels,
                "signal": TradeSignal(
                    timestamp=ts_int,
                    time_iso=iso,
                    direction="BUY" if triggered["dir"] == 1 else "SELL",
                    entry=round(triggered["entry"], 2),
                    sl=round(triggered["sl"], 2),
                    tp=round(triggered["tp2"], 2),
                    risk_reward=rr_num,
                    ai_confidence=0.0,
                    method_score=2,
                    checks=checks,
                    reason=triggered.get("entry_reason") or f"ENTRY {triggered['setup']} | TP {triggered['tp2']:.2f} ({rr_lbl}) | SL {triggered['sl']:.2f}.",
                    setup_type="RUNNING_TRADE",
                    features={},
                    trigger_price=round(triggered["entry"], 2),
                    aba_aba_condition=triggered["invalidation"],
                ).to_dict(),
                "tp1": round(triggered["tp1"], 2),
                "tp2": round(triggered["tp2"], 2),
                "tp1_hit": False,
                "aba_aba": None,
            }

        primary_aba = aba_list[0] if aba_list else None
        direction = "WAIT"
        if primary_aba is not None:
            direction = "STANDBY_BUY" if primary_aba["direction"] == "BUY" else "STANDBY_SELL"
        msg = self._last_msg or (
            f"ABA-ABA {primary_aba['setup']} ({primary_aba['direction']}) di {primary_aba['zone']}. {primary_aba['invalidation']}"
            if primary_aba
            else f"Sesi: {sess_label} | H4: {h4_txt} • MS: {ms_txt}. Menunggu setup M1 / M3."
        )
        self._last_msg = None
        return {
            **common_levels,
            "signal": TradeSignal(
                timestamp=ts_int,
                time_iso=iso,
                direction=direction,
                entry=None,
                sl=None,
                tp=None,
                risk_reward=None,
                ai_confidence=0.0,
                method_score=1 if primary_aba else 0,
                checks=checks,
                reason=msg,
                setup_type="ABA_ABA" if primary_aba else "NO_SETUP",
                features={},
                aba_aba_condition=primary_aba["invalidation"] if primary_aba else "",
            ).to_dict(),
            "tp1": None,
            "tp2": None,
            "tp1_hit": False,
            "aba_aba": primary_aba,
        }
