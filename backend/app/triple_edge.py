"""
Dual-Brain XAUUSDm Engine (v7.0):
  Otak 1 — M15 (M1, M3, M4) [entry logic unchanged]:
    - M1: Momentum Break Base (M15, H4_ALIGNED, 24 jam, body >= 55%, cost_r <= 5%)
    - M3: FVG Pullback (M15, gap >= 0.70 ATR, MS aligned, 24 jam termasuk Senin)
    - M4: SNR Bounce H4 (24 jam, SL $12, maks jarak $2.00)
  Otak 2 — M5 (N1–N9) [standalone in dual_brain_m5.py]:
    - N1: Base Break (M5, 4-TF aligned, cost_r <= 5%)
    - N2: Pola N Pullback (M5, 4-TF aligned, cost_r <= 5%)
    - N3: SNR H1/H4 Bounce (M5, 4-TF aligned, cost_r <= 5%)
    - N4: Sweep + MSS + Retest (M5, H1 strict + M15 aligned, cost_r <= 5%)
    - N5: Base Kecil + SNR (M5, 4-TF aligned, SL <= $12)
    - N6: BOS/CHoCH + OB Retest (M5, 4-TF aligned, SL <= $12)
    - N7: DB/DT + Liquidity Grab + Breaker Retest (M5, 4-TF aligned, SL <= $15)
    - N8: Trendline 3-Touch Break (M5, H4 aligned, body >= 55%, SL <= $15)
    - N9: Trendline M15 3-Touch M5clean -> M5 Break (H4 aligned, body >= 55%, SL <= $15)

Semua 12 slot berjalan INDEPENDEN (1 running tidak memblokir metode lain)
dengan manajemen exit seragam: TP 1:3.0 + Profit-Lock +0.60R -> +0.15R.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .dual_brain_m5 import M5_SETUP_NAMES, backtest_m5_brain, evaluate_m5_brain_live
from .scalping_m5 import _atr14, compute_h4_bias_series
from .strategy import MethodCheck, TradeSignal

LIVE_DATA_DIR = Path(os.getenv("LIVE_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))
LIVE_TRADES_PATH = LIVE_DATA_DIR / "live_trades.json"
LEGACY_LIVE_TRADES_PATH = Path(__file__).resolve().parent.parent / "models" / "live_trades.json"
RUNNING_SLOTS_PATH = LIVE_DATA_DIR / "running_slots.json"

M15_SETUP_IDS = ("M1", "M3", "M4")
M5_SETUP_IDS = ("N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9")
ALL_SETUP_IDS = M15_SETUP_IDS + M5_SETUP_IDS

SETUP_NAMES = {
    "M1": "M1: Momentum Break Base (M15)",
    "M3": "M3: FVG Pullback (M15)",
    "M4": "M4: SNR Bounce H4",
    **M5_SETUP_NAMES,
}

SETUP_BRAIN = {
    "M1": "M15",
    "M3": "M15",
    "M4": "M15",
    "N1": "M5",
    "N2": "M5",
    "N3": "M5",
    "N4": "M5",
    "N5": "M5",
    "N6": "M5",
    "N7": "M5",
    "N8": "M5",
    "N9": "M5",
}

BRAIN_LABELS = {
    "M15": "Metode 1: M15 (M1/M3/M4)",
    "M5": "Metode 2: M5 (N1–N9)",
}


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _read_live_trades() -> list[dict[str, Any]]:
    if not LIVE_TRADES_PATH.exists():
        # One-time safe migration from legacy models/live_trades.json if present
        if LEGACY_LIVE_TRADES_PATH.exists():
            try:
                with open(LEGACY_LIVE_TRADES_PATH, "r", encoding="utf-8") as fh:
                    legacy = json.load(fh)
                if isinstance(legacy, list) and legacy:
                    _write_json_atomic(LIVE_TRADES_PATH, legacy)
                    return legacy
            except Exception:
                pass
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
    _write_json_atomic(LIVE_TRADES_PATH, trades)


def clear_live_trades() -> None:
    _write_json_atomic(LIVE_TRADES_PATH, [])


ONE_TIME_RESET_MARKER = ".reset_20261231_v8_5brain"


def _apply_one_time_live_reset() -> None:
    """Reset riwayat live 1x saja (saat marker belum ada di LIVE_DATA_DIR), dengan backup v7."""
    marker = LIVE_DATA_DIR / ONE_TIME_RESET_MARKER
    try:
        if not marker.exists():
            LIVE_DATA_DIR.mkdir(parents=True, exist_ok=True)
            backup = LIVE_DATA_DIR / "live_trades_backup_v7.json"
            if LIVE_TRADES_PATH.exists() and not backup.exists():
                backup.write_text(LIVE_TRADES_PATH.read_text(encoding="utf-8"), encoding="utf-8")
            clear_live_trades()
            marker.write_text("reset-done", encoding="utf-8")
    except Exception:
        pass


def _load_running_slots() -> dict[str, dict[str, Any] | None]:
    empty: dict[str, dict[str, Any] | None] = {sid: None for sid in ALL_SETUP_IDS}
    if not RUNNING_SLOTS_PATH.exists():
        return empty
    try:
        with open(RUNNING_SLOTS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return empty
        for sid in ALL_SETUP_IDS:
            val = data.get(sid)
            if isinstance(val, dict) and {"dir", "entry", "sl", "cur_sl", "risk", "tp2"}.issubset(val.keys()):
                empty[sid] = val
        return empty
    except Exception:
        return empty


def _save_running_slots(slots: dict[str, dict[str, Any] | None]) -> None:
    try:
        _write_json_atomic(RUNNING_SLOTS_PATH, slots)
    except Exception:
        pass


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
    five_brain_labels = {
        "B1": "B1: Breakout",
        "B2": "B2: Pullback",
        "B3": "B3: SNR / OB / IFVG",
        "B4": "B4: Sweep Sniper",
        "B5": "B5: Trendline MTF",
    }
    ordered_setups = ("B1", "B2", "B3", "B4", "B5") + ALL_SETUP_IDS
    for sid in ordered_setups:
        sub = [t for t in trades if t["setup"] == sid]
        if not sub:
            continue
        srs = np.array([float(t["pnl_r"]) for t in sub], dtype=float)
        by_setup.append(
            {
                "setup": sid,
                "name": five_brain_labels.get(sid) or SETUP_NAMES.get(sid, sid),
                "brain": sid if sid in five_brain_labels else SETUP_BRAIN.get(sid, "M15"),
                "trades": len(sub),
                "wr": round(sum(int(t["win"]) for t in sub) / len(sub) * 100.0, 1),
                "net_r": round(float(srs.sum()), 2),
                "exp_r": round(float(srs.mean()), 3),
            }
        )

    # Hitung jumlah hari kerja (Sen–Jum) sejak trade pertama s/d hari ini (WIB, UTC+7)
    wib_tz = timezone(timedelta(hours=7))
    trade_dates: list[Any] = []
    for t in trades:
        try:
            dt = datetime.fromisoformat(str(t.get("time_iso", "")).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            trade_dates.append(dt.astimezone(wib_tz).date())
        except Exception:
            if t.get("timestamp"):
                trade_dates.append(datetime.fromtimestamp(float(t["timestamp"]), tz=wib_tz).date())
    today_wib = datetime.now(wib_tz).date()
    if trade_dates:
        start_d = min(trade_dates)
        end_d = max(max(trade_dates), today_wib)
        wk_days = 0
        cur_d = start_d
        while cur_d <= end_d:
            if cur_d.weekday() < 5:
                wk_days += 1
            cur_d += timedelta(days=1)
        trading_days = max(wk_days, len({d for d in trade_dates}), 1)
    else:
        trading_days = 1

    by_brain = []
    for bid in ("B1", "B2", "B3", "B4", "B5", "M15", "M5"):
        sub = [t for t in trades if (t.get("brain") or SETUP_BRAIN.get(t["setup"], t["setup"])) == bid]
        if not sub:
            continue
        srs = np.array([float(t["pnl_r"]) for t in sub], dtype=float)
        gp_b = float(srs[srs > 0].sum())
        gl_b = float(abs(srs[srs < 0].sum()))
        sl_vals = [
            float(t["sl_usd"]) if t.get("sl_usd") is not None else abs(float(t["entry"]) - float(t["sl"]))
            for t in sub
            if t.get("sl_usd") is not None or (t.get("entry") is not None and t.get("sl") is not None)
        ]
        by_brain.append(
            {
                "brain": bid,
                "name": five_brain_labels.get(bid) or BRAIN_LABELS.get(bid, bid),
                "trades": len(sub),
                "trades_per_day": round(len(sub) / trading_days, 2),
                "wr": round(sum(int(t["win"]) for t in sub) / len(sub) * 100.0, 1),
                "pf": round(gp_b / gl_b, 2) if gl_b > 0 else (99.0 if gp_b > 0 else 0.0),
                "net_r": round(float(srs.sum()), 2),
                "exp_r": round(float(srs.mean()), 3),
                **({"avg_sl_usd": round(float(np.mean(sl_vals)), 2)} if sl_vals else {}),
            }
        )

    all_sl_vals = [
        float(t["sl_usd"]) if t.get("sl_usd") is not None else abs(float(t["entry"]) - float(t["sl"]))
        for t in trades
        if t.get("sl_usd") is not None or (t.get("entry") is not None and t.get("sl") is not None)
    ]

    return {
        "total_trades": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate": round(wins / n * 100.0, 1),
        "profit_factor": round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0),
        "net_r": round(float(rs.sum()), 2),
        "expectancy_r": round(float(rs.mean()), 3),
        "max_drawdown_r": round(max_dd, 2),
        "trades_per_day": round(n / trading_days, 2),
        **({"avg_sl_usd": round(float(np.mean(all_sl_vals)), 2)} if all_sl_vals else {}),
        "by_setup": by_setup,
        "by_brain": by_brain,
        "by_year": [],
        # Tampilkan 50 trade terbaru saja; statistik WR/total/NetR dihitung dari SEMUA data
        "trades": list(reversed(trades[-50:])),
    }


@dataclass
class TripleConfig:
    m1_hour_start: int = 0       # 24 jam penuh (tanpa BLOCK)
    m1_hour_end: int = 24
    m1_max_cost_r: float = 0.05  # Filter biaya spread+slippage <= 5% SL
    m3_hour_start: int = 0       # 24 jam penuh (termasuk LATE_NY)
    m3_hour_end: int = 24
    m3_skip_monday: bool = False
    m3_require_ms: bool = True
    m3_max_risk_atr: float = 2.4
    m3_max_sl_usd: float = 8.00
    m3_max_cost_r: float = 0.11
    m3_min_gap_atr: float = 0.70
    m3_rr: float = 3.0
    m3_max_age_bars: int = 24
    max_spread: float = 0.25
    slippage: float = 0.10
    # M1 params
    m1_base_bars: int = 8
    m1_body_ratio: float = 0.55
    m1_max_sl_usd: float = 12.00
    m1_rr: float = 3.0
    # M4 (SNR Bounce searah H4) params
    m4_enabled: bool = True
    m4_require_h4: bool = True
    m4_tol: float = 1.50
    m4_max_entry_dist: float = 2.00
    m4_sl_usd: float = 12.00
    m4_rr: float = 3.0
    m4_max_bars: int = 64
    ms_fractal_k: int = 4
    time_stop_m15: int = 48
    # Shared Profit-Lock exit management across all 7 slots
    lock_trig_r: float = 0.60
    lock_val_r: float = 0.15
    # Otak 2 (M5) params
    m5_max_spread: float = 0.30
    m5_max_cost_r: float = 0.05
    m5_rr: float = 3.0
    m5_max_bars: int = 144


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
    lock_trig_r: float = 0.60,
    lock_val_r: float = 0.15,
) -> tuple[int, float, str, int]:
    """Conservative intrabar simulation: check SL/lock BEFORE TP BEFORE activating lock."""
    risk = d * (entry - sl)
    if risk <= 1e-6:
        return 0, 0.0, "INVALID", idx
    tp = entry + d * rr * risk
    cur_sl = sl
    locked = False
    end = min(len(hi), idx + 1 + time_stop)
    for j in range(idx + 1, end):
        if d == 1:
            if lo[j] <= cur_sl:
                r = (cur_sl - entry) / risk - cost_r
                return (1 if r > 0 else 0), float(r), ("WIN_LOCK" if (locked and r > 0) else "LOSS"), j
            if hi[j] >= tp:
                return 1, float(rr - cost_r), "WIN_TP", j
            if (not locked) and lock_trig_r > 0 and hi[j] >= entry + lock_trig_r * risk:
                cur_sl = entry + lock_val_r * risk
                locked = True
        else:
            if hi[j] >= cur_sl:
                r = (entry - cur_sl) / risk - cost_r
                return (1 if r > 0 else 0), float(r), ("WIN_LOCK" if (locked and r > 0) else "LOSS"), j
            if lo[j] <= tp:
                return 1, float(rr - cost_r), "WIN_TP", j
            if (not locked) and lock_trig_r > 0 and lo[j] <= entry - lock_trig_r * risk:
                cur_sl = entry - lock_val_r * risk
                locked = True
    last = min(max(idx + 1, end - 1), len(cl) - 1)
    rem = d * (float(cl[last]) - entry) / risk - cost_r
    return (1 if rem > 0 else 0), float(rem), ("TIME_WIN" if rem > 0 else "TIME_LOSS"), last


def backtest_triple_edge(
    df_m5_raw: pd.DataFrame,
    df_m15_raw: pd.DataFrame,
    df_h1_raw: pd.DataFrame,
    df_h4_raw: pd.DataFrame,
    cfg: TripleConfig = TRIPLE_CFG,
    df_m30_raw: pd.DataFrame | None = None,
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

        if sp > cfg.max_spread or dw == 6:
            continue

        rng = max(hi[i] - lo[i], 1e-6)
        br = abs(cl[i] - op[i]) / rng
        eb = float(op[i + 1])

        # M1: Momentum Break Base (24 jam, H4_ALIGNED, cost_r <= 5%, TP 1:3.0 + Lock +0.60R->+0.15R)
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
                    if 0.5 * a <= risk <= 3.5 * a and risk <= cfg.m1_max_sl_usd and cr <= cfg.m1_max_cost_r:
                        w, pnl_r, out_str, exit_i = _sim_fixed_rr(
                            hi, lo, cl, i + 1, d, entry, sl, cfg.m1_rr, cr, cfg.time_stop_m15,
                            lock_trig_r=cfg.lock_trig_r, lock_val_r=cfg.lock_val_r,
                        )
                        all_trades.append(
                            {
                                "timestamp": int(ts.timestamp()),
                                "time_iso": ts.isoformat(),
                                "year": int(ts.year),
                                "setup": "M1",
                                "setup_type": SETUP_NAMES["M1"],
                                "brain": "M15",
                                "direction": "BUY" if d == 1 else "SELL",
                                "timeframe": "15m",
                                "entry": round(entry, 2),
                                "sl": round(sl, 2),
                                "tp1": round(entry + d * cfg.lock_trig_r * risk, 2),
                                "tp2": round(entry + d * cfg.m1_rr * risk, 2),
                                "outcome": out_str,
                                "win": w,
                                "pnl_r": round(pnl_r, 3),
                                "entry_reason": f"Break Base M15 {bl:.2f}–{bh:.2f} searah H4, body {br*100:.0f}% (≥55%), biaya ≤5%",
                            }
                        )
                        busy_m1 = exit_i

        # M3: FVG Pullback (24 jam + Senin, gap >= 0.70 ATR, MS aligned, SL <= $8 / 2.4 ATR, cost_r <= 11%, TP 1:3.0 + Lock)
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
                if 0.5 * a <= risk <= cfg.m3_max_risk_atr * a and risk <= cfg.m3_max_sl_usd and cr <= cfg.m3_max_cost_r:
                    w, pnl_r, out_str, exit_i = _sim_fixed_rr(
                        hi, lo, cl, i + 1, d, entry, sl, cfg.m3_rr, cr, cfg.time_stop_m15,
                        lock_trig_r=cfg.lock_trig_r, lock_val_r=cfg.lock_val_r,
                    )
                    all_trades.append(
                        {
                            "timestamp": int(ts.timestamp()),
                            "time_iso": ts.isoformat(),
                            "year": int(ts.year),
                            "setup": "M3",
                            "setup_type": SETUP_NAMES["M3"],
                            "brain": "M15",
                            "direction": "BUY" if d == 1 else "SELL",
                            "timeframe": "15m",
                            "entry": round(entry, 2),
                            "sl": round(sl, 2),
                            "tp1": round(entry + d * cfg.lock_trig_r * risk, 2),
                            "tp2": round(entry + d * cfg.m3_rr * risk, 2),
                            "outcome": out_str,
                            "win": w,
                            "pnl_r": round(pnl_r, 3),
                            "entry_reason": f"Pullback FVG {bot:.2f}–{top:.2f} searah MS & tidak lawan H4",
                        }
                    )
                    busy_m3 = exit_i
                    trig = True
                    continue
            kept.append((d, top, bot, cidx))
        active_fvgs = kept

        # M4: SNR Bounce searah H4 (24 jam, SL $12, maks jarak $2.00, TP 1:3.0 + Lock)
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
                    w, pnl_r, out_str, exit_i = _sim_fixed_rr(
                        hi, lo, cl, i + 1, d4, entry, sl, cfg.m4_rr, cr, cfg.m4_max_bars,
                        lock_trig_r=cfg.lock_trig_r, lock_val_r=cfg.lock_val_r,
                    )
                    all_trades.append(
                        {
                            "timestamp": int(ts.timestamp()),
                            "time_iso": ts.isoformat(),
                            "year": int(ts.year),
                            "setup": "M4",
                            "setup_type": SETUP_NAMES["M4"],
                            "brain": "M15",
                            "direction": "BUY" if d4 == 1 else "SELL",
                            "timeframe": "15m",
                            "entry": round(entry, 2),
                            "sl": round(sl, 2),
                            "tp1": round(entry + d4 * cfg.lock_trig_r * cfg.m4_sl_usd, 2),
                            "tp2": round(entry + d4 * cfg.m4_rr * cfg.m4_sl_usd, 2),
                            "outcome": out_str,
                            "win": w,
                            "pnl_r": round(pnl_r, 3),
                            "entry_reason": f"Pantulan {'Support' if d4==1 else 'Resistance'} {hit_lvl4:.2f} searah H4 (jarak ${dist_lvl:.2f})",
                        }
                    )
                    busy_m4 = exit_i

    # Otak 2 — M5 (N1, N2, N3, N4) standalone backtest
    if df_m30_raw is not None and not df_m30_raw.empty and not df_m5_raw.empty:
        m5_trades = backtest_m5_brain(
            df_m5_raw,
            df_m15_raw,
            df_m30_raw,
            df_h1_raw,
            df_h4_raw,
            slippage=cfg.slippage,
            max_spread=cfg.m5_max_spread,
            max_cost_r=cfg.m5_max_cost_r,
            tp_rr=cfg.m5_rr,
            lock_trig_r=cfg.lock_trig_r,
            lock_val_r=cfg.lock_val_r,
            max_bars=cfg.m5_max_bars,
        )
        all_trades.extend(m5_trades)

    all_trades.sort(key=lambda t: t["timestamp"])
    total_days = max((df15.index[-1] - df15.index[0]).days * 5.0 / 7.0, 1.0)

    def _stats(tr_list: list[dict[str, Any]], days: float) -> dict[str, Any]:
        n = len(tr_list)
        if n == 0:
            return {
                "total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                "profit_factor": 0.0, "net_r": 0.0, "expectancy_r": 0.0,
                "max_drawdown_r": 0.0, "trades_per_day": 0.0,
                "by_setup": [], "by_brain": [], "by_year": [], "trades": [],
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
        for sid in ALL_SETUP_IDS:
            sub = [t for t in tr_list if t["setup"] == sid]
            if not sub:
                continue
            srs = np.array([t["pnl_r"] for t in sub], dtype=float)
            by_setup.append(
                {
                    "setup": sid,
                    "name": SETUP_NAMES[sid],
                    "brain": SETUP_BRAIN[sid],
                    "trades": len(sub),
                    "wr": round(sum(t["win"] for t in sub) / len(sub) * 100.0, 1),
                    "net_r": round(float(srs.sum()), 2),
                    "exp_r": round(float(srs.mean()), 3),
                }
            )

        by_brain = []
        for bid in ("M15", "M5"):
            sub = [t for t in tr_list if t.get("brain", SETUP_BRAIN.get(t["setup"], "M15")) == bid]
            if not sub:
                continue
            srs = np.array([t["pnl_r"] for t in sub], dtype=float)
            gp_b = float(srs[srs > 0].sum())
            gl_b = float(abs(srs[srs < 0].sum()))
            by_brain.append(
                {
                    "brain": bid,
                    "name": BRAIN_LABELS[bid],
                    "trades": len(sub),
                    "trades_per_day": round(len(sub) / max(days, 1.0), 2),
                    "wr": round(sum(t["win"] for t in sub) / len(sub) * 100.0, 1),
                    "pf": round(gp_b / gl_b, 2) if gl_b > 0 else 99.0,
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
            "by_brain": by_brain,
            "by_year": by_year,
            "trades": list(reversed(tr_list[-50:])),
        }

    k_split = int(len(all_trades) * 0.80)
    full_stats = _stats(all_trades, total_days)
    test_stats = _stats(all_trades[k_split:], max(total_days * 0.20, 1.0))

    return {
        "engine": "7.0-dual-brain",
        "date_range": f"{df15.index[0].strftime('%Y-%m-%d')} s/d {df15.index[-1].strftime('%Y-%m-%d')}",
        "bars": {
            "m5": len(df_m5_raw),
            "m15": len(df15),
            "m30": len(df_m30_raw) if df_m30_raw is not None else 0,
            "h1": len(df_h1_raw),
            "h4": len(df_h4_raw),
        },
        "full": full_stats,
        "test_20": test_stats,
    }


class LiveTripleTracker:
    """Pelacak sinyal live Dual-Brain v7.0: 12 slot independen (M1/M3/M4 + N1–N9) dengan TP 1:3.0 & Profit-Lock."""

    def __init__(self, cfg: TripleConfig = TRIPLE_CFG) -> None:
        self.cfg = cfg
        _apply_one_time_live_reset()
        self._slots: dict[str, dict[str, Any] | None] = _load_running_slots()
        self._last_msgs: dict[str, str] = {}

    def reset_running(self) -> None:
        self._slots = {sid: None for sid in ALL_SETUP_IDS}
        _save_running_slots(self._slots)

    def close_slot(self, sid: str, exit_price: float) -> dict[str, Any] | None:
        """Tutup 1 layer/slot RUNNING secara manual di harga live dan catat apa adanya ke riwayat permanen."""
        key = sid.strip().upper()
        if key not in self._slots:
            return None
        r = self._slots[key]
        if r is None:
            return None
        d = int(r["dir"])
        risk = max(float(r["risk"]), 1e-6)
        pnl_r = d * (float(exit_price) - float(r["entry"])) / risk
        outcome = "MANUAL_WIN" if pnl_r > 0 else "MANUAL_LOSS"
        now_dt = datetime.now(timezone.utc)
        _append_live_trade(
            {
                "timestamp": int(now_dt.timestamp()),
                "time_iso": r.get("entry_time_iso", now_dt.isoformat()),
                "exit_time_iso": now_dt.isoformat(),
                "year": int(now_dt.year),
                "setup": key,
                "setup_type": SETUP_NAMES.get(key, key),
                "brain": r.get("brain", SETUP_BRAIN.get(key, "M15")),
                "direction": "BUY" if d == 1 else "SELL",
                "timeframe": r.get("timeframe", "15m"),
                "entry": round(float(r["entry"]), 2),
                "sl": round(float(r["sl"]), 2),
                "tp1": round(float(r["lock_trigger"]), 2),
                "tp2": round(float(r["tp2"]), 2),
                "outcome": outcome,
                "win": 1 if pnl_r > 0 else 0,
                "pnl_r": round(float(pnl_r), 3),
                "entry_reason": r.get("entry_reason", ""),
            }
        )
        self._last_msgs[key] = f"{key} {'BUY' if d==1 else 'SELL'} ditutup manual @ {float(exit_price):.2f} ({pnl_r:+.2f}R)."
        self._slots[key] = None
        _save_running_slots(self._slots)
        return {
            "status": "ok",
            "setup": key,
            "direction": "BUY" if d == 1 else "SELL",
            "exit_price": round(float(exit_price), 2),
            "outcome": outcome,
            "pnl_r": round(float(pnl_r), 3),
        }

    def _open_slot(self, sid: str, trig: dict[str, Any], rr: float, tf: str) -> None:
        d = int(trig["dir"])
        entry = float(trig["entry"])
        sl = float(trig["sl"])
        risk = max(d * (entry - sl), 1e-6)
        self._slots[sid] = {
            "setup": sid,
            "brain": SETUP_BRAIN[sid],
            "timeframe": tf,
            "dir": d,
            "entry": entry,
            "sl": sl,
            "cur_sl": sl,
            "risk": risk,
            "lock_trig_r": self.cfg.lock_trig_r,
            "lock_val_r": self.cfg.lock_val_r,
            "lock_trigger": entry + d * self.cfg.lock_trig_r * risk,
            "lock_price": entry + d * self.cfg.lock_val_r * risk,
            "lock_active": False,
            "tp2": float(trig.get("tp2", entry + d * rr * risk)),
            "rr": rr,
            "entry_time_iso": datetime.now(timezone.utc).isoformat(),
            "invalidation": trig.get("invalidation", ""),
            "entry_reason": trig.get("entry_reason", ""),
        }
        _save_running_slots(self._slots)

    def _update_running_slot(self, sid: str, price: float, ts_year: int, iso: str) -> None:
        r = self._slots[sid]
        if r is None:
            return
        d = int(r["dir"])
        if abs(price - r["entry"]) > 80.0:
            return
        closed_outcome: str | None = None
        if (d == 1 and price <= r["cur_sl"]) or (d == -1 and price >= r["cur_sl"]):
            closed_outcome = "WIN_LOCK" if r["lock_active"] else "LOSS"
        elif (d == 1 and price >= r["tp2"]) or (d == -1 and price <= r["tp2"]):
            closed_outcome = "WIN_TP"
        elif (not r["lock_active"]) and (d * (price - r["entry"]) >= r["lock_trig_r"] * r["risk"]):
            r["lock_active"] = True
            r["cur_sl"] = r["lock_price"]
            r["lock_time_iso"] = datetime.now(timezone.utc).isoformat()
            self._last_msgs[sid] = (
                f"{sid} LOCKED! Profit terkunci di {r['lock_price']:.2f} (+{r['lock_val_r']:.2f}R)."
            )
            _save_running_slots(self._slots)

        if closed_outcome is None and r is not None:
            if self._slots.get(sid) is not r:
                return
        if closed_outcome is not None:
            if self._slots.get(sid) is not r:
                return
            exit_p = r["tp2"] if closed_outcome == "WIN_TP" else r["cur_sl"]
            pnl_r = d * (exit_p - r["entry"]) / r["risk"]
            _append_live_trade(
                {
                    "timestamp": int(datetime.now(timezone.utc).timestamp()),
                    "time_iso": r.get("entry_time_iso", iso),
                    "exit_time_iso": datetime.now(timezone.utc).isoformat(),
                    "year": ts_year,
                    "setup": sid,
                    "setup_type": SETUP_NAMES.get(sid, sid),
                    "brain": r.get("brain", SETUP_BRAIN.get(sid, "M15")),
                    "direction": "BUY" if d == 1 else "SELL",
                    "timeframe": r.get("timeframe", "15m"),
                    "entry": round(float(r["entry"]), 2),
                    "sl": round(float(r["sl"]), 2),
                    "tp1": round(float(r["lock_trigger"]), 2),
                    "tp2": round(float(r["tp2"]), 2),
                    "outcome": closed_outcome,
                    "win": 1 if pnl_r > 0 else 0,
                    "pnl_r": round(float(pnl_r), 3),
                    "entry_reason": r.get("entry_reason", ""),
                }
            )
            lbl_out = "TP HIT!" if closed_outcome == "WIN_TP" else ("PROFIT LOCK (+0.15R)" if closed_outcome == "WIN_LOCK" else "STOP LOSS.")
            if self._slots.get(sid) is not r:
                return
            self._last_msgs[sid] = f"{sid} {'BUY' if d==1 else 'SELL'} selesai otomatis: {lbl_out}"
            self._slots[sid] = None
            _save_running_slots(self._slots)

    def _serialize_slot(
        self,
        sid: str,
        price: float,
        aba: dict[str, Any] | None,
        detail: str,
    ) -> dict[str, Any]:
        r = self._slots[sid]
        tf = "15m" if sid in M15_SETUP_IDS else "5m"
        if r is not None:
            d = int(r["dir"])
            pnl_usd = d * (price - r["entry"])
            pnl_r = pnl_usd / r["risk"]
            lock_txt = (
                f"LOCKED +{r['lock_val_r']:.2f}R @ {r['lock_price']:.2f}"
                if r["lock_active"]
                else f"Lock di {r['lock_trigger']:.2f} (+{r['lock_trig_r']:.2f}R)"
            )
            return {
                "id": sid,
                "name": SETUP_NAMES[sid],
                "brain": SETUP_BRAIN[sid],
                "timeframe": tf,
                "status": "RUNNING",
                "direction": "BUY" if d == 1 else "SELL",
                "entry": round(r["entry"], 2),
                "sl": round(r["sl"], 2),
                "active_sl": round(r["cur_sl"], 2),
                "lock_trigger": round(r["lock_trigger"], 2),
                "lock_price": round(r["lock_price"], 2),
                "lock_active": bool(r["lock_active"]),
                "tp": round(r["tp2"], 2),
                "risk_reward": float(r["rr"]),
                "pnl_usd": round(pnl_usd, 2),
                "pnl_r": round(pnl_r, 2),
                "sl_usd": round(r["risk"], 2),
                "entry_reason": r.get("entry_reason", ""),
                "invalidation": r.get("invalidation", ""),
                "aba_aba": None,
                "detail": f"RUNNING {'BUY' if d==1 else 'SELL'} ({pnl_usd:+.2f}$ | {pnl_r:+.2f}R) • {lock_txt}",
            }
        if aba is not None:
            return {
                "id": sid,
                "name": SETUP_NAMES[sid],
                "brain": SETUP_BRAIN[sid],
                "timeframe": tf,
                "status": "ABA_ABA",
                "direction": aba["direction"],
                "entry": None,
                "sl": None,
                "active_sl": None,
                "lock_trigger": None,
                "lock_price": None,
                "lock_active": False,
                "tp": None,
                "risk_reward": 3.0,
                "pnl_usd": None,
                "pnl_r": None,
                "sl_usd": None,
                "entry_reason": aba.get("reason", ""),
                "invalidation": aba.get("invalidation", ""),
                "aba_aba": aba,
                "detail": detail,
            }
        return {
            "id": sid,
            "name": SETUP_NAMES[sid],
            "brain": SETUP_BRAIN[sid],
            "timeframe": tf,
            "status": "WAIT",
            "direction": None,
            "entry": None,
            "sl": None,
            "active_sl": None,
            "lock_trigger": None,
            "lock_price": None,
            "lock_active": False,
            "tp": None,
            "risk_reward": 3.0,
            "pnl_usd": None,
            "pnl_r": None,
            "sl_usd": None,
            "entry_reason": "",
            "invalidation": "",
            "aba_aba": None,
            "detail": detail,
        }

    def evaluate(
        self,
        df_m5_raw: pd.DataFrame,
        df_m15_raw: pd.DataFrame,
        df_h1_raw: pd.DataFrame,
        df_h4_raw: pd.DataFrame,
        df_m30_raw: pd.DataFrame | None = None,
        news_guard: dict[str, Any] | None = None,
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

        # 1) Update all active RUNNING slots first (always monitored, even during news / open Monday!)
        for sid in ALL_SETUP_IDS:
            if self._slots[sid] is not None:
                self._update_running_slot(sid, price, int(ts.year), iso)

        news_blocked = bool(news_guard and news_guard.get("blocked"))
        open_monday_blocked = (dw == 6)  # Sunday UTC = Senin 05:00-07:00 WIB market open
        entry_pause_reason: str | None = None
        if news_blocked and news_guard and news_guard.get("active_event"):
            ev_n = news_guard["active_event"]
            entry_pause_reason = (
                f"NEWS PAUSE: {ev_n['title']} ({ev_n['time_wib']}) • entry dibuka lagi {ev_n['resume_wib']}"
            )
        elif open_monday_blocked:
            entry_pause_reason = "PAUSE Open Senin pagi (05:00–07:00 WIB / Minggu UTC) — hindari spread & likuiditas tipis"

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

        # M4 nearest H1/H4 SNR levels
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

        # 2) Otak 1 (M15): M1, M3, M4 independent evaluations (skip new entries during news/Monday open)
        m1_aba: dict[str, str] | None = None
        m1_detail = ""
        m3_aba: dict[str, str] | None = None
        m3_detail = ""
        m4_aba: dict[str, str] | None = None
        m4_detail = ""
        if entry_pause_reason is not None:
            m1_detail = entry_pause_reason
            m3_detail = entry_pause_reason
            m4_detail = entry_pause_reason
        if entry_pause_reason is None and self._slots["M1"] is None:
            if h4_b == 0:
                m1_detail = f"H4 Bias NETRAL • Butuh searah H4 (Base {bl_now:.2f}–{bh_now:.2f})"
            elif (h4_b == 1 and e20_15 <= e50_15) or (h4_b == -1 and e20_15 >= e50_15):
                m1_detail = f"EMA M15 belum searah H4 {h4_txt}"
            else:
                d15 = h4_b
                rng15 = max(float(r15["high"]) - float(r15["low"]), 1e-6)
                br15 = abs(float(r15["close"]) - float(r15["open"])) / rng15
                opened_m1 = False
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
                        if (
                            risk > 0
                            and 0.5 * a15 <= risk <= 3.5 * a15
                            and risk <= self.cfg.m1_max_sl_usd
                            and (sp + self.cfg.slippage) / risk <= self.cfg.m1_max_cost_r
                        ):
                            self._open_slot(
                                "M1",
                                {
                                    "dir": d15, "entry": price, "sl": sl_p,
                                    "tp2": price + d15 * self.cfg.m1_rr * risk,
                                    "invalidation": f"SL di luar base {sl_p:.2f} • Lock otomatis +0.15R di +0.60R • Tutup otomatis.",
                                    "entry_reason": f"Break Base M15 {bl_prev:.2f}–{bh_prev:.2f} searah H4 {h4_txt}, body {br15*100:.0f}% (≥55%), biaya ≤5%.",
                                },
                                self.cfg.m1_rr,
                                "15m",
                            )
                            opened_m1 = True
                            m1_detail = f"TERPICU {'BUY' if d15==1 else 'SELL'} breakout base {bl_prev:.2f}–{bh_prev:.2f}"
                if not opened_m1:
                    if base_ok:
                        trig_lvl = bh_now if d15 == 1 else bl_now
                        inv_lvl = bl_now if d15 == 1 else bh_now
                        m1_detail = f"ABA-ABA {'BUY' if d15==1 else 'SELL'} {'>' if d15==1 else '<'} {trig_lvl:.2f} (batal close {'<' if d15==1 else '>'} {inv_lvl:.2f} | biaya ≤5%)"
                        m1_aba = {
                            "setup": "M1",
                            "name": SETUP_NAMES["M1"],
                            "direction": "BUY" if d15 == 1 else "SELL",
                            "zone": f"Base M15 {bl_now:.2f}–{bh_now:.2f}",
                            "reason": f"Arah H4 {h4_txt} & EMA M15 searah; menunggu breakout konsolidasi (Base) dengan biaya spread ≤ 5%.",
                            "trigger": f"Entry jika M15 close {'>' if d15==1 else '<'} {trig_lvl:.2f} (body ≥ 55%, TP 1:3.0, Lock +0.60R→+0.15R).",
                            "invalidation": f"BATAL jika M15 close menembus luar base ({'<' if d15==1 else '>'} {inv_lvl:.2f}) atau tren H4 berubah.",
                        }
                    else:
                        m1_detail = f"Menunggu base rapi (lebar {base_span:.2f}$, ideal {0.8*a15:.2f}–{3.2*a15:.2f}$)"

        if entry_pause_reason is None and self._slots["M3"] is None:
            if self.cfg.m3_skip_monday and dw == 0:
                m3_detail = "Libur hari Senin (M1 & M4 tetap aktif 24 jam)"
            elif not (self.cfg.m3_hour_start <= hr < self.cfg.m3_hour_end):
                m3_detail = "Istirahat sesi LATE_NY (00:00–07:00 WIB) • M1 & M4 tetap aktif"
            elif fvg_zone is None:
                m3_detail = f"Belum ada FVG kuat (gap ≥ 0.70×ATR) searah MS {ms_txt} & H4 {h4_txt}"
            else:
                fd = 1 if fvg_zone["direction"] == "BUY" else -1
                ftop, fbot = fvg_zone["top"], fvg_zone["bot"]
                in_fvg = (float(r15["low"]) <= ftop and float(r15["close"]) > fbot and float(r15["close"]) > float(r15["open"])) if fd == 1 else (float(r15["high"]) >= fbot and float(r15["close"]) < ftop and float(r15["close"]) < float(r15["open"]))
                opened_m3 = False
                if in_fvg and sp <= self.cfg.max_spread:
                    sl_f = (fbot - 0.2 * a15 - sp) if fd == 1 else (ftop + 0.2 * a15 + sp)
                    risk = fd * (price - sl_f)
                    if (
                        risk > 0
                        and 0.5 * a15 <= risk <= self.cfg.m3_max_risk_atr * a15
                        and risk <= self.cfg.m3_max_sl_usd
                        and (sp + self.cfg.slippage) / risk <= self.cfg.m3_max_cost_r
                    ):
                        self._open_slot(
                            "M3",
                            {
                                "dir": fd, "entry": price, "sl": sl_f,
                                "tp2": price + fd * self.cfg.m3_rr * risk,
                                "invalidation": f"SL di luar celah FVG {sl_f:.2f} • Lock otomatis +0.15R di +0.60R • Tutup otomatis.",
                                "entry_reason": f"Pullback retest FVG {fbot:.2f}–{ftop:.2f} searah MS {ms_txt} & tidak lawan H4 {h4_txt}.",
                            },
                            self.cfg.m3_rr,
                            "15m",
                        )
                        opened_m3 = True
                        m3_detail = f"TERPICU {'BUY' if fd==1 else 'SELL'} retest FVG {fbot:.2f}–{ftop:.2f}"
                if not opened_m3:
                    inv_f = fbot if fd == 1 else ftop
                    m3_detail = f"ABA-ABA {'BUY' if fd==1 else 'SELL'} FVG {fbot:.2f}–{ftop:.2f} (MS {ms_txt} | batal close {'<' if fd==1 else '>'} {inv_f:.2f})"
                    m3_aba = {
                        "setup": "M3",
                        "name": SETUP_NAMES["M3"],
                        "direction": fvg_zone["direction"],
                        "zone": f"FVG M15 {fbot:.2f}–{ftop:.2f} (MS {ms_txt})",
                        "reason": f"Ada celah FVG kuat (≥ 0.70×ATR) searah Market Structure {ms_txt} & tidak lawan H4 {h4_txt}.",
                        "trigger": f"Entry saat retest FVG & close bertahan {fvg_zone['direction']} (SL ≤ $8 / 2.4×ATR, TP 1:3.0, Lock +0.60R→+0.15R).",
                        "invalidation": f"BATAL jika M15 close menembus penuh keluar FVG ({'<' if fd==1 else '>'} {inv_f:.2f}).",
                    }

        if entry_pause_reason is None and self._slots["M4"] is None:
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
                    dist_lvl = abs(price - hit_lvl)
                    sl4 = price - d4 * self.cfg.m4_sl_usd
                    self._open_slot(
                        "M4",
                        {
                            "dir": d4, "entry": price, "sl": sl4,
                            "tp2": price + d4 * self.cfg.m4_rr * self.cfg.m4_sl_usd,
                            "invalidation": f"SL tetap ${self.cfg.m4_sl_usd:.0f} ({sl4:.2f}) • Lock otomatis +0.15R di +0.60R • Tutup otomatis.",
                            "entry_reason": f"Pantulan {'Support' if d4==1 else 'Resistance'} H1/H4 {hit_lvl:.2f} searah tren H4 {h4_txt} (jarak ${dist_lvl:.2f} dari zona).",
                        },
                        self.cfg.m4_rr,
                        "15m",
                    )
                    m4_detail = f"TERPICU {'BUY' if d4==1 else 'SELL'} pantulan SNR {hit_lvl:.2f} searah H4 {h4_txt}"
                elif d4 != 0:
                    m4_detail = f"Dilewati: harga sudah jauh dari SNR {hit_lvl:.2f} (${abs(price - hit_lvl):.2f} > ${self.cfg.m4_max_entry_dist:.1f})"
                else:
                    target_lbl = "BUY" if h4_b == 1 else "SELL"
                    target_lvl = f"{near_sup:.2f}" if h4_b == 1 and near_sup is not None else (f"{near_res:.2f}" if h4_b == -1 and near_res is not None else "--")
                    m4_detail = f"ABA-ABA searah H4 {h4_txt}: {target_lbl} @{target_lvl} (±$1.50, SL ${self.cfg.m4_sl_usd:.0f}, TP 1:3.0)"
                    m4_aba = {
                        "setup": "M4",
                        "name": SETUP_NAMES["M4"],
                        "direction": target_lbl,
                        "zone": f"{'Support' if h4_b==1 else 'Resistance'} {target_lvl} (±$1.50 • H4 {h4_txt})",
                        "reason": f"Mengikuti tren H4 {h4_txt} di level {'Support' if h4_b==1 else 'Resistance'} H1/H4 (SL ${self.cfg.m4_sl_usd:.0f}, TP 1:3.0, Lock +0.60R→+0.15R).",
                        "trigger": f"Entry saat M15 menyentuh SNR & close memantul searah H4 (maks jarak ${self.cfg.m4_max_entry_dist:.1f}).",
                        "invalidation": f"BATAL jika M15 close menembus keluar zona ±$1.50 atau jarak > ${self.cfg.m4_max_entry_dist:.1f}.",
                    }

        # 3) Otak 2 (M5): N1-N9 independent evaluations
        m5_eval: dict[str, Any] | None = None
        if df_m30_raw is not None and not df_m30_raw.empty and len(df_m5_raw) >= 120:
            m5_eval = evaluate_m5_brain_live(
                df_m5_raw,
                df_m15_raw,
                df_m30_raw,
                df_h1_raw,
                df_h4_raw,
                slippage=self.cfg.slippage,
                max_spread=self.cfg.m5_max_spread,
                max_cost_r=self.cfg.m5_max_cost_r,
                tp_rr=self.cfg.m5_rr,
            )
            if entry_pause_reason is None:
                for sid in M5_SETUP_IDS:
                    sdata = m5_eval["slots"][sid]
                    if self._slots[sid] is None and sdata["triggered"] is not None:
                        self._open_slot(sid, sdata["triggered"], self.cfg.m5_rr, "5m")

        # 4) Serialize all 12 slots independently
        slots_out: list[dict[str, Any]] = [
            self._serialize_slot("M1", price, m1_aba, m1_detail),
            self._serialize_slot("M3", price, m3_aba, m3_detail),
            self._serialize_slot("M4", price, m4_aba, m4_detail),
        ]
        for sid in M5_SETUP_IDS:
            if entry_pause_reason is not None and self._slots[sid] is None:
                slots_out.append(self._serialize_slot(sid, price, None, entry_pause_reason))
            elif m5_eval is not None:
                sdata = m5_eval["slots"][sid]
                slots_out.append(self._serialize_slot(sid, price, sdata["aba"], sdata["detail"]))
            else:
                slots_out.append(self._serialize_slot(sid, price, None, "Data M30 belum tersedia"))

        common_levels = {
            "regime": regime,
            "session": sess_label,
            "h4_bias": f"{h4_txt} • MS {ms_txt}",
            "four_tf_label": m5_eval["four_tf_label"] if m5_eval else f"H4:{h4_txt}",
            "spread": round(sp, 3),
            "max_spread": self.cfg.max_spread,
            "base_high": round(bh_now, 2),
            "base_low": round(bl_now, 2),
            "base_m5_high": m5_eval["base_m5_high"] if m5_eval else None,
            "base_m5_low": m5_eval["base_m5_low"] if m5_eval else None,
            "supply_zone": {"proximal": near_res, "distal": round(near_res + self.cfg.m4_tol, 2), "score": 1} if near_res is not None else None,
            "demand_zone": {"proximal": near_sup, "distal": round(near_sup - self.cfg.m4_tol, 2), "score": 1} if near_sup is not None else None,
            "fvg_zone": fvg_zone,
            "slots": slots_out,
            "news_guard": news_guard,
            "open_monday_blocked": open_monday_blocked,
        }

        checks = [
            MethodCheck(name=s["name"], passed=(s["status"] == "RUNNING"), detail=s["detail"])
            for s in slots_out
        ]

        # Backward-compatible top-level signal picked from first RUNNING, else first ABA_ABA
        running_slots = [s for s in slots_out if s["status"] == "RUNNING"]
        aba_slots = [s for s in slots_out if s["status"] == "ABA_ABA"]
        primary = running_slots[0] if running_slots else (aba_slots[0] if aba_slots else None)

        if primary is not None and primary["status"] == "RUNNING":
            return {
                **common_levels,
                "signal": TradeSignal(
                    timestamp=ts_int,
                    time_iso=iso,
                    direction=primary["direction"],
                    entry=primary["entry"],
                    sl=primary["active_sl"],
                    tp=primary["tp"],
                    risk_reward=primary["risk_reward"],
                    ai_confidence=0.0,
                    method_score=len(running_slots),
                    checks=checks,
                    reason=primary["entry_reason"] or primary["detail"],
                    setup_type="RUNNING_TRADE",
                    features={},
                    trigger_price=primary["entry"],
                    aba_aba_condition=primary["invalidation"],
                ).to_dict(),
                "tp1": primary["lock_trigger"],
                "tp2": primary["tp"],
                "tp1_hit": primary["lock_active"],
                "aba_aba": None,
            }

        primary_aba = primary["aba_aba"] if primary is not None else None
        direction = "WAIT"
        if primary_aba is not None:
            direction = "STANDBY_BUY" if primary_aba["direction"] == "BUY" else "STANDBY_SELL"
        last_evt = next(iter(self._last_msgs.values()), None)
        self._last_msgs.clear()
        msg = last_evt or (
            f"ABA-ABA {primary_aba['setup']} ({primary_aba['direction']}) di {primary_aba['zone']}."
            if primary_aba
            else f"Sesi: {sess_label} | H4: {h4_txt} • MS: {ms_txt}. Menunggu setup M1/M3/M4 atau N1–N4."
        )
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
                method_score=len(aba_slots),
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
