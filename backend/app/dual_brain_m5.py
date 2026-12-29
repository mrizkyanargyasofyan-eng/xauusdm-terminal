"""
Otak 2 — M5 Scalping/Fast Engine (100% standalone from M1/M3/M4):
  N1: Base Break (M5, 4-TF aligned, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)
  N2: Pola N Pullback (M5, 4-TF + BOS body-close, break 6-candle, body >= 55%, SL <= $12, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)
  N3: SNR H1/H4 Bounce (M5, 4-TF aligned, SL <= $12, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)
  N4: Sweep + MSS + Retest (M5, H1+M15 aligned, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)

  N5: Base Kecil + SNR (M5, 4-TF aligned, SL <= $12, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)
  N6: BOS/CHoCH + OB Retest (M5, 4-TF aligned, SL <= $12, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)
  N7: DB/DT + Liquidity Grab + Breaker Retest (M5, 4-TF aligned, SL <= $15, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)
  N8: Trendline 3-Touch Break (M5, H4 aligned, body >= 55%, SL swing <= $15, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)
  N9: Trendline M15 3-Touch M5clean -> M5 Break (H4 aligned, body >= 55%, SL swing <= $15, cost_r <= 5%, TP 1:3.0, Lock +0.60R -> +0.15R)

Zero lookahead: every HTF bias & liquidity pool is shifted by 1 closed bar,
and every H1/H4 pivot is confirmed causally after k bars.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

M5_SETUP_NAMES = {
    "N1": "N1: Base Break (M5)",
    "N2": "N2: Pola N Pullback (M5)",
    "N3": "N3: SNR Multi-TF Anchor (M5)",
    "N4": "N4: Sweep + MSS + Retest (M5)",
    "N5": "N5: Base Kecil + SNR (M5)",
    "N6": "N6: BOS/CHoCH + OB (M5)",
    "N7": "N7: DB/DT + Grab + Breaker (M5)",
    "N8": "N8: Trendline 3-Touch Break (M5)",
    "N9": "N9: Trendline M15→M5 Break",
}

DEFAULT_M5_MAX_SL: dict[str, float] = {
    "N1": 15.0,
    "N2": 12.0,
    "N3": 12.0,
    "N4": 15.0,
    "N5": 12.0,
    "N6": 12.0,
    "N7": 15.0,
    "N8": 15.0,
    "N9": 15.0,
}

TF_RANK_NAMES = {1: "M5", 2: "M15", 3: "M30", 4: "H1", 5: "H4"}


def _atr14(df: pd.DataFrame) -> pd.Series:
    """Wilder RMA ATR(14) matching compare_3_finalists.py & backtest_metode3.py."""
    hi, lo, cl = df["high"], df["low"], df["close"]
    pc = cl.shift(1)
    tr = pd.concat([(hi - lo), (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 14, adjust=False).mean().clip(lower=0.2)


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _tf_bias_series(df: pd.DataFrame, col_name: str, require_close_vs_e50: bool = False) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[col_name])
    e20 = _ema(df["close"], 20)
    e50 = _ema(df["close"], 50)
    if require_close_vs_e50:
        b = np.where((df["close"] > e50) & (e20 > e50), 1, np.where((df["close"] < e50) & (e20 < e50), -1, 0))
    else:
        b = np.where(e20 > e50, 1, np.where(e20 < e50, -1, 0))
    return pd.DataFrame({col_name: b}, index=df.index).shift(1)


def _get_pivots_causal(hi: np.ndarray, lo: np.ndarray, k: int = 3) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    n = len(hi)
    ph: list[tuple[int, int, float]] = []
    pl: list[tuple[int, int, float]] = []
    for i in range(k, n - k):
        wh = hi[i - k : i + k + 1]
        wl = lo[i - k : i + k + 1]
        if hi[i] == np.max(wh) and np.sum(wh == hi[i]) == 1:
            ph.append((i + k, i, float(hi[i])))
        if lo[i] == np.min(wl) and np.sum(wl == lo[i]) == 1:
            pl.append((i + k, i, float(lo[i])))
    return ph, pl


def _compute_strict_bos_ms(
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    k: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal Market Structure (#10 Wicks Don't Count: BODY CLOSE ONLY beyond confirmed swings)."""
    n = len(cl)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(k, n - k):
        wh = hi[i - k : i + k + 1]
        wl = lo[i - k : i + k + 1]
        if hi[i] == np.max(wh) and np.sum(wh == hi[i]) == 1:
            ph[i + k] = hi[i]
        if lo[i] == np.min(wl) and np.sum(wl == lo[i]) == 1:
            pl[i + k] = lo[i]

    ms = np.zeros(n, dtype=int)
    last_sh = last_sl = np.nan
    cur = 0
    for i in range(min(30, n), n):
        if not np.isnan(ph[i]):
            last_sh = ph[i]
        if not np.isnan(pl[i]):
            last_sl = pl[i]
        if not np.isnan(last_sh) and not np.isnan(last_sl):
            if cl[i] > last_sh and cl[i - 1] <= last_sh:
                cur = 1
            elif cl[i] < last_sl and cl[i - 1] >= last_sl:
                cur = -1
        ms[i] = cur
    return ms, ph, pl


def _to_unix_s(idx: pd.DatetimeIndex) -> np.ndarray:
    epoch = pd.Timestamp("1970-01-01", tz=idx.tz) if idx.tz is not None else pd.Timestamp("1970-01-01")
    return ((idx - epoch) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)


def _causal_pivots_arr(hi: np.ndarray, lo: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(hi)
    ph = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    for i in range(k, n - k):
        wh, wl = hi[i - k : i + k + 1], lo[i - k : i + k + 1]
        if hi[i] == np.max(wh) and np.sum(wh == hi[i]) == 1:
            ph[i + k] = hi[i]
        if lo[i] == np.min(wl) and np.sum(wl == lo[i]) == 1:
            pl[i + k] = lo[i]
    return ph, pl


def _has_3rd_touch(
    p1i: int,
    p1y: float,
    slope_b: float,
    p2i: int,
    arr_hl: np.ndarray,
    is_res: bool,
    a_val: float,
    min_span: int = 12,
) -> bool:
    if p2i - p1i < min_span:
        return False
    tol = max(0.35 * a_val, 0.5)
    for m in range(p1i + 2, p2i - 1):
        lv = p1y + slope_b * (m - p1i)
        if (is_res and arr_hl[m] >= lv - tol) or ((not is_res) and arr_hl[m] <= lv + tol):
            return True
    return False


def _build_m15_tl_events(
    df_m15_raw: pd.DataFrame,
    k: int = 3,
    min_span_bars: int = 8,
    max_span_bars: int = 60,
) -> list[tuple[int, bool, int, float, float, int, float, int]]:
    """Build strictly causal M15 3-touch trendlines parameterized in unix seconds."""
    if df_m15_raw.empty or len(df_m15_raw) < 35:
        return []
    atr = _atr14(df_m15_raw).clip(lower=0.2).values
    hi, lo, cl = df_m15_raw["high"].values, df_m15_raw["low"].values, df_m15_raw["close"].values
    ts_s = _to_unix_s(df_m15_raw.index)
    shift_s = 15 * 60
    ph, pl = _causal_pivots_arr(hi, lo, k)

    events: list[tuple[int, bool, int, float, float, int, float, int]] = []
    sh_list: list[tuple[int, int, float]] = []
    sl_list: list[tuple[int, int, float]] = []
    for i in range(30, len(cl)):
        a = float(atr[i])
        birth_ts = int(ts_s[i] + shift_s)
        if not np.isnan(ph[i]):
            piv_i, piv_y = i - k, float(ph[i])
            sh_list = (sh_list + [(piv_i, int(ts_s[piv_i]), piv_y)])[-8:]
            for p1i, p1t, p1y in reversed(sh_list[:-1]):
                span = piv_i - p1i
                if min_span_bars <= span <= max_span_bars and piv_y < p1y - 0.3 * a:
                    slope_b = (piv_y - p1y) / span
                    ms = np.arange(p1i + 1, i + 1)
                    if np.all(cl[ms] <= p1y + slope_b * (ms - p1i) + 0.15 * a):
                        if _has_3rd_touch(p1i, p1y, slope_b, piv_i, hi, True, a, min_span=min_span_bars):
                            p2t = int(ts_s[piv_i])
                            dt = p2t - p1t
                            if dt > 0:
                                slope_s = (piv_y - p1y) / dt
                                events.append((birth_ts, True, p1t, p1y, slope_s, p2t, piv_y, birth_ts + 40 * shift_s))
                            break
        if not np.isnan(pl[i]):
            piv_i, piv_y = i - k, float(pl[i])
            sl_list = (sl_list + [(piv_i, int(ts_s[piv_i]), piv_y)])[-8:]
            for p1i, p1t, p1y in reversed(sl_list[:-1]):
                span = piv_i - p1i
                if min_span_bars <= span <= max_span_bars and piv_y > p1y + 0.3 * a:
                    slope_b = (piv_y - p1y) / span
                    ms = np.arange(p1i + 1, i + 1)
                    if np.all(cl[ms] >= p1y + slope_b * (ms - p1i) - 0.15 * a):
                        if _has_3rd_touch(p1i, p1y, slope_b, piv_i, lo, False, a, min_span=min_span_bars):
                            p2t = int(ts_s[piv_i])
                            dt = p2t - p1t
                            if dt > 0:
                                slope_s = (piv_y - p1y) / dt
                                events.append((birth_ts, False, p1t, p1y, slope_s, p2t, piv_y, birth_ts + 40 * shift_s))
                            break
    events.sort(key=lambda x: x[0])
    return events


def _build_mtf_pivs(
    df_m5: pd.DataFrame,
    df_m15: pd.DataFrame,
    df_m30: pd.DataFrame,
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
) -> list[tuple[pd.Timestamp, int, float, int]]:
    """Causal multi-TF pivots (avail_ts, kind +1/-1, price, tf_rank: 1=M5..5=H4)."""
    pivs: list[tuple[pd.Timestamp, int, float, int]] = []
    sources = (
        (df_m5, 1, 3, pd.Timedelta(minutes=5)),
        (df_m15, 2, 3, pd.Timedelta(minutes=15)),
        (df_m30, 3, 3, pd.Timedelta(minutes=30)),
        (df_h1, 4, 3, pd.Timedelta(hours=1)),
        (df_h4, 5, 3, pd.Timedelta(hours=4)),
    )
    for df_src, rk, k, td in sources:
        if df_src.empty:
            continue
        ph, pl = _get_pivots_causal(df_src["high"].values, df_src["low"].values, k)
        for ci, _pi, p in ph:
            pivs.append((df_src.index[ci] + td, -1, p, rk))
        for ci, _pi, p in pl:
            pivs.append((df_src.index[ci] + td, 1, p, rk))
    pivs.sort(key=lambda x: x[0])
    return pivs


def _sim_lock(
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    start_i: int,
    d: int,
    entry: float,
    sl: float,
    tp_rr: float,
    cost_r: float,
    lock_trig_r: float,
    lock_val_r: float,
    max_bars: int,
) -> tuple[int, float, str, int] | None:
    risk = d * (entry - sl)
    if risk <= 0:
        return None
    tp = entry + d * tp_rr * risk
    cur_sl = sl
    locked = False
    end_i = min(start_i + max_bars, len(hi))
    for j in range(start_i, end_i):
        if d == 1:
            if lo[j] <= cur_sl:
                r = (cur_sl - entry) / risk - cost_r
                return (1 if r > 0 else 0, float(r), "WIN_LOCK" if (locked and r > 0) else "LOSS", j)
            if hi[j] >= tp:
                return (1, float(tp_rr - cost_r), "WIN_TP", j)
            if (not locked) and hi[j] >= entry + lock_trig_r * risk:
                cur_sl = entry + lock_val_r * risk
                locked = True
        else:
            if hi[j] >= cur_sl:
                r = (entry - cur_sl) / risk - cost_r
                return (1 if r > 0 else 0, float(r), "WIN_LOCK" if (locked and r > 0) else "LOSS", j)
            if lo[j] <= tp:
                return (1, float(tp_rr - cost_r), "WIN_TP", j)
            if (not locked) and lo[j] <= entry - lock_trig_r * risk:
                cur_sl = entry - lock_val_r * risk
                locked = True
    pnl_r = (d * (cl[end_i - 1] - entry) / risk) - cost_r
    return (1 if pnl_r > 0 else 0, float(pnl_r), "TIME_WIN" if pnl_r > 0 else "TIME_LOSS", end_i - 1)


def backtest_m5_brain(
    df_m5_raw: pd.DataFrame,
    df_m15_raw: pd.DataFrame,
    df_m30_raw: pd.DataFrame,
    df_h1_raw: pd.DataFrame,
    df_h4_raw: pd.DataFrame,
    *,
    slippage: float = 0.10,
    max_spread: float = 0.30,
    max_cost_r: float = 0.05,
    tp_rr: float = 3.0,
    lock_trig_r: float = 0.60,
    lock_val_r: float = 0.15,
    max_bars: int = 144,
    max_sl_map: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Run independent 9-slot backtest for Otak 2 (N1-N9) over full history."""
    if df_m5_raw.empty or df_m15_raw.empty or df_m30_raw.empty or df_h1_raw.empty or df_h4_raw.empty:
        return []
    sl_caps = {**DEFAULT_M5_MAX_SL, **(max_sl_map or {})}

    mtf_pivs = _build_mtf_pivs(df_m5_raw, df_m15_raw, df_m30_raw, df_h1_raw, df_h4_raw)
    d = df_m5_raw.copy()
    d["atr"] = _atr14(d).clip(lower=0.2)
    d["atr15"] = _atr14(df_m15_raw).shift(1).reindex(d.index, method="ffill").bfill()
    d["e20"] = _ema(d["close"], 20)
    d["e50"] = _ema(d["close"], 50)
    if "spread" not in d.columns:
        d["spread"] = 0.16

    for src, col, req_c in (
        (df_h4_raw, "h4_b", False),
        (df_h1_raw, "h1_b", False),
        (df_h1_raw, "h1_strict", True),
        (df_m30_raw, "m30_b", False),
        (df_m15_raw, "m15_b", False),
    ):
        d = d.join(_tf_bias_series(src, col, req_c).reindex(d.index, method="ffill").fillna(0))

    m15_sh = df_m15_raw["high"].rolling(12).max().shift(1)
    m15_sl = df_m15_raw["low"].rolling(12).min().shift(1)
    d["liq_h"] = m15_sh.reindex(d.index, method="ffill").bfill()
    d["liq_l"] = m15_sl.reindex(d.index, method="ffill").bfill()

    op, hi, lo, cl = d["open"].values, d["high"].values, d["low"].values, d["close"].values
    atr, atr15, spr = d["atr"].values, d["atr15"].values, d["spread"].values
    e20, e50 = d["e20"].values, d["e50"].values
    h4b, h1b, h1s = d["h4_b"].values, d["h1_b"].values, d["h1_strict"].values
    m30b, m15b = d["m30_b"].values, d["m15_b"].values
    liq_h, liq_l = d["liq_h"].values, d["liq_l"].values
    idxs = d.index
    n = len(d)

    piv_ptr = 0
    s_by_rk: dict[int, list[tuple[pd.Timestamp, float, int]]] = {rk: [] for rk in (1, 2, 3, 4, 5)}
    r_by_rk: dict[int, list[tuple[pd.Timestamp, float, int]]] = {rk: [] for rk in (1, 2, 3, 4, 5)}
    free_slot = {"N1": -1, "N2": -1, "N3": -1, "N4": -1, "N5": -1, "N6": -1, "N7": -1, "N8": -1, "N9": -1}
    busy_cd = {"N1": -1, "N2": -1, "N3": -1, "N4": -1, "N5": -1, "N6": -1, "N7": -1, "N8": -1, "N9": -1}
    ms5, ph5, pl5 = _compute_strict_bos_ms(hi, lo, cl, k=4)
    ph_tl8, pl_tl8 = _causal_pivots_arr(hi, lo, k=5)
    tl8_sh: list[tuple[int, float]] = []
    tl8_sl: list[tuple[int, float]] = []
    tl8_dn: tuple[int, float, float, int, int] | None = None
    tl8_up: tuple[int, float, float, int, int] | None = None
    ts_s = _to_unix_s(idxs)
    dows = idxs.day_of_week.values
    tl9_events = _build_m15_tl_events(df_m15_raw, k=3, min_span_bars=8, max_span_bars=60)
    tl9_ptr = 0
    tl9_dn: tuple[int, float, float, int, int] | None = None
    tl9_up: tuple[int, float, float, int, int] | None = None
    ob_last_sh = ob_last_sl = np.nan
    obs_n6: list[tuple[int, float, float, int]] = []
    n7_lows: list[tuple[int, float]] = []
    n7_highs: list[tuple[int, float]] = []
    n7_sw: tuple[int, float, float, int] | None = None
    n7_rt: tuple[int, float, float, int] | None = None
    sweep_state: dict[str, Any] | None = None
    retest_state: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []

    def try_emit(sid: str, i: int, d_dir: int, sl_p: float, reason: str, mb: int = max_bars, cd: int = 6) -> bool:
        if i <= busy_cd[sid]:
            return False
        ts = idxs[i]
        sp = float(spr[i])
        eb = float(op[i + 1])
        max_sl = float(sl_caps.get(sid, 15.0))
        if sid in ("N1", "N2", "N3", "N5"):
            risk_raw = d_dir * (eb - sl_p)
            if risk_raw <= 0 or risk_raw < 2.0 or risk_raw > max_sl:
                return False
            if sid != "N5" and risk_raw > 5.0 * float(atr[i]):
                return False
            busy_cd[sid] = i + cd
        if i <= free_slot[sid]:
            return False
        entry = eb + d_dir * slippage
        risk = d_dir * (entry - sl_p)
        if sid in ("N8", "N9"):
            if risk < 2.0 or risk > max_sl:
                return False
        elif risk <= 0 or risk > max_sl:
            return False
        cr = (sp + slippage) / risk
        if cr > max_cost_r:
            return False
        res = _sim_lock(hi, lo, cl, i + 1, d_dir, entry, sl_p, tp_rr, cr, lock_trig_r, lock_val_r, mb)
        if res is None:
            return False
        w, pnl_r, out_str, exit_i = res
        trades.append(
            {
                "timestamp": int(ts.timestamp()),
                "time_iso": ts.isoformat(),
                "year": int(ts.year),
                "setup": sid,
                "setup_type": M5_SETUP_NAMES[sid],
                "brain": "M5",
                "direction": "BUY" if d_dir == 1 else "SELL",
                "timeframe": "5m",
                "entry": round(entry, 2),
                "sl": round(sl_p, 2),
                "tp1": round(entry + d_dir * lock_trig_r * risk, 2),
                "tp2": round(entry + d_dir * tp_rr * risk, 2),
                "outcome": out_str,
                "win": w,
                "pnl_r": round(pnl_r, 3),
                "entry_reason": reason,
            }
        )
        free_slot[sid] = exit_i
        if sid in ("N8", "N9"):
            busy_cd[sid] = i + cd
        return True

    for i in range(100, n - 4):
        ts = idxs[i]
        sp = float(spr[i])
        a = float(atr[i])
        while piv_ptr < len(mtf_pivs) and mtf_pivs[piv_ptr][0] <= ts:
            pt, kd, lv, rk = mtf_pivs[piv_ptr]
            (s_by_rk if kd == 1 else r_by_rk)[rk].append((pt, lv, rk))
            piv_ptr += 1
        if i % 200 == 0:
            for rk, days in ((1, 3), (2, 7), (3, 16), (4, 16), (5, 16)):
                cut = ts - pd.Timedelta(days=days)
                if len(s_by_rk[rk]) > 25:
                    s_by_rk[rk] = [x for x in s_by_rk[rk] if x[0] >= cut][-25:]
                if len(r_by_rk[rk]) > 25:
                    r_by_rk[rk] = [x for x in r_by_rk[rk] if x[0] >= cut][-25:]

        rng = max(hi[i] - lo[i], 1e-6)
        br = abs(cl[i] - op[i]) / rng
        hb, h1v, h1sv, m30v, m15v = int(h4b[i]), int(h1b[i]), int(h1s[i]), int(m30b[i]), int(m15b[i])

        # --- N4: Sweep + MSS + Retest (H1 strict + M15 aligned) ---
        if h1sv != 0 and h1sv == m15v and sp <= max_spread:
            if h1sv == 1 and lo[i] < liq_l[i] and cl[i] > liq_l[i]:
                sweep_state = {"d": 1, "ext": float(lo[i]), "mss": float(np.max(hi[i - 6 : i])), "exp": i + 10}
            elif h1sv == -1 and hi[i] > liq_h[i] and cl[i] < liq_h[i]:
                sweep_state = {"d": -1, "ext": float(hi[i]), "mss": float(np.min(lo[i - 6 : i])), "exp": i + 10}
        if sweep_state is not None:
            if i > sweep_state["exp"]:
                sweep_state = None
            else:
                sd = sweep_state["d"]
                if sd == 1 and lo[i] < sweep_state["ext"]:
                    sweep_state["ext"] = float(lo[i])
                elif sd == -1 and hi[i] > sweep_state["ext"]:
                    sweep_state["ext"] = float(hi[i])
                broke = (sd == 1 and cl[i] > sweep_state["mss"] and cl[i] > op[i]) or (
                    sd == -1 and cl[i] < sweep_state["mss"] and cl[i] < op[i]
                )
                if broke and h1sv == sd:
                    retest_state = {"d": sd, "ext": sweep_state["ext"], "zone": sweep_state["mss"], "exp": i + 12}
                    sweep_state = None
        if retest_state is not None:
            if i > retest_state["exp"]:
                retest_state = None
            else:
                rd = retest_state["d"]
                if (rd == 1 and cl[i] < retest_state["ext"]) or (rd == -1 and cl[i] > retest_state["ext"]):
                    retest_state = None
                else:
                    retested = (
                        rd == 1 and lo[i] <= retest_state["zone"] + 0.25 * a and cl[i] > retest_state["zone"] and cl[i] > op[i]
                    ) or (
                        rd == -1 and hi[i] >= retest_state["zone"] - 0.25 * a and cl[i] < retest_state["zone"] and cl[i] < op[i]
                    )
                    if retested and sp <= max_spread and h1sv == rd:
                        sl_p = (retest_state["ext"] - 0.15 * a - sp) if rd == 1 else (retest_state["ext"] + 0.15 * a + sp)
                        try_emit(
                            "N4",
                            i,
                            rd,
                            sl_p,
                            f"Sweep liquidity + MSS + retest {retest_state['zone']:.2f} searah H1/M15",
                            mb=96,
                        )
                        retest_state = None

        # N8: M5 Trendline 3-Touch Break (H4 aligned, body >= 55%, SL swing <= $15, skip Sunday UTC entries)
        if not np.isnan(ph_tl8[i]):
            piv_i, piv_y = i - 5, float(ph_tl8[i])
            tl8_sh = (tl8_sh + [(piv_i, piv_y)])[-8:]
            for p1i, p1y in reversed(tl8_sh[:-1]):
                span = piv_i - p1i
                if 8 <= span <= 80 and piv_y < p1y - 0.3 * a:
                    slope = (piv_y - p1y) / span
                    ms_idx = np.arange(p1i + 1, i + 1)
                    if np.all(cl[ms_idx] <= p1y + slope * (ms_idx - p1i) + 0.15 * a):
                        if _has_3rd_touch(p1i, p1y, slope, piv_i, hi, True, a, min_span=12):
                            tl8_dn = (p1i, p1y, slope, piv_i, i + 80)
                        break
        if not np.isnan(pl_tl8[i]):
            piv_i, piv_y = i - 5, float(pl_tl8[i])
            tl8_sl = (tl8_sl + [(piv_i, piv_y)])[-8:]
            for p1i, p1y in reversed(tl8_sl[:-1]):
                span = piv_i - p1i
                if 8 <= span <= 80 and piv_y > p1y + 0.3 * a:
                    slope = (piv_y - p1y) / span
                    ms_idx = np.arange(p1i + 1, i + 1)
                    if np.all(cl[ms_idx] >= p1y + slope * (ms_idx - p1i) - 0.15 * a):
                        if _has_3rd_touch(p1i, p1y, slope, piv_i, lo, False, a, min_span=12):
                            tl8_up = (p1i, p1y, slope, piv_i, i + 80)
                        break
        for tl, is_dn in ((tl8_dn, True), (tl8_up, False)):
            if tl is None:
                continue
            p1i, p1y, slope, p2i, exp_i = tl
            clear = i > exp_i
            if not clear:
                lv = p1y + slope * (i - p1i)
                lvp = p1y + slope * (i - 1 - p1i)
                hit_up = is_dn and cl[i] > lv and cl[i - 1] <= lvp and cl[i] > op[i]
                hit_dn = (not is_dn) and cl[i] < lv and cl[i - 1] >= lvp and cl[i] < op[i]
                if hit_up or hit_dn:
                    dd = 1 if hit_up else -1
                    if dows[i] != 6 and sp <= max_spread and br >= 0.55 and hb == dd:
                        sl_p = (
                            float(np.min(lo[max(p2i, i - 16) : i + 1])) - 0.20 * a - sp
                            if dd == 1
                            else float(np.max(hi[max(p2i, i - 16) : i + 1])) + 0.20 * a + sp
                        )
                        try_emit(
                            "N8",
                            i,
                            dd,
                            sl_p,
                            f"Break Trendline M5 3-Touch ~{lv:.2f} searah H4 {'BULL' if dd==1 else 'BEAR'}, body {br*100:.0f}%",
                            cd=8,
                        )
                    clear = True
            if clear:
                if is_dn:
                    tl8_dn = None
                else:
                    tl8_up = None

        # N9: M15 Trendline 3-Touch verified clean on M5 -> M5 break (H4 aligned, body >= 55%, SL swing <= $15)
        now_t = int(ts_s[i])
        while tl9_ptr < len(tl9_events) and tl9_events[tl9_ptr][0] <= now_t:
            _, is_dn9, p1t, p1y, slope_s, p2t, _, exp_t = tl9_events[tl9_ptr]
            tl9_ptr += 1
            j0 = int(np.searchsorted(ts_s, p1t, side="left"))
            if j0 >= i:
                continue
            lvs9 = p1y + slope_s * (ts_s[j0:i] - p1t)
            if is_dn9 and not np.all(cl[j0:i] <= lvs9 + 0.15 * a):
                continue
            if (not is_dn9) and not np.all(cl[j0:i] >= lvs9 - 0.15 * a):
                continue
            if is_dn9:
                tl9_dn = (p1t, p1y, slope_s, p2t, exp_t)
            else:
                tl9_up = (p1t, p1y, slope_s, p2t, exp_t)
        for tl, is_dn in ((tl9_dn, True), (tl9_up, False)):
            if tl is None:
                continue
            p1t, p1y, slope_s, p2t, exp_t = tl
            clear = now_t > exp_t
            if not clear:
                lv = p1y + slope_s * (now_t - p1t)
                lvp = p1y + slope_s * (int(ts_s[i - 1]) - p1t)
                hit_up = is_dn and cl[i] > lv and cl[i - 1] <= lvp and cl[i] > op[i]
                hit_dn = (not is_dn) and cl[i] < lv and cl[i - 1] >= lvp and cl[i] < op[i]
                if hit_up or hit_dn:
                    dd = 1 if hit_up else -1
                    if dows[i] != 6 and sp <= max_spread and br >= 0.55 and hb == dd:
                        j2 = min(max(int(np.searchsorted(ts_s, p2t, side="left")), i - 24), i)
                        sl_p = (
                            float(np.min(lo[j2 : i + 1])) - 0.20 * a - sp
                            if dd == 1
                            else float(np.max(hi[j2 : i + 1])) + 0.20 * a + sp
                        )
                        try_emit(
                            "N9",
                            i,
                            dd,
                            sl_p,
                            f"Break Trendline M15 (cek bersih M5) ~{lv:.2f} searah H4 {'BULL' if dd==1 else 'BEAR'}, body {br*100:.0f}%",
                            cd=8,
                        )
                    clear = True
            if clear:
                if is_dn:
                    tl9_dn = None
                else:
                    tl9_up = None

        # Skip Sunday UTC (Monday 05:00-07:00 WIB market open)
        if ts.day_of_week == 6:
            continue

        # Update N6 (BOS/CHoCH + OB) & N7 (DB/DT + Grab + Breaker) state machines causally on every bar
        if not np.isnan(ph5[i]):
            ob_last_sh = float(ph5[i])
            n7_highs = (n7_highs + [(i, float(ph5[i]))])[-10:]
        if not np.isnan(pl5[i]):
            ob_last_sl = float(pl5[i])
            n7_lows = (n7_lows + [(i, float(pl5[i]))])[-10:]

        # N6 event detection (#10 body close ONLY)
        ev_n6 = 0
        if not np.isnan(ob_last_sh) and cl[i] > ob_last_sh and cl[i - 1] <= ob_last_sh:
            ev_n6 = 1
            ob_last_sh = np.nan
        elif not np.isnan(ob_last_sl) and cl[i] < ob_last_sl and cl[i - 1] >= ob_last_sl:
            ev_n6 = -1
            ob_last_sl = np.nan
        if ev_n6 != 0:
            for k in range(i - 1, max(1, i - 10), -1):
                if (ev_n6 == 1 and cl[k] < op[k]) or (ev_n6 == -1 and cl[k] > op[k]):
                    top_ob, bot_ob = float(hi[k]), float(lo[k])
                    if 0.3 <= (top_ob - bot_ob) <= 8.0:
                        obs_n6.append((ev_n6, top_ob, bot_ob, i + 20))
                    break

        # N6 retest check (4-TF aligned)
        if sp <= max_spread and obs_n6:
            kept_obs: list[tuple[int, float, float, int]] = []
            fired_n6 = False
            for od, top_ob, bot_ob, exp_i in obs_n6:
                if i > exp_i or (od == 1 and cl[i] < bot_ob) or (od == -1 and cl[i] > top_ob):
                    continue
                if (
                    not fired_n6
                    and i > free_slot["N6"]
                    and hb != 0
                    and (hb == h1v == m30v == m15v == od)
                    and (
                        (od == 1 and lo[i] <= top_ob and cl[i] > bot_ob and cl[i] > op[i])
                        or (od == -1 and hi[i] >= bot_ob and cl[i] < top_ob and cl[i] < op[i])
                    )
                ):
                    sl_p = (bot_ob - 0.20 * a - sp) if od == 1 else (top_ob + 0.20 * a + sp)
                    if try_emit(
                        "N6",
                        i,
                        od,
                        sl_p,
                        f"Retest Order Block {bot_ob:.2f}–{top_ob:.2f} pasca BOS/CHoCH body-close searah 4-TF",
                        mb=120,
                    ):
                        fired_n6 = True
                        continue
                kept_obs.append((od, top_ob, bot_ob, exp_i))
            obs_n6 = kept_obs[-6:]

        # N7 (#4 DB/DT + Liquidity Grab + Breakout + Breaker Retest)
        if len(n7_lows) >= 2 and i > free_slot["N7"]:
            l1i, l1p = n7_lows[-2]
            l2i, l2p = n7_lows[-1]
            if 5 <= (l2i - l1i) <= 45 and abs(l2p - l1p) <= max(0.8 * a, 1.5) and lo[i] < min(l1p, l2p) and cl[i] > min(l1p, l2p):
                n7_sw = (1, float(lo[i]), float(np.max(hi[l1i : i + 1])), i + 14)
        if len(n7_highs) >= 2 and i > free_slot["N7"] and n7_sw is None:
            h1i, h1p = n7_highs[-2]
            h2i, h2p = n7_highs[-1]
            if 5 <= (h2i - h1i) <= 45 and abs(h2p - h1p) <= max(0.8 * a, 1.5) and hi[i] > max(h1p, h2p) and cl[i] < max(h1p, h2p):
                n7_sw = (-1, float(hi[i]), float(np.min(lo[h1i : i + 1])), i + 14)
        if n7_sw is not None:
            sd7, ext7, brk7, exp7 = n7_sw
            if i > exp7:
                n7_sw = None
            else:
                if sd7 == 1 and lo[i] < ext7:
                    ext7 = float(lo[i])
                elif sd7 == -1 and hi[i] > ext7:
                    ext7 = float(hi[i])
                n7_sw = (sd7, ext7, brk7, exp7)
                if (sd7 == 1 and cl[i] > brk7) or (sd7 == -1 and cl[i] < brk7):
                    n7_rt = (sd7, ext7, brk7, i + 18)
                    n7_sw = None
        if n7_rt is not None:
            rd7, ext7, brk7, exp7 = n7_rt
            if i > exp7 or (rd7 == 1 and cl[i] < ext7) or (rd7 == -1 and cl[i] > ext7):
                n7_rt = None
            elif (
                (rd7 == 1 and lo[i] <= brk7 + 0.35 * a and cl[i] > brk7 and cl[i] > op[i])
                or (rd7 == -1 and hi[i] >= brk7 - 0.35 * a and cl[i] < brk7 and cl[i] < op[i])
            ):
                if sp <= max_spread and hb != 0 and (hb == h1v == m30v == m15v == rd7):
                    sl_p = (ext7 - 0.20 * a - sp) if rd7 == 1 else (ext7 + 0.20 * a + sp)
                    try_emit(
                        "N7",
                        i,
                        rd7,
                        sl_p,
                        f"{'Double Bottom' if rd7==1 else 'Double Top'} + liquidity grab + retest breaker {brk7:.2f} searah 4-TF",
                        mb=120,
                    )
                n7_rt = None

        # --- N1, N2, N3, N5 require 4-TF alignment (H4 + H1 + M30 + M15) ---
        if sp > max_spread or hb == 0 or not (hb == h1v == m30v == m15v):
            continue

        # N1: Base Break (M5 8-bar) + #10 Strict M5 BOS body-close filter
        if ms5[i] == hb and br >= 0.60 and 0.7 * a <= rng <= 2.4 * a:
            bh = float(np.max(hi[i - 8 : i]))
            bl = float(np.min(lo[i - 8 : i]))
            if 0.8 * a <= (bh - bl) <= 3.2 * a:
                if hb == 1 and cl[i] > bh and cl[i] > op[i] and e20[i] > e50[i]:
                    try_emit("N1", i, 1, bl - 0.20 * a - sp, f"Break Base M5 {bl:.2f}–{bh:.2f} searah 4-TF & BOS body-close, body {br*100:.0f}%")
                elif hb == -1 and cl[i] < bl and cl[i] < op[i] and e20[i] < e50[i]:
                    try_emit("N1", i, -1, bh + 0.20 * a + sp, f"Break Base M5 {bl:.2f}–{bh:.2f} searah 4-TF & BOS body-close, body {br*100:.0f}%")

        # N2: Pola N Pullback (M5) — #8: BOS body-close, break 6-candle, body >= 55%, SL <= $12
        if ms5[i] == hb and br >= 0.55 and rng >= 0.55 * a:
            if hb == 1 and e20[i] > e50[i] and cl[i] > op[i] and any(lo[k] <= e20[k] + 0.15 * a for k in range(i - 4, i)) and cl[i] > np.max(hi[i - 6 : i]):
                try_emit("N2", i, 1, float(np.min(lo[i - 4 : i + 1])) - 0.30 * a - sp, "Pola N pullback EMA20 & break 6-candle searah 4-TF & BOS body-close", cd=5)
            elif hb == -1 and e20[i] < e50[i] and cl[i] < op[i] and any(hi[k] >= e20[k] - 0.15 * a for k in range(i - 4, i)) and cl[i] < np.min(lo[i - 6 : i]):
                try_emit("N2", i, -1, float(np.max(hi[i - 4 : i + 1])) + 0.30 * a + sp, "Pola N pullback EMA20 & break 6-candle searah 4-TF & BOS body-close", cd=5)

        # N3: SNR Multi-TF Anchor (M5 + M15/M30/H1/H4 confluence, anchored to HIGHEST TF price, break 2-candle)
        if br >= 0.55 and (
            (hb == 1 and cl[i] > op[i] and cl[i] > max(hi[i - 1], hi[i - 2]))
            or (hb == -1 and cl[i] < op[i] and cl[i] < min(lo[i - 1], lo[i - 2]))
        ):
            tol = max(0.8 * a, 1.5)
            conf_r = max(1.2 * float(atr15[i]), 2.5)
            age_cut = ts - pd.Timedelta(days=10)
            m5_cut = ts - pd.Timedelta(days=3)
            pool = s_by_rk if hb == 1 else r_by_rk
            m5_lvls = [x[1] for x in pool[1][-20:] if x[0] >= m5_cut]
            anchor_rk = None
            anchor_lv = None
            for rk in (5, 4, 3, 2):
                for pt, lv, _ in reversed(pool[rk][-20:]):
                    if pt < age_cut:
                        break
                    touched = (hb == 1 and lv - tol <= lo[i] <= lv + tol and cl[i] > lv) or (
                        hb == -1 and lv - tol <= hi[i] <= lv + tol and cl[i] < lv
                    )
                    if touched:
                        anchor_rk, anchor_lv = rk, lv
                        break
                if anchor_lv is not None:
                    break
            if anchor_lv is not None and anchor_rk is not None and any(abs(ml - anchor_lv) <= conf_r for ml in m5_lvls):
                tf_lbl = TF_RANK_NAMES[anchor_rk]
                sl_p = (min(lo[i], anchor_lv) - 0.35 * a - sp) if hb == 1 else (max(hi[i], anchor_lv) + 0.35 * a + sp)
                try_emit(
                    "N3",
                    i,
                    hb,
                    sl_p,
                    f"Pantulan {'Support' if hb==1 else 'Resistance'} kuat {tf_lbl} {anchor_lv:.2f} (konfluensi M5, ikut harga {tf_lbl}) searah 4-TF, break 2-candle",
                )

        # N5: Base Kecil + SNR (M5 4-bar base <= $8 touching M30/H1/H4 S/R ±$1.50, SL <= $12, 4-TF)
        if br >= 0.55:
            bh4 = float(np.max(hi[i - 4 : i]))
            bl4 = float(np.min(lo[i - 4 : i]))
            span4 = bh4 - bl4
            if 0.3 <= span4 <= 8.0:
                d5 = hb if (
                    (hb == 1 and cl[i] > bh4 and cl[i] > op[i] and e20[i] > e50[i])
                    or (hb == -1 and cl[i] < bl4 and cl[i] < op[i] and e20[i] < e50[i])
                ) else 0
                if d5 != 0:
                    cut14 = ts - pd.Timedelta(days=14)
                    htf_all = (
                        [(x[1], 5) for x in s_by_rk[5][-20:] + r_by_rk[5][-20:] if x[0] >= cut14]
                        + [(x[1], 4) for x in s_by_rk[4][-20:] + r_by_rk[4][-20:] if x[0] >= cut14]
                        + [(x[1], 3) for x in s_by_rk[3][-20:] + r_by_rk[3][-20:] if x[0] >= cut14]
                    )
                    hit_htf = next(((lv, rk) for lv, rk in htf_all if bl4 - 1.5 <= lv <= bh4 + 1.5), None)
                    if hit_htf is not None:
                        sl_p = (bl4 - 0.15 * a - sp) if d5 == 1 else (bh4 + 0.15 * a + sp)
                        try_emit(
                            "N5",
                            i,
                            d5,
                            sl_p,
                            f"Base kecil M5 {bl4:.2f}–{bh4:.2f} (${span4:.2f}) di S/R {TF_RANK_NAMES[hit_htf[1]]} {hit_htf[0]:.2f}, searah 4-TF",
                            mb=120,
                            cd=5,
                        )

    return trades


def _last_closed_bias(df: pd.DataFrame, require_close_vs_e50: bool = False) -> int:
    if df.empty or len(df) < 3:
        return 0
    e20 = _ema(df["close"], 20)
    e50 = _ema(df["close"], 50)
    c = float(df["close"].iloc[-2])
    v20 = float(e20.iloc[-2])
    v50 = float(e50.iloc[-2])
    if require_close_vs_e50:
        return 1 if (c > v50 and v20 > v50) else (-1 if (c < v50 and v20 < v50) else 0)
    return 1 if v20 > v50 else (-1 if v20 < v50 else 0)


def _lbl(b: int) -> str:
    return "BULL" if b == 1 else ("BEAR" if b == -1 else "NETRAL")


def evaluate_m5_brain_live(
    df_m5_raw: pd.DataFrame,
    df_m15_raw: pd.DataFrame,
    df_m30_raw: pd.DataFrame,
    df_h1_raw: pd.DataFrame,
    df_h4_raw: pd.DataFrame,
    *,
    slippage: float = 0.10,
    max_spread: float = 0.30,
    max_cost_r: float = 0.05,
    tp_rr: float = 3.0,
    max_sl_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate live triggers & ABA-ABA for all 9 Otak-2 M5 slots (N1-N9)."""
    sl_caps = {**DEFAULT_M5_MAX_SL, **(max_sl_map or {})}
    d5 = df_m5_raw.iloc[-180:].copy()
    d5["atr"] = _atr14(d5).clip(lower=0.2)
    d5["e20"] = _ema(d5["close"], 20)
    d5["e50"] = _ema(d5["close"], 50)
    r5 = d5.iloc[-2]  # last closed M5 candle
    live = d5.iloc[-1]
    ts = d5.index[-1]
    price = float(live["close"])
    sp = float(live.get("spread", 0.16))
    a5 = float(r5["atr"])
    rng5 = max(float(r5["high"]) - float(r5["low"]), 1e-6)
    br5 = abs(float(r5["close"]) - float(r5["open"])) / rng5
    e20_5, e50_5 = float(r5["e20"]), float(r5["e50"])

    h4_b = _last_closed_bias(df_h4_raw.iloc[-120:], False)
    h1_b = _last_closed_bias(df_h1_raw.iloc[-120:], False)
    h1_s = _last_closed_bias(df_h1_raw.iloc[-120:], True)
    m30_b = _last_closed_bias(df_m30_raw.iloc[-120:], False)
    m15_b = _last_closed_bias(df_m15_raw.iloc[-120:], False)
    four_tf_ok = h4_b != 0 and (h4_b == h1_b == m30_b == m15_b)
    four_tf_txt = f"H4:{_lbl(h4_b)} H1:{_lbl(h1_b)} M30:{_lbl(m30_b)} M15:{_lbl(m15_b)}"

    op5, hi5, lo5, cl5 = d5["open"].values, d5["high"].values, d5["low"].values, d5["close"].values
    e20s = d5["e20"].values
    i_last = len(d5) - 2
    ms5_live, ph5_live, pl5_live = _compute_strict_bos_ms(hi5[: i_last + 1], lo5[: i_last + 1], cl5[: i_last + 1], k=4)
    ms5_now = int(ms5_live[-1]) if len(ms5_live) else 0

    # Base M5 8-bar (prev for trigger, now for ABA-ABA)
    bh_prev = float(np.max(hi5[i_last - 8 : i_last]))
    bl_prev = float(np.min(lo5[i_last - 8 : i_last]))
    bh_now = float(np.max(hi5[i_last - 7 : i_last + 1]))
    bl_now = float(np.min(lo5[i_last - 7 : i_last + 1]))

    # Causal multi-TF SNR levels (M5 confluence anchored to highest TF: H4 > H1 > M30 > M15)
    a15_live = float(_atr14(df_m15_raw.iloc[-120:]).iloc[-2]) if len(df_m15_raw) >= 2 else max(a5 * 1.6, 0.5)
    mtf_pivs_live = _build_mtf_pivs(
        d5,
        df_m15_raw.iloc[-180:],
        df_m30_raw.iloc[-180:],
        df_h1_raw.iloc[-180:],
        df_h4_raw.iloc[-120:],
    )
    s_live_rk: dict[int, list[float]] = {rk: [] for rk in (1, 2, 3, 4, 5)}
    r_live_rk: dict[int, list[float]] = {rk: [] for rk in (1, 2, 3, 4, 5)}
    m5_cut_live = ts - pd.Timedelta(days=3)
    htf_cut_live = ts - pd.Timedelta(days=10)
    for pt, kd, lv, rk in mtf_pivs_live:
        if pt > ts:
            continue
        if (rk == 1 and pt < m5_cut_live) or (rk >= 2 and pt < htf_cut_live):
            continue
        (s_live_rk if kd == 1 else r_live_rk)[rk].append(lv)
    for rk in (1, 2, 3, 4, 5):
        s_live_rk[rk] = s_live_rk[rk][-20:]
        r_live_rk[rk] = r_live_rk[rk][-20:]

    out: dict[str, dict[str, Any]] = {}

    # --- N1: Base Break (M5) + #10 Strict M5 BOS body-close ---
    n1_trig = None
    n1_aba = None
    n1_detail = ""
    if not four_tf_ok:
        n1_detail = f"Menunggu 4-TF searah ({four_tf_txt})"
    elif sp > max_spread:
        n1_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    elif ms5_now != h4_b:
        n1_detail = f"Menunggu BOS M5 body-close searah {_lbl(h4_b)} (MS M5: {_lbl(ms5_now)})"
    else:
        d_dir = h4_b
        span_prev = bh_prev - bl_prev
        if 0.8 * a5 <= span_prev <= 3.2 * a5 and br5 >= 0.60 and 0.7 * a5 <= rng5 <= 2.4 * a5:
            if (d_dir == 1 and float(r5["close"]) > bh_prev and float(r5["close"]) > float(r5["open"]) and e20_5 > e50_5) or (
                d_dir == -1 and float(r5["close"]) < bl_prev and float(r5["close"]) < float(r5["open"]) and e20_5 < e50_5
            ):
                sl_p = (bl_prev - 0.20 * a5 - sp) if d_dir == 1 else (bh_prev + 0.20 * a5 + sp)
                risk = d_dir * (price - sl_p)
                if risk >= 2.0 and risk <= min(5.0 * a5, sl_caps["N1"]) and (sp + slippage) / risk <= max_cost_r:
                    n1_trig = {
                        "setup": "N1", "dir": d_dir, "entry": price, "sl": sl_p,
                        "tp2": price + d_dir * tp_rr * risk,
                        "entry_reason": f"Break Base M5 {bl_prev:.2f}–{bh_prev:.2f} searah 4-TF & BOS body-close {_lbl(d_dir)}, body {br5*100:.0f}%, biaya ≤5%.",
                        "invalidation": f"SL di luar base {sl_p:.2f} • Lock otomatis +0.15R di +0.60R • Tutup otomatis.",
                    }
                    n1_detail = f"TERPICU {'BUY' if d_dir==1 else 'SELL'} break base M5 {bl_prev:.2f}–{bh_prev:.2f}"
        if n1_trig is None:
            span_now = bh_now - bl_now
            trig_lvl = bh_now if d_dir == 1 else bl_now
            inv_lvl = bl_now if d_dir == 1 else bh_now
            if 0.8 * a5 <= span_now <= 3.2 * a5:
                n1_detail = f"ABA-ABA {'BUY' if d_dir==1 else 'SELL'} M5 {'>' if d_dir==1 else '<'} {trig_lvl:.2f} (4-TF & BOS {_lbl(d_dir)})"
                n1_aba = {
                    "setup": "N1", "name": M5_SETUP_NAMES["N1"],
                    "direction": "BUY" if d_dir == 1 else "SELL",
                    "zone": f"Base M5 {bl_now:.2f}–{bh_now:.2f}",
                    "reason": f"Tren 4-TF & BOS body-close M5 seragam {_lbl(d_dir)}; menunggu breakout base dengan biaya ≤ 5%.",
                    "trigger": f"Entry saat M5 close {'>' if d_dir==1 else '<'} {trig_lvl:.2f} (body ≥ 60%, SL ≤ ${sl_caps['N1']:.0f}, TP 1:3.0).",
                    "invalidation": f"BATAL jika M5 close menembus keluar ({'<' if d_dir==1 else '>'} {inv_lvl:.2f}) atau 4-TF pecah.",
                }
            else:
                n1_detail = f"Menunggu base M5 rapi ({span_now:.2f}$, ideal {0.8*a5:.2f}–{3.2*a5:.2f}$)"
    out["N1"] = {"triggered": n1_trig, "aba": n1_aba, "detail": n1_detail}

    # --- N2: Pola N Pullback (M5) — #8: BOS body-close, break 6-candle, body >= 55%, SL <= $12 ---
    n2_trig = None
    n2_aba = None
    n2_detail = ""
    if not four_tf_ok:
        n2_detail = f"Menunggu 4-TF searah ({four_tf_txt})"
    elif sp > max_spread:
        n2_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    elif ms5_now != h4_b:
        n2_detail = f"Menunggu BOS M5 body-close searah {_lbl(h4_b)} (MS M5: {_lbl(ms5_now)})"
    else:
        d_dir = h4_b
        ema_ok = (e20_5 > e50_5) if d_dir == 1 else (e20_5 < e50_5)
        dipped = (
            any(lo5[k] <= e20s[k] + 0.15 * a5 for k in range(i_last - 4, i_last))
            if d_dir == 1
            else any(hi5[k] >= e20s[k] - 0.15 * a5 for k in range(i_last - 4, i_last))
        )
        m_hi = float(np.max(hi5[i_last - 6 : i_last]))
        m_lo = float(np.min(lo5[i_last - 6 : i_last]))
        broke = (float(r5["close"]) > m_hi and float(r5["close"]) > float(r5["open"])) if d_dir == 1 else (
            float(r5["close"]) < m_lo and float(r5["close"]) < float(r5["open"])
        )
        if ema_ok and dipped and broke and br5 >= 0.55 and rng5 >= 0.55 * a5:
            sl_p = (float(np.min(lo5[i_last - 4 : i_last + 1])) - 0.30 * a5 - sp) if d_dir == 1 else (
                float(np.max(hi5[i_last - 4 : i_last + 1])) + 0.30 * a5 + sp
            )
            risk = d_dir * (price - sl_p)
            if risk >= 2.0 and risk <= min(5.0 * a5, sl_caps["N2"]) and (sp + slippage) / risk <= max_cost_r:
                n2_trig = {
                    "setup": "N2", "dir": d_dir, "entry": price, "sl": sl_p,
                    "tp2": price + d_dir * tp_rr * risk,
                    "entry_reason": f"Pola N pullback EMA20 & break 6-candle ({m_hi:.2f}/{m_lo:.2f}) searah 4-TF & BOS body-close {_lbl(d_dir)}.",
                    "invalidation": f"SL di luar swing pullback {sl_p:.2f} • Lock otomatis +0.15R di +0.60R • Tutup otomatis.",
                }
                n2_detail = f"TERPICU {'BUY' if d_dir==1 else 'SELL'} Pola N pullback M5"
        if n2_trig is None:
            trig_lvl = float(np.max(hi5[i_last - 5 : i_last + 1])) if d_dir == 1 else float(np.min(lo5[i_last - 5 : i_last + 1]))
            if ema_ok:
                n2_detail = f"ABA-ABA {'BUY' if d_dir==1 else 'SELL'} Pola N @ EMA20 {e20_5:.2f} → break 6-candle {trig_lvl:.2f}"
                n2_aba = {
                    "setup": "N2", "name": M5_SETUP_NAMES["N2"],
                    "direction": "BUY" if d_dir == 1 else "SELL",
                    "zone": f"EMA20 M5 ~{e20_5:.2f} → break {trig_lvl:.2f}",
                    "reason": f"Tren 4-TF & BOS M5 {_lbl(d_dir)} aktif; menunggu pullback tipis ke EMA20 lalu break 6-candle (Pola N).",
                    "trigger": f"Entry saat M5 close {'>' if d_dir==1 else '<'} {trig_lvl:.2f} setelah menyentuh EMA20 (BOS body-close, body ≥ 55%, biaya ≤ 5%, SL ≤ $12).",
                    "invalidation": "BATAL jika EMA20/50 M5 berbalik silang, BOS M5 patah, atau 4-TF pecah.",
                }
            else:
                n2_detail = f"EMA20/50 M5 belum searah 4-TF {_lbl(d_dir)}"
    out["N2"] = {"triggered": n2_trig, "aba": n2_aba, "detail": n2_detail}

    # --- N3: SNR Multi-TF Anchor (M5 + M15/M30/H1/H4 confluence, anchored to highest TF price) ---
    n3_trig = None
    n3_aba = None
    n3_detail = ""
    if not four_tf_ok:
        n3_detail = f"Menunggu 4-TF searah ({four_tf_txt})"
    elif sp > max_spread:
        n3_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    else:
        d_dir = h4_b
        tol = max(0.8 * a5, 1.5)
        conf_r = max(1.2 * a15_live, 2.5)
        rk_map = s_live_rk if d_dir == 1 else r_live_rk
        m5_lvls = rk_map[1]
        brk_prev2 = (float(r5["close"]) > float(r5["open"]) and float(r5["close"]) > max(hi5[i_last - 1], hi5[i_last - 2])) if d_dir == 1 else (
            float(r5["close"]) < float(r5["open"]) and float(r5["close"]) < min(lo5[i_last - 1], lo5[i_last - 2])
        )
        anchor_rk = None
        anchor_lv = None
        if br5 >= 0.55 and brk_prev2:
            for rk in (5, 4, 3, 2):
                for lv in reversed(rk_map[rk]):
                    touched = (d_dir == 1 and lv - tol <= float(r5["low"]) <= lv + tol and float(r5["close"]) > lv) or (
                        d_dir == -1 and lv - tol <= float(r5["high"]) <= lv + tol and float(r5["close"]) < lv
                    )
                    if touched:
                        anchor_rk, anchor_lv = rk, lv
                        break
                if anchor_lv is not None:
                    break
        if anchor_lv is not None and anchor_rk is not None and any(abs(ml - anchor_lv) <= conf_r for ml in m5_lvls):
            tf_lbl = TF_RANK_NAMES[anchor_rk]
            sl_p = (min(float(r5["low"]), anchor_lv) - 0.35 * a5 - sp) if d_dir == 1 else (max(float(r5["high"]), anchor_lv) + 0.35 * a5 + sp)
            risk_raw = d_dir * (price - sl_p)
            if risk_raw >= 2.0 and risk_raw <= min(5.0 * a5, sl_caps["N3"]) and (sp + slippage) / risk_raw <= max_cost_r:
                n3_trig = {
                    "setup": "N3", "dir": d_dir, "entry": price, "sl": sl_p,
                    "tp2": price + d_dir * tp_rr * risk_raw,
                    "entry_reason": f"Pantulan {'Support' if d_dir==1 else 'Resistance'} kuat {tf_lbl} {anchor_lv:.2f} (konfluensi M5, ikut harga {tf_lbl}) searah 4-TF, break 2-candle.",
                    "invalidation": f"SL di luar zona {tf_lbl} {sl_p:.2f} • Lock otomatis +0.15R di +0.60R • Tutup otomatis.",
                }
                n3_detail = f"TERPICU {'BUY' if d_dir==1 else 'SELL'} SNR kuat {tf_lbl} {anchor_lv:.2f} (M5+{tf_lbl})"
        if n3_trig is None:
            # Find nearest confluent HTF zone (anchored to highest TF) ahead of/around current price
            cand_zones: list[tuple[int, float]] = []
            for rk in (5, 4, 3, 2):
                for lv in rk_map[rk]:
                    if not any(abs(ml - lv) <= conf_r for ml in m5_lvls):
                        continue
                    if (d_dir == 1 and lv <= price + tol) or (d_dir == -1 and lv >= price - tol):
                        cand_zones.append((rk, lv))
            if cand_zones:
                # Pick closest to price; break ties in favor of higher TF rank
                best_rk, best_lv = min(cand_zones, key=lambda x: (abs(price - x[1]), -x[0]))
                tf_lbl = TF_RANK_NAMES[best_rk]
                n3_detail = f"ABA-ABA {'BUY' if d_dir==1 else 'SELL'} SNR {tf_lbl} @{best_lv:.2f} (M5+{tf_lbl}, ikut harga {tf_lbl})"
                n3_aba = {
                    "setup": "N3", "name": M5_SETUP_NAMES["N3"],
                    "direction": "BUY" if d_dir == 1 else "SELL",
                    "zone": f"{'Support' if d_dir==1 else 'Resistance'} {tf_lbl} {best_lv:.2f} (±${tol:.2f} • M5+{tf_lbl})",
                    "reason": f"Zona kuat hasil irisan M5 & {tf_lbl}; harga entry diikutkan ke {tf_lbl} ({best_lv:.2f}) searah 4-TF {_lbl(d_dir)}.",
                    "trigger": f"Entry saat M5 menyentuh zona {tf_lbl} & close memantul tembus 2 candle sebelumnya (body ≥ 55%, biaya ≤ 5%).",
                    "invalidation": f"BATAL jika M5 close menembus keluar zona {tf_lbl} atau tren 4-TF berubah.",
                }
            else:
                n3_detail = f"Menunggu zona konfluensi M5 + M15/M30/H1/H4 searah 4-TF {_lbl(d_dir)}"
    out["N3"] = {"triggered": n3_trig, "aba": n3_aba, "detail": n3_detail}

    # --- N4: Sweep + MSS + Retest (M5, H1 strict + M15 aligned) ---
    n4_trig = None
    n4_aba = None
    n4_detail = ""
    if h1_s == 0 or h1_s != m15_b:
        n4_detail = f"Menunggu H1 strict & M15 searah (H1:{_lbl(h1_s)} M15:{_lbl(m15_b)})"
    elif sp > max_spread:
        n4_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    else:
        d_dir = h1_s
        liq_h = float(df_m15_raw["high"].iloc[-13:-1].max())
        liq_l = float(df_m15_raw["low"].iloc[-13:-1].min())
        # Scan recent 22 closed M5 bars for Sweep -> MSS -> Retest state machine
        sw_st: dict[str, Any] | None = None
        rt_st: dict[str, Any] | None = None
        start_scan = max(12, i_last - 22)
        for k in range(start_scan, i_last + 1):
            if d_dir == 1 and lo5[k] < liq_l and cl5[k] > liq_l:
                sw_st = {"ext": float(lo5[k]), "mss": float(np.max(hi5[k - 6 : k])), "exp": k + 10}
            elif d_dir == -1 and hi5[k] > liq_h and cl5[k] < liq_h:
                sw_st = {"ext": float(hi5[k]), "mss": float(np.min(lo5[k - 6 : k])), "exp": k + 10}
            if sw_st is not None:
                if k > sw_st["exp"]:
                    sw_st = None
                else:
                    if d_dir == 1 and lo5[k] < sw_st["ext"]:
                        sw_st["ext"] = float(lo5[k])
                    elif d_dir == -1 and hi5[k] > sw_st["ext"]:
                        sw_st["ext"] = float(hi5[k])
                    broke = (d_dir == 1 and cl5[k] > sw_st["mss"] and cl5[k] > op5[k]) or (
                        d_dir == -1 and cl5[k] < sw_st["mss"] and cl5[k] < op5[k]
                    )
                    if broke:
                        rt_st = {"ext": sw_st["ext"], "zone": sw_st["mss"], "exp": k + 12}
                        sw_st = None
            if rt_st is not None:
                if k > rt_st["exp"]:
                    rt_st = None
                elif (d_dir == 1 and cl5[k] < rt_st["ext"]) or (d_dir == -1 and cl5[k] > rt_st["ext"]):
                    rt_st = None
                elif k == i_last:
                    retested = (
                        d_dir == 1 and lo5[k] <= rt_st["zone"] + 0.25 * a5 and cl5[k] > rt_st["zone"] and cl5[k] > op5[k]
                    ) or (
                        d_dir == -1 and hi5[k] >= rt_st["zone"] - 0.25 * a5 and cl5[k] < rt_st["zone"] and cl5[k] < op5[k]
                    )
                    if retested:
                        sl_p = (rt_st["ext"] - 0.15 * a5 - sp) if d_dir == 1 else (rt_st["ext"] + 0.15 * a5 + sp)
                        risk = d_dir * (price - sl_p)
                        if risk > 0 and risk <= sl_caps["N4"] and (sp + slippage) / risk <= max_cost_r:
                            n4_trig = {
                                "setup": "N4", "dir": d_dir, "entry": price, "sl": sl_p,
                                "tp2": price + d_dir * tp_rr * risk,
                                "entry_reason": f"Sweep {'PDL/Swing' if d_dir==1 else 'PDH/Swing'} + MSS + retest {rt_st['zone']:.2f} searah H1/M15.",
                                "invalidation": f"SL di luar ekor sweep {sl_p:.2f} • Lock otomatis +0.15R di +0.60R • Tutup otomatis.",
                            }
                            n4_detail = f"TERPICU {'BUY' if d_dir==1 else 'SELL'} Sweep+MSS retest {rt_st['zone']:.2f}"
        if n4_trig is None:
            liq_ref = liq_l if d_dir == 1 else liq_h
            if rt_st is not None:
                n4_detail = f"ABA-ABA Retest MSS {rt_st['zone']:.2f} ({'BUY' if d_dir==1 else 'SELL'}, batal tembus {rt_st['ext']:.2f})"
                n4_aba = {
                    "setup": "N4", "name": M5_SETUP_NAMES["N4"],
                    "direction": "BUY" if d_dir == 1 else "SELL",
                    "zone": f"Retest MSS {rt_st['zone']:.2f} (ekor sweep {rt_st['ext']:.2f})",
                    "reason": "Liquidity sweep & MSS sudah terbentuk searah H1/M15; menunggu retest & candle konfirmasi.",
                    "trigger": f"Entry saat M5 retest {rt_st['zone']:.2f} & close {'BUY' if d_dir==1 else 'SELL'} (biaya ≤ 5%).",
                    "invalidation": f"BATAL jika M5 close menembus ekor sweep {rt_st['ext']:.2f}.",
                }
            else:
                n4_detail = f"Menunggu sweep {'Low' if d_dir==1 else 'High'} M15 {liq_ref:.2f} (H1/M15 {_lbl(d_dir)})"
    out["N4"] = {"triggered": n4_trig, "aba": n4_aba, "detail": n4_detail}

    # --- N5: Base Kecil + SNR (M5 4-bar base <= $8 touching M30/H1/H4 S/R ±$1.50, SL <= $12, 4-TF) ---
    n5_trig = None
    n5_aba = None
    n5_detail = ""
    bh4_prev = float(np.max(hi5[i_last - 4 : i_last]))
    bl4_prev = float(np.min(lo5[i_last - 4 : i_last]))
    bh4_now = float(np.max(hi5[i_last - 3 : i_last + 1]))
    bl4_now = float(np.min(lo5[i_last - 3 : i_last + 1]))
    htf_all_live = [
        (lv, rk)
        for rk in (5, 4, 3)
        for lv in (s_live_rk[rk] + r_live_rk[rk])
    ]
    if not four_tf_ok:
        n5_detail = f"Menunggu 4-TF searah ({four_tf_txt})"
    elif sp > max_spread:
        n5_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    else:
        d_dir = h4_b
        ema_ok = (e20_5 > e50_5) if d_dir == 1 else (e20_5 < e50_5)
        span4_prev = bh4_prev - bl4_prev
        hit_prev = next(((lv, rk) for lv, rk in htf_all_live if bl4_prev - 1.5 <= lv <= bh4_prev + 1.5), None)
        if ema_ok and 0.3 <= span4_prev <= 8.0 and hit_prev is not None and br5 >= 0.55:
            broke = (float(r5["close"]) > bh4_prev and float(r5["close"]) > float(r5["open"])) if d_dir == 1 else (
                float(r5["close"]) < bl4_prev and float(r5["close"]) < float(r5["open"])
            )
            if broke:
                sl_p = (bl4_prev - 0.15 * a5 - sp) if d_dir == 1 else (bh4_prev + 0.15 * a5 + sp)
                risk_raw = d_dir * (price - sl_p)
                if risk_raw >= 2.0 and risk_raw <= sl_caps["N5"] and (sp + slippage) / risk_raw <= max_cost_r:
                    tf_n = TF_RANK_NAMES[hit_prev[1]]
                    n5_trig = {
                        "setup": "N5", "dir": d_dir, "entry": price, "sl": sl_p,
                        "tp2": price + d_dir * tp_rr * risk_raw,
                        "entry_reason": f"Base kecil M5 {bl4_prev:.2f}–{bh4_prev:.2f} (${span4_prev:.2f}) di S/R {tf_n} {hit_prev[0]:.2f}, searah 4-TF {_lbl(d_dir)}, SL ${risk_raw:.2f}.",
                        "invalidation": f"SL tipis di luar base {sl_p:.2f} (maks ${sl_caps['N5']:.0f}) • Lock +0.15R di +0.60R • Tutup otomatis.",
                    }
                    n5_detail = f"TERPICU {'BUY' if d_dir==1 else 'SELL'} base kecil di S/R {tf_n} {hit_prev[0]:.2f}"
        if n5_trig is None:
            span4_now = bh4_now - bl4_now
            hit_now = next(((lv, rk) for lv, rk in htf_all_live if bl4_now - 1.5 <= lv <= bh4_now + 1.5), None)
            if ema_ok and 0.3 <= span4_now <= 8.0 and hit_now is not None:
                tf_n = TF_RANK_NAMES[hit_now[1]]
                trig_lvl = bh4_now if d_dir == 1 else bl4_now
                inv_lvl = bl4_now if d_dir == 1 else bh4_now
                n5_detail = f"ABA-ABA {'BUY' if d_dir==1 else 'SELL'} Base kecil {bl4_now:.2f}–{bh4_now:.2f} @ {tf_n} {hit_now[0]:.2f}"
                n5_aba = {
                    "setup": "N5", "name": M5_SETUP_NAMES["N5"],
                    "direction": "BUY" if d_dir == 1 else "SELL",
                    "zone": f"Base M5 {bl4_now:.2f}–{bh4_now:.2f} (${span4_now:.2f}) • S/R {tf_n} {hit_now[0]:.2f}",
                    "reason": f"Base kecil 4-candle tepat di S/R {tf_n} {hit_now[0]:.2f} searah 4-TF {_lbl(d_dir)} (SL maks ${sl_caps['N5']:.0f}).",
                    "trigger": f"Entry saat M5 close {'>' if d_dir==1 else '<'} {trig_lvl:.2f} (body ≥ 55%, SL ≤ ${sl_caps['N5']:.0f}, biaya ≤ 5%).",
                    "invalidation": f"BATAL jika M5 close tembus keluar ({'<' if d_dir==1 else '>'} {inv_lvl:.2f}) atau 4-TF pecah.",
                }
            else:
                n5_detail = f"Menunggu base kecil 4-candle (≤$8) nempel S/R M30/H1/H4 (4-TF {_lbl(d_dir)})"
    out["N5"] = {"triggered": n5_trig, "aba": n5_aba, "detail": n5_detail}

    # --- N6: BOS/CHoCH + Order Block Retest (M5, 4-TF, SL <= $12) ---
    n6_trig = None
    n6_aba = None
    n6_detail = ""
    if not four_tf_ok:
        n6_detail = f"Menunggu 4-TF searah ({four_tf_txt})"
    elif sp > max_spread:
        n6_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    else:
        d_dir = h4_b
        sh_live = sl_live = np.nan
        obs_live: list[tuple[int, float, float, int]] = []
        for k in range(30, i_last + 1):
            if not np.isnan(ph5_live[k]):
                sh_live = float(ph5_live[k])
            if not np.isnan(pl5_live[k]):
                sl_live = float(pl5_live[k])
            ev = 0
            if not np.isnan(sh_live) and cl5[k] > sh_live and cl5[k - 1] <= sh_live:
                ev = 1
                sh_live = np.nan
            elif not np.isnan(sl_live) and cl5[k] < sl_live and cl5[k - 1] >= sl_live:
                ev = -1
                sl_live = np.nan
            if ev != 0:
                for q in range(k - 1, max(1, k - 10), -1):
                    if (ev == 1 and cl5[q] < op5[q]) or (ev == -1 and cl5[q] > op5[q]):
                        tb, bb = float(hi5[q]), float(lo5[q])
                        if 0.3 <= (tb - bb) <= 8.0:
                            obs_live.append((ev, tb, bb, k + 20))
                        break
            kept_l: list[tuple[int, float, float, int]] = []
            for od, tb, bb, ex in obs_live:
                if k > ex or (od == 1 and cl5[k] < bb) or (od == -1 and cl5[k] > tb):
                    continue
                if k == i_last and od == d_dir and n6_trig is None:
                    touched = (od == 1 and lo5[k] <= tb and cl5[k] > bb and cl5[k] > op5[k]) or (
                        od == -1 and hi5[k] >= bb and cl5[k] < tb and cl5[k] < op5[k]
                    )
                    if touched:
                        sl_p = (bb - 0.20 * a5 - sp) if od == 1 else (tb + 0.20 * a5 + sp)
                        risk_raw = od * (price - sl_p)
                        if 2.0 <= risk_raw <= sl_caps["N6"] and (sp + slippage) / risk_raw <= max_cost_r:
                            n6_trig = {
                                "setup": "N6", "dir": od, "entry": price, "sl": sl_p,
                                "tp2": price + od * tp_rr * risk_raw,
                                "entry_reason": f"Retest Order Block {bb:.2f}–{tb:.2f} pasca BOS/CHoCH body-close searah 4-TF {_lbl(od)}.",
                                "invalidation": f"SL di luar OB {sl_p:.2f} (maks ${sl_caps['N6']:.0f}) • Lock +0.15R di +0.60R • Tutup otomatis.",
                            }
                            n6_detail = f"TERPICU {'BUY' if od==1 else 'SELL'} OB {bb:.2f}–{tb:.2f}"
                            continue
                kept_l.append((od, tb, bb, ex))
            obs_live = kept_l[-6:]
        if n6_trig is None:
            valid_ob = [o for o in obs_live if o[0] == d_dir]
            if valid_ob:
                od, tb, bb, _ = valid_ob[-1]
                n6_detail = f"ABA-ABA {'BUY' if od==1 else 'SELL'} Order Block {bb:.2f}–{tb:.2f} (4-TF {_lbl(od)})"
                n6_aba = {
                    "setup": "N6", "name": M5_SETUP_NAMES["N6"],
                    "direction": "BUY" if od == 1 else "SELL",
                    "zone": f"Order Block M5 {bb:.2f}–{tb:.2f}",
                    "reason": f"BOS/CHoCH body-close sudah valid searah 4-TF {_lbl(od)}; menunggu retest Order Block.",
                    "trigger": f"Entry saat M5 menyentuh OB & close konfirmasi {'BUY' if od==1 else 'SELL'} (SL ≤ ${sl_caps['N6']:.0f}, biaya ≤ 5%).",
                    "invalidation": f"BATAL jika M5 close menembus penuh {'<' if od==1 else '>'} {bb if od==1 else tb:.2f}.",
                }
            else:
                n6_detail = f"Menunggu BOS/CHoCH body-close & Order Block searah 4-TF {_lbl(d_dir)}"
    out["N6"] = {"triggered": n6_trig, "aba": n6_aba, "detail": n6_detail}

    # --- N7: Double Bottom/Top + Liquidity Grab + Breaker Retest (M5, 4-TF, SL <= $15) ---
    n7_trig = None
    n7_aba = None
    n7_detail = ""
    if not four_tf_ok:
        n7_detail = f"Menunggu 4-TF searah ({four_tf_txt})"
    elif sp > max_spread:
        n7_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    else:
        d_dir = h4_b
        lo_list: list[tuple[int, float]] = []
        hi_list: list[tuple[int, float]] = []
        sw7: tuple[int, float, float, int] | None = None
        rt7: tuple[int, float, float, int] | None = None
        for k in range(30, i_last + 1):
            if not np.isnan(pl5_live[k]):
                lo_list = (lo_list + [(k, float(pl5_live[k]))])[-10:]
            if not np.isnan(ph5_live[k]):
                hi_list = (hi_list + [(k, float(ph5_live[k]))])[-10:]
            if d_dir == 1 and len(lo_list) >= 2:
                l1i, l1p = lo_list[-2]
                l2i, l2p = lo_list[-1]
                if 5 <= (l2i - l1i) <= 45 and abs(l2p - l1p) <= max(0.8 * a5, 1.5) and lo5[k] < min(l1p, l2p) and cl5[k] > min(l1p, l2p):
                    sw7 = (1, float(lo5[k]), float(np.max(hi5[l1i : k + 1])), k + 14)
            elif d_dir == -1 and len(hi_list) >= 2:
                h1i, h1p = hi_list[-2]
                h2i, h2p = hi_list[-1]
                if 5 <= (h2i - h1i) <= 45 and abs(h2p - h1p) <= max(0.8 * a5, 1.5) and hi5[k] > max(h1p, h2p) and cl5[k] < max(h1p, h2p):
                    sw7 = (-1, float(hi5[k]), float(np.min(lo5[h1i : k + 1])), k + 14)
            if sw7 is not None:
                sd7, ext7, brk7, exp7 = sw7
                if k > exp7:
                    sw7 = None
                else:
                    if sd7 == 1 and lo5[k] < ext7:
                        ext7 = float(lo5[k])
                    elif sd7 == -1 and hi5[k] > ext7:
                        ext7 = float(hi5[k])
                    sw7 = (sd7, ext7, brk7, exp7)
                    if (sd7 == 1 and cl5[k] > brk7) or (sd7 == -1 and cl5[k] < brk7):
                        rt7 = (sd7, ext7, brk7, k + 18)
                        sw7 = None
            if rt7 is not None:
                rd7, ext7, brk7, exp7 = rt7
                if k > exp7 or (rd7 == 1 and cl5[k] < ext7) or (rd7 == -1 and cl5[k] > ext7):
                    rt7 = None
                elif k == i_last:
                    retested = (
                        rd7 == 1 and lo5[k] <= brk7 + 0.35 * a5 and cl5[k] > brk7 and cl5[k] > op5[k]
                    ) or (
                        rd7 == -1 and hi5[k] >= brk7 - 0.35 * a5 and cl5[k] < brk7 and cl5[k] < op5[k]
                    )
                    if retested:
                        sl_p = (ext7 - 0.20 * a5 - sp) if rd7 == 1 else (ext7 + 0.20 * a5 + sp)
                        risk_raw = rd7 * (price - sl_p)
                        if 2.0 <= risk_raw <= sl_caps["N7"] and (sp + slippage) / risk_raw <= max_cost_r:
                            n7_trig = {
                                "setup": "N7", "dir": rd7, "entry": price, "sl": sl_p,
                                "tp2": price + rd7 * tp_rr * risk_raw,
                                "entry_reason": f"{'Double Bottom' if rd7==1 else 'Double Top'} + liquidity grab + retest breaker {brk7:.2f} searah 4-TF {_lbl(rd7)}.",
                                "invalidation": f"SL di luar ekor grab {sl_p:.2f} (maks ${sl_caps['N7']:.0f}) • Lock +0.15R di +0.60R • Tutup otomatis.",
                            }
                            n7_detail = f"TERPICU {'BUY' if rd7==1 else 'SELL'} Breaker {brk7:.2f}"
                            rt7 = None
        if n7_trig is None:
            if rt7 is not None:
                rd7, ext7, brk7, _ = rt7
                n7_detail = f"ABA-ABA Retest Breaker {brk7:.2f} ({'BUY' if rd7==1 else 'SELL'}, batal tembus {ext7:.2f})"
                n7_aba = {
                    "setup": "N7", "name": M5_SETUP_NAMES["N7"],
                    "direction": "BUY" if rd7 == 1 else "SELL",
                    "zone": f"Breaker Block {brk7:.2f} (ekor grab {ext7:.2f})",
                    "reason": f"{'Double Bottom' if rd7==1 else 'Double Top'} + liquidity grab & breakout sudah valid searah 4-TF {_lbl(rd7)}.",
                    "trigger": f"Entry saat M5 retest {brk7:.2f} & close konfirmasi {'BUY' if rd7==1 else 'SELL'} (SL ≤ ${sl_caps['N7']:.0f}).",
                    "invalidation": f"BATAL jika M5 close menembus ekor liquidity grab {ext7:.2f}.",
                }
            else:
                n7_detail = f"Menunggu {'Double Bottom' if d_dir==1 else 'Double Top'} + grab + breakout searah 4-TF {_lbl(d_dir)}"
    out["N7"] = {"triggered": n7_trig, "aba": n7_aba, "detail": n7_detail}

    # --- N8: M5 Trendline 3-Touch Break (H4 aligned, body >= 55%, SL swing <= $15) ---
    n8_trig = None
    n8_aba = None
    n8_detail = ""
    if h4_b == 0:
        n8_detail = f"Menunggu tren H4 jelas ({four_tf_txt})"
    elif sp > max_spread:
        n8_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    else:
        atr5_arr = d5["atr"].values
        ph_tl8_l, pl_tl8_l = _causal_pivots_arr(hi5[: i_last + 1], lo5[: i_last + 1], k=5)
        tl8_sh_l: list[tuple[int, float]] = []
        tl8_sl_l: list[tuple[int, float]] = []
        tl8_dn_l: tuple[int, float, float, int, int] | None = None
        tl8_up_l: tuple[int, float, float, int, int] | None = None
        for k in range(10, i_last + 1):
            ak = float(atr5_arr[k])
            if not np.isnan(ph_tl8_l[k]):
                piv_i, piv_y = k - 5, float(ph_tl8_l[k])
                tl8_sh_l = (tl8_sh_l + [(piv_i, piv_y)])[-8:]
                for p1i, p1y in reversed(tl8_sh_l[:-1]):
                    span = piv_i - p1i
                    if 8 <= span <= 80 and piv_y < p1y - 0.3 * ak:
                        slope = (piv_y - p1y) / span
                        ms_idx = np.arange(p1i + 1, k + 1)
                        if np.all(cl5[ms_idx] <= p1y + slope * (ms_idx - p1i) + 0.15 * ak):
                            if _has_3rd_touch(p1i, p1y, slope, piv_i, hi5, True, ak, min_span=12):
                                tl8_dn_l = (p1i, p1y, slope, piv_i, k + 80)
                            break
            if not np.isnan(pl_tl8_l[k]):
                piv_i, piv_y = k - 5, float(pl_tl8_l[k])
                tl8_sl_l = (tl8_sl_l + [(piv_i, piv_y)])[-8:]
                for p1i, p1y in reversed(tl8_sl_l[:-1]):
                    span = piv_i - p1i
                    if 8 <= span <= 80 and piv_y > p1y + 0.3 * ak:
                        slope = (piv_y - p1y) / span
                        ms_idx = np.arange(p1i + 1, k + 1)
                        if np.all(cl5[ms_idx] >= p1y + slope * (ms_idx - p1i) - 0.15 * ak):
                            if _has_3rd_touch(p1i, p1y, slope, piv_i, lo5, False, ak, min_span=12):
                                tl8_up_l = (p1i, p1y, slope, piv_i, k + 80)
                            break
            for tl, is_dn in ((tl8_dn_l, True), (tl8_up_l, False)):
                if tl is None:
                    continue
                p1i, p1y, slope, p2i, exp_i = tl
                clear = k > exp_i
                if not clear and k >= 1:
                    lv = p1y + slope * (k - p1i)
                    lvp = p1y + slope * (k - 1 - p1i)
                    hu = is_dn and cl5[k] > lv and cl5[k - 1] <= lvp and cl5[k] > op5[k]
                    hd = (not is_dn) and cl5[k] < lv and cl5[k - 1] >= lvp and cl5[k] < op5[k]
                    if hu or hd:
                        dd = 1 if hu else -1
                        if k == i_last and br5 >= 0.55 and dd == h4_b and n8_trig is None:
                            sl_p = (
                                float(np.min(lo5[max(p2i, k - 16) : k + 1])) - 0.20 * a5 - sp
                                if dd == 1
                                else float(np.max(hi5[max(p2i, k - 16) : k + 1])) + 0.20 * a5 + sp
                            )
                            risk_raw = dd * (price - sl_p)
                            if 2.0 <= risk_raw <= sl_caps["N8"] and (sp + slippage) / risk_raw <= max_cost_r:
                                n8_trig = {
                                    "setup": "N8", "dir": dd, "entry": price, "sl": sl_p,
                                    "tp2": price + dd * tp_rr * risk_raw,
                                    "entry_reason": f"Break Trendline M5 3-Touch ~{lv:.2f} searah H4 {_lbl(dd)}, body {br5*100:.0f}%, SL swing ${risk_raw:.2f}.",
                                    "invalidation": f"SL di luar swing {sl_p:.2f} (maks ${sl_caps['N8']:.0f}) • Lock +0.15R di +0.60R • Tutup otomatis.",
                                }
                                n8_detail = f"TERPICU {'BUY' if dd==1 else 'SELL'} break TL M5 ~{lv:.2f} (H4 {_lbl(dd)})"
                        clear = True
                if clear:
                    if is_dn:
                        tl8_dn_l = None
                    else:
                        tl8_up_l = None
        if n8_trig is None:
            active_tl8 = tl8_dn_l if h4_b == 1 else tl8_up_l
            if active_tl8 is not None:
                p1i, p1y, slope, _, _ = active_tl8
                lv_now = p1y + slope * (i_last + 1 - p1i)
                n8_detail = f"ABA-ABA {'BUY' if h4_b==1 else 'SELL'} Break TL M5 {'>' if h4_b==1 else '<'} {lv_now:.2f} (H4 {_lbl(h4_b)})"
                n8_aba = {
                    "setup": "N8", "name": M5_SETUP_NAMES["N8"],
                    "direction": "BUY" if h4_b == 1 else "SELL",
                    "zone": f"Garis Trendline M5 ~{lv_now:.2f} (min. 3 touch)",
                    "reason": f"Trendline M5 3-touch aktif; searah H4 {_lbl(h4_b)} (tidak wajib 4-TF penuh).",
                    "trigger": f"Entry saat M5 close {'>' if h4_b==1 else '<'} {lv_now:.2f} (body ≥ 55%, SL swing ≤ ${sl_caps['N8']:.0f}, biaya ≤ 5%).",
                    "invalidation": "BATAL jika garis kedaluwarsa, arah H4 berubah, atau breakout dengan body < 55%.",
                }
            else:
                n8_detail = f"Menunggu trendline 3-touch M5 baru searah H4 {_lbl(h4_b)}"
    out["N8"] = {"triggered": n8_trig, "aba": n8_aba, "detail": n8_detail}

    # --- N9: M15 Trendline 3-Touch verified clean on M5 -> M5 Break (H4 aligned, body >= 55%, SL swing <= $15) ---
    n9_trig = None
    n9_aba = None
    n9_detail = ""
    if h4_b == 0:
        n9_detail = f"Menunggu tren H4 jelas ({four_tf_txt})"
    elif sp > max_spread:
        n9_detail = f"Spread tinggi (${sp:.2f} > ${max_spread:.2f})"
    else:
        atr5_arr = d5["atr"].values
        ts5_s = _to_unix_s(d5.index)
        ev9_l = _build_m15_tl_events(df_m15_raw.iloc[-180:], k=3, min_span_bars=8, max_span_bars=60)
        ptr9 = 0
        tl9_dn_l: tuple[int, float, float, int, int] | None = None
        tl9_up_l: tuple[int, float, float, int, int] | None = None
        for k in range(2, i_last + 1):
            now_tk = int(ts5_s[k])
            ak = float(atr5_arr[k])
            while ptr9 < len(ev9_l) and ev9_l[ptr9][0] <= now_tk:
                _, is_dn9, p1t, p1y, slope_s, p2t, _, exp_t = ev9_l[ptr9]
                ptr9 += 1
                j0 = int(np.searchsorted(ts5_s, p1t, side="left"))
                if j0 >= k:
                    continue
                lvs9 = p1y + slope_s * (ts5_s[j0:k] - p1t)
                if is_dn9 and not np.all(cl5[j0:k] <= lvs9 + 0.15 * ak):
                    continue
                if (not is_dn9) and not np.all(cl5[j0:k] >= lvs9 - 0.15 * ak):
                    continue
                if is_dn9:
                    tl9_dn_l = (p1t, p1y, slope_s, p2t, exp_t)
                else:
                    tl9_up_l = (p1t, p1y, slope_s, p2t, exp_t)
            for tl, is_dn in ((tl9_dn_l, True), (tl9_up_l, False)):
                if tl is None:
                    continue
                p1t, p1y, slope_s, p2t, exp_t = tl
                clear = now_tk > exp_t
                if not clear:
                    lv = p1y + slope_s * (now_tk - p1t)
                    lvp = p1y + slope_s * (int(ts5_s[k - 1]) - p1t)
                    hu = is_dn and cl5[k] > lv and cl5[k - 1] <= lvp and cl5[k] > op5[k]
                    hd = (not is_dn) and cl5[k] < lv and cl5[k - 1] >= lvp and cl5[k] < op5[k]
                    if hu or hd:
                        dd = 1 if hu else -1
                        if k == i_last and br5 >= 0.55 and dd == h4_b and n9_trig is None:
                            j2 = min(max(int(np.searchsorted(ts5_s, p2t, side="left")), k - 24), k)
                            sl_p = (
                                float(np.min(lo5[j2 : k + 1])) - 0.20 * a5 - sp
                                if dd == 1
                                else float(np.max(hi5[j2 : k + 1])) + 0.20 * a5 + sp
                            )
                            risk_raw = dd * (price - sl_p)
                            if 2.0 <= risk_raw <= sl_caps["N9"] and (sp + slippage) / risk_raw <= max_cost_r:
                                n9_trig = {
                                    "setup": "N9", "dir": dd, "entry": price, "sl": sl_p,
                                    "tp2": price + dd * tp_rr * risk_raw,
                                    "entry_reason": f"Break Trendline M15 (cek bersih M5) ~{lv:.2f} searah H4 {_lbl(dd)}, body {br5*100:.0f}%, SL swing ${risk_raw:.2f}.",
                                    "invalidation": f"SL di luar swing {sl_p:.2f} (maks ${sl_caps['N9']:.0f}) • Lock +0.15R di +0.60R • Tutup otomatis.",
                                }
                                n9_detail = f"TERPICU {'BUY' if dd==1 else 'SELL'} break TL M15→M5 ~{lv:.2f} (H4 {_lbl(dd)})"
                        clear = True
                if clear:
                    if is_dn:
                        tl9_dn_l = None
                    else:
                        tl9_up_l = None
        if n9_trig is None:
            active_tl9 = tl9_dn_l if h4_b == 1 else tl9_up_l
            if active_tl9 is not None:
                p1t, p1y, slope_s, _, _ = active_tl9
                lv_now = p1y + slope_s * (int(ts5_s[i_last + 1]) - p1t)
                n9_detail = f"ABA-ABA {'BUY' if h4_b==1 else 'SELL'} Break TL M15→M5 {'>' if h4_b==1 else '<'} {lv_now:.2f} (H4 {_lbl(h4_b)})"
                n9_aba = {
                    "setup": "N9", "name": M5_SETUP_NAMES["N9"],
                    "direction": "BUY" if h4_b == 1 else "SELL",
                    "zone": f"Garis Trendline M15 (cek M5) ~{lv_now:.2f}",
                    "reason": f"Trendline M15 3-touch bersih di M5 (tanpa close keluar sebelumnya), searah H4 {_lbl(h4_b)}.",
                    "trigger": f"Entry saat M5 close {'>' if h4_b==1 else '<'} {lv_now:.2f} (body ≥ 55%, SL swing ≤ ${sl_caps['N9']:.0f}, biaya ≤ 5%).",
                    "invalidation": "BATAL jika garis kedaluwarsa, arah H4 berubah, atau breakout dengan body < 55%.",
                }
            else:
                n9_detail = f"Menunggu trendline M15 3-touch bersih di M5 searah H4 {_lbl(h4_b)}"
    out["N9"] = {"triggered": n9_trig, "aba": n9_aba, "detail": n9_detail}

    return {
        "slots": out,
        "four_tf_label": four_tf_txt,
        "base_m5_high": round(bh_now, 2),
        "base_m5_low": round(bl_now, 2),
        "m5_ema20": round(e20_5, 2),
        "h1_bias_strict": _lbl(h1_s),
    }
