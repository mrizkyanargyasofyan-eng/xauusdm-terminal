"""
Scalping Multi-Setup (S1-S5) dengan Filter AI (Meta-Labeling).
Arsitektur dua fase:
  Fase 1: Aturan S1-S5 menghasilkan kandidat lengkap dengan fitur & label.
  Fase 2: Model AI memberi probabilitas TP1 tercapai sebelum SL; hanya kandidat >= p* yang diambil (jika AI terbukti naikkan expectancy).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .scalping_m5 import _atr14, compute_h4_bias_series
from .strategy import MethodCheck, TradeSignal
from .supply_demand import SDConfig, detect_h1_zones

TZ_LONDON = ZoneInfo("Europe/London")
TZ_NY = ZoneInfo("America/New_York")

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "multi_setup_ai.pkl"

FEATURE_KEYS = [
    "setup_id",
    "direction",
    "regime_id",
    "h4_aligned",
    "atr_ratio_5_h1",
    "body_ratio",
    "range_atr_m5",
    "m15_slope",
    "m15_ext",
    "h4_dist_atr",
    "sl_dist",
    "cost_r",
    "spread",
    "room_r",
    "session_id",
    "is_counter_h4",
]

SETUP_NAMES = {
    "S1": "S1: EMA Pullback",
    "S2": "S2: Range Breakout",
    "S3": "S3: Failed Breakout",
    "S4": "S4: Zone S&D Reaction",
    "S5": "S5: BB Mean Reversion",
}
SETUP_IDS = {"S1": 1.0, "S2": 2.0, "S3": 3.0, "S4": 4.0, "S5": 5.0}
REGIME_IDS = {"TREND_UP": 1.0, "TREND_DOWN": -1.0, "RANGE": 0.0, "TRANSISI": 0.5}
SESSION_IDS = {"ASIA": 0.0, "LONDON": 1.0, "MIDDAY": 2.0, "OVERLAP": 3.0, "LATE_NY": 4.0, "BLOCK": -1.0}


@dataclass
class MultiConfig:
    n_range: int = 12
    squeeze_min: float = 1.0
    squeeze_max: float = 3.0
    break_buf_atr: float = 0.10
    break_body_min_atr: float = 0.80
    break_body_ratio: float = 0.50
    break_range_max_atr: float = 2.50
    fail_window: int = 3
    zone_confirm_window: int = 6
    sl_min_atr: float = 0.80
    sl_min_usd: float = 2.30
    sl_max_usd: float = 6.00
    sl_max_asia: float = 4.00
    tp1_r: float = 1.0
    tp2_r: float = 2.0
    partial_frac: float = 0.50
    time_stop: int = 12
    time_stop_s5: int = 10
    max_spread: float = 0.25
    slippage: float = 0.10
    cost_max_r: float = 0.15
    cooldown_bars: int = 2
    max_trades_day: int = 12


MULTI_CFG = MultiConfig()


def _session_info(ts: pd.Timestamp) -> tuple[str, set[str]]:
    tl = ts.tz_convert(TZ_LONDON)
    hm = tl.hour * 60 + tl.minute
    if tl.weekday() == 4 and hm >= 18 * 60:
        return "BLOCK", set()
    if 30 <= hm < 7 * 60:
        return "ASIA", {"S5", "S4"}
    if 8 * 60 <= hm < 12 * 60:
        return "LONDON", {"S2", "S1", "S4", "S3"}
    if 12 * 60 <= hm < 13 * 60 + 30:
        return "MIDDAY", {"S1", "S5"}
    if 13 * 60 + 30 <= hm < 17 * 60:
        return "OVERLAP", {"S1", "S2", "S3", "S4"}
    if 17 * 60 <= hm < 20 * 60 + 30:
        return "LATE_NY", {"S5", "S3"}
    return "BLOCK", set()


def prepare_multi_df(
    df_m5: pd.DataFrame,
    df_m15: pd.DataFrame,
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
) -> pd.DataFrame:
    out = df_m5.copy()
    if "spread" not in out.columns:
        out["spread"] = 0.16

    cl5 = out["close"]
    out["ema20_m5"] = cl5.ewm(span=20, adjust=False).mean()
    out["ema50_m5"] = cl5.ewm(span=50, adjust=False).mean()
    out["atr_m5"] = _atr14(out).clip(lower=0.2)
    ma20 = cl5.rolling(20, min_periods=20).mean()
    sd20 = cl5.rolling(20, min_periods=20).std()
    out["bb_mid"] = ma20
    out["bb_up"] = ma20 + 2.0 * sd20
    out["bb_lo"] = ma20 - 2.0 * sd20

    # M15 regime features (causal: shift +15m)
    m = df_m15[["open", "high", "low", "close"]].copy()
    e20_15 = m["close"].ewm(span=20, adjust=False).mean()
    e50_15 = m["close"].ewm(span=50, adjust=False).mean()
    a15 = _atr14(m).clip(lower=0.2)
    slope15 = (e20_15 - e20_15.shift(6)) / a15
    ext15 = (m["close"] - e20_15) / a15
    gap15 = (e20_15 - e50_15).abs() / a15
    m15_tbl = pd.DataFrame(
        {
            "t": m.index + pd.Timedelta(minutes=15),
            "e20_15": e20_15.values,
            "e50_15": e50_15.values,
            "cl_15": m["close"].values,
            "a15": a15.values,
            "slope15": slope15.fillna(0.0).values,
            "ext15": ext15.fillna(0.0).values,
            "gap15": gap15.fillna(0.0).values,
        }
    ).sort_values("t")

    # H1 ATR & swings (causal: shift +1h)
    h1 = df_h1[["open", "high", "low", "close"]].copy()
    a_h1 = _atr14(h1).clip(lower=0.5)
    h1_sh = h1["high"].rolling(24, min_periods=5).max()
    h1_sl = h1["low"].rolling(24, min_periods=5).min()
    h1_tbl = pd.DataFrame(
        {
            "t": h1.index + pd.Timedelta(hours=1),
            "atr_h1": a_h1.values,
            "h1_sh": h1_sh.values,
            "h1_sl": h1_sl.values,
        }
    ).sort_values("t")

    # H4 bias & distance to EMA50 H4 (causal: shift +4h)
    h4_e50 = df_h4["close"].ewm(span=50, adjust=False).mean()
    h4_b = compute_h4_bias_series(df_h4)
    h4_tbl = h4_b.assign(
        t=h4_b.index,
        h4_e50=h4_e50.values,
    ).sort_values("t")

    key5 = pd.DataFrame({"t": out.index + pd.Timedelta(minutes=5)}).sort_values("t")
    for tbl in (m15_tbl, h1_tbl, h4_tbl):
        merged = pd.merge_asof(key5, tbl, on="t", direction="backward")
        for col in tbl.columns:
            if col != "t":
                out[col] = merged[col].values

    out["atr_h1"] = out["atr_h1"].ffill().fillna(4.0)
    out["h4_bias"] = out["h4_bias"].fillna(0).astype(int)
    out["slope15"] = out["slope15"].fillna(0.0)
    out["ext15"] = out["ext15"].fillna(0.0)
    out["gap15"] = out["gap15"].fillna(0.0)
    out["h4_dist_atr"] = ((out["close"] - out["h4_e50"].fillna(out["close"])) / out["atr_h1"]).fillna(0.0)

    # Regime classification per M5 bar
    h24 = out["high"].rolling(24, min_periods=1).max() - out["low"].rolling(24, min_periods=1).min()
    tr_up = (out["e20_15"] > out["e50_15"]) & (out["slope15"] >= 0.1) & (out["cl_15"] > out["e20_15"])
    tr_dn = (out["e20_15"] < out["e50_15"]) & (out["slope15"] <= -0.1) & (out["cl_15"] < out["e20_15"])
    is_rng = (out["gap15"] < 1.0) & (out["slope15"].abs() < 0.25) & (h24 <= 7.0 * out["atr_m5"])
    regime = np.where(tr_up, "TREND_UP", np.where(tr_dn, "TREND_DOWN", np.where(is_rng, "RANGE", "TRANSISI")))
    out["regime"] = regime
    return out


@dataclass
class Candidate:
    idx: int
    setup: str
    direction: int
    entry: float
    sl: float
    tp1: float
    tp2: float
    sl_dist: float
    cost_r: float
    time_stop: int
    regime: str
    session: str
    features: dict[str, float] = field(default_factory=dict)


def _simulate_partial(
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    cand: Candidate,
    spread: float,
    cfg: MultiConfig,
) -> tuple[int, float, str, int]:
    """
    Simulasi TP bertahap: 50% di TP1, geser sisa ke BE (+spread), 50% di TP2 / time stop.
    Return: (label_win_tp1, r_akhir, outcome_str, exit_idx)
    """
    d = cand.direction
    entry, sl, tp1, tp2, risk = cand.entry, cand.sl, cand.tp1, cand.tp2, cand.sl_dist
    end = min(len(hi), cand.idx + 1 + cand.time_stop)
    hit_tp1 = False
    r_realized = 0.0
    cur_sl = sl
    exit_i = min(len(hi) - 1, end - 1)

    for j in range(cand.idx + 1, end):
        # Konservatif: SL dicek lebih dulu
        if (lo[j] <= cur_sl) if d == 1 else (hi[j] >= cur_sl):
            exit_i = j
            if not hit_tp1:
                return 0, -1.0 - cand.cost_r, "LOSS", j
            # Sisa 50% keluar di BE
            r_realized += (1.0 - cfg.partial_frac) * (d * (cur_sl - entry) / risk) - cand.cost_r
            return 1, r_realized, "TP1_BE", j

        if not hit_tp1 and ((hi[j] >= tp1) if d == 1 else (lo[j] <= tp1)):
            hit_tp1 = True
            r_realized += cfg.partial_frac * (d * (tp1 - entry) / risk)
            cur_sl = entry + d * spread
            if abs(tp2 - tp1) < 1e-6:
                return 1, r_realized + (1.0 - cfg.partial_frac) * (d * (tp1 - entry) / risk) - cand.cost_r, "WIN_TP1", j

        if hit_tp1 and ((hi[j] >= tp2) if d == 1 else (lo[j] <= tp2)):
            r_realized += (1.0 - cfg.partial_frac) * (d * (tp2 - entry) / risk) - cand.cost_r
            return 1, r_realized, "WIN_TP2", j

    last = max(cand.idx + 1, end - 1)
    exit_i = min(last, len(cl) - 1)
    rem_r = d * (float(cl[exit_i]) - entry) / risk
    if hit_tp1:
        return 1, r_realized + (1.0 - cfg.partial_frac) * rem_r - cand.cost_r, "TP1_TIME", exit_i
    return 0, rem_r - cand.cost_r, "TIMEOUT", exit_i


def generate_candidates(
    df: pd.DataFrame,
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
    cfg: MultiConfig = MULTI_CFG,
    respect_session: bool = True,
) -> list[Candidate]:
    """Generate kandidat S1-S5 dari candle M5 yang sudah close (tanpa look-ahead)."""
    op = df["open"].values
    hi = df["high"].values
    lo = df["low"].values
    cl = df["close"].values
    atr = df["atr_m5"].values
    atr_h1 = df["atr_h1"].values
    e20 = df["ema20_m5"].values
    e50 = df["ema50_m5"].values
    bb_mid = df["bb_mid"].values
    bb_up = df["bb_up"].values
    bb_lo = df["bb_lo"].values
    spr = df["spread"].values
    regime = df["regime"].values
    h4_b = df["h4_bias"].values
    slope15 = df["slope15"].values
    ext15 = df["ext15"].values
    h4_dist = df["h4_dist_atr"].values
    h1_sh = df["h1_sh"].values
    h1_sl = df["h1_sl"].values

    # Pre-detect H1 zones (score >= 4)
    zones = detect_h1_zones(df_h1, df_h4, SDConfig(min_score=4))
    zones = [z for z in zones if z.score >= 4 and z.created_time >= df.index[0] - pd.Timedelta(hours=150)]
    zones.sort(key=lambda z: z.created_time)
    z_ptr = 0
    active_zones: list[Any] = []

    cands: list[Candidate] = []
    # Track failed breakout state
    pending_br: dict[str, Any] | None = None
    last_s4_zone_id = -1

    n = len(df)
    for i in range(30, n - 1):
        ts = df.index[i]
        sess, allowed = _session_info(ts)
        if respect_session and sess == "BLOCK":
            continue

        # Update H1 zones
        c_close_t = ts + pd.Timedelta(minutes=5)
        while z_ptr < len(zones) and zones[z_ptr].created_time <= c_close_t:
            active_zones.append(zones[z_ptr])
            z_ptr += 1
        if len(active_zones) > 15:
            active_zones = [
                z for z in active_zones
                if (c_close_t - z.created_time).total_seconds() / 3600.0 <= 150
                and ((z.direction == 1 and cl[i] >= z.distal) or (z.direction == -1 and cl[i] <= z.distal))
            ]

        a = float(atr[i])
        sp = float(spr[i])
        if sp > cfg.max_spread:
            continue
        reg = str(regime[i])
        sl_max_now = cfg.sl_max_asia if sess == "ASIA" else cfg.sl_max_usd
        sl_min_now = max(cfg.sl_min_atr * a, cfg.sl_min_usd)
        tl = ts.tz_convert(TZ_LONDON)
        rng_c = max(hi[i] - lo[i], 1e-6)
        body = abs(cl[i] - op[i])

        def _push(setup: str, d: int, raw_sl: float, custom_tp1: float | None = None, custom_tstop: int | None = None) -> None:
            if respect_session and setup not in allowed:
                return
            entry = float(op[i + 1]) + d * cfg.slippage
            sl_dist = abs(entry - raw_sl)
            if sl_dist > sl_max_now:
                return
            sl_dist = max(sl_dist, sl_min_now)
            cost_r = (sp + cfg.slippage) / sl_dist
            if cost_r > cfg.cost_max_r:
                return
            sl_p = entry - d * sl_dist
            tp1 = custom_tp1 if custom_tp1 is not None else (entry + d * cfg.tp1_r * sl_dist)
            if d * (tp1 - entry) < 0.8 * sl_dist:
                return
            tp2 = entry + d * cfg.tp2_r * sl_dist
            if custom_tp1 is not None and d * (tp2 - tp1) < 0.3 * sl_dist:
                tp2 = tp1

            # Room to H1 obstacle
            opp = float(h1_sh[i]) if d == 1 and not np.isnan(h1_sh[i]) else (float(h1_sl[i]) if d == -1 and not np.isnan(h1_sl[i]) else np.nan)
            room_r = (d * (opp - entry) / sl_dist) if not np.isnan(opp) else 3.0
            h4_al = 1.0 if int(h4_b[i]) == d else (0.0 if int(h4_b[i]) == 0 else -1.0)
            feats = {
                "setup_id": SETUP_IDS[setup],
                "direction": float(d),
                "regime_id": REGIME_IDS.get(reg, 0.0),
                "h4_aligned": h4_al,
                "atr_ratio_5_h1": a / max(float(atr_h1[i]), 0.5),
                "body_ratio": body / rng_c,
                "range_atr_m5": rng_c / a,
                "m15_slope": float(slope15[i]),
                "m15_ext": float(ext15[i]),
                "h4_dist_atr": float(h4_dist[i]),
                "sl_dist": sl_dist,
                "cost_r": cost_r,
                "spread": sp,
                "room_r": min(room_r, 5.0),
                "hour_lon": float(tl.hour),
                "dow": float(tl.weekday()),
                "session_id": SESSION_IDS.get(sess, 0.0),
                "is_counter_h4": 1.0 if h4_al < 0 else 0.0,
            }
            cands.append(
                Candidate(
                    idx=i + 1,
                    setup=setup,
                    direction=d,
                    entry=entry,
                    sl=sl_p,
                    tp1=tp1,
                    tp2=tp2,
                    sl_dist=sl_dist,
                    cost_r=cost_r,
                    time_stop=custom_tstop or cfg.time_stop,
                    regime=reg,
                    session=sess,
                    features=feats,
                )
            )

        # --- S1: EMA Pullback (TREND regime) ---
        if reg == "TREND_UP" and e20[i] > e50[i]:
            touched = any(lo[k] <= e20[k] + 0.1 * atr[k] for k in range(i - 7, i + 1))
            no_deep = not any(cl[k] < e50[k] - 0.3 * atr[k] for k in range(i - 7, i + 1))
            if touched and no_deep and cl[i] > e20[i] and cl[i] > op[i] and cl[i] > hi[i - 1]:
                pb_lo = float(np.min(lo[i - 5 : i + 1]))
                _push("S1", 1, min(pb_lo, float(e50[i])) - 0.15 * a - sp)
        elif reg == "TREND_DOWN" and e20[i] < e50[i]:
            touched = any(hi[k] >= e20[k] - 0.1 * atr[k] for k in range(i - 7, i + 1))
            no_deep = not any(cl[k] > e50[k] + 0.3 * atr[k] for k in range(i - 7, i + 1))
            if touched and no_deep and cl[i] < e20[i] and cl[i] < op[i] and cl[i] < lo[i - 1]:
                pb_hi = float(np.max(hi[i - 5 : i + 1]))
                _push("S1", -1, max(pb_hi, float(e50[i])) + 0.15 * a + sp)

        # --- S2: Breakout Range Mikro (12-bar squeeze) & track for S3 ---
        w_s = i - cfg.n_range
        rh = float(np.max(hi[w_s:i]))
        rl = float(np.min(lo[w_s:i]))
        r_h = rh - rl
        mid = (rh + rl) / 2.0
        squeeze_ok = (cfg.squeeze_min * a <= r_h <= cfg.squeeze_max * a) and (abs(cl[i - 1] - cl[w_s]) <= 0.5 * r_h)

        # S3 check pending failed breakout (hindari lawan H4 bias)
        if pending_br is not None:
            if i - pending_br["idx"] <= cfg.fail_window:
                pd_d = pending_br["dir"]
                if pd_d == 1 and cl[i] < pending_br["rh"]:
                    if reg not in ("TREND_UP",) and int(h4_b[i]) != 1:
                        _push("S3", -1, pending_br["ext"] + 0.1 * a + sp, custom_tp1=pending_br["mid"])
                    pending_br = None
                elif pd_d == -1 and cl[i] > pending_br["rl"]:
                    if reg not in ("TREND_DOWN",) and int(h4_b[i]) != -1:
                        _push("S3", 1, pending_br["ext"] - 0.1 * a - sp, custom_tp1=pending_br["mid"])
                    pending_br = None
            else:
                pending_br = None

        if squeeze_ok:
            buf = cfg.break_buf_atr * a
            b_side = 1 if cl[i] > rh + buf else (-1 if cl[i] < rl - buf else 0)
            if b_side != 0:
                pending_br = {"dir": b_side, "idx": i, "rh": rh, "rl": rl, "mid": mid, "ext": hi[i] if b_side == 1 else lo[i]}
                if body >= cfg.break_body_min_atr * a and body >= cfg.break_body_ratio * rng_c and rng_c <= cfg.break_range_max_atr * a:
                    if (b_side == 1 and reg == "TREND_UP") or (b_side == -1 and reg == "TREND_DOWN"):
                        _push("S2", b_side, (mid - 0.1 * a - sp) if b_side == 1 else (mid + 0.1 * a + sp))

        # --- S4: Reaksi Zona Supply-Demand H1 (FRESH/RETEST, skor >= 4, hindari counter-H4) ---
        for z in active_zones:
            if z.zone_id == last_s4_zone_id:
                continue
            d = z.direction
            if int(h4_b[i]) == -d:
                continue
            in_z = (lo[i] <= z.proximal and cl[i] >= z.distal) if d == 1 else (hi[i] >= z.proximal and cl[i] <= z.distal)
            if in_z:
                ok_conf = False
                if d == 1:
                    if ((min(op[i], cl[i]) - lo[i]) >= 0.5 * rng_c and cl[i] > z.proximal) or (cl[i] > op[i] and cl[i] > hi[i - 1]):
                        ok_conf = True
                        raw_sl = float(lo[i]) - 0.1 * a - sp
                else:
                    if ((hi[i] - max(op[i], cl[i])) >= 0.5 * rng_c and cl[i] < z.proximal) or (cl[i] < op[i] and cl[i] < lo[i - 1]):
                        ok_conf = True
                        raw_sl = float(hi[i]) + 0.1 * a + sp
                if ok_conf:
                    last_s4_zone_id = z.zone_id
                    _push("S4", d, raw_sl)
                    break

        # --- S5: Mean Reversion Bollinger(20, 2.0) (RANGE regime) ---
        if reg == "RANGE" and not np.isnan(bb_up[i]) and not np.isnan(bb_lo[i]):
            if cl[i - 1] > bb_up[i - 1] and cl[i] < bb_up[i] and (hi[i] - max(op[i], cl[i])) >= 0.4 * rng_c:
                _push("S5", -1, max(hi[i], hi[i - 1]) + 0.15 * a + sp, custom_tp1=float(bb_mid[i]), custom_tstop=cfg.time_stop_s5)
            elif cl[i - 1] < bb_lo[i - 1] and cl[i] > bb_lo[i] and (min(op[i], cl[i]) - lo[i]) >= 0.4 * rng_c:
                _push("S5", 1, min(lo[i], lo[i - 1]) - 0.15 * a - sp, custom_tp1=float(bb_mid[i]), custom_tstop=cfg.time_stop_s5)

    return cands


def run_multi_backtest(
    df: pd.DataFrame,
    cands: list[Candidate],
    cfg: MultiConfig = MULTI_CFG,
    ai_model: Any = None,
    p_star: float = 0.0,
    max_trades_day: int | None = None,
) -> dict[str, Any]:
    hi = df["high"].values
    lo = df["low"].values
    cl = df["close"].values
    spr = df["spread"].values

    busy_until = -1
    cur_day = None
    trades_today = 0
    trades: list[dict[str, Any]] = []
    eq = peak = max_dd = 0.0
    per_setup: dict[str, list[float]] = {}
    per_setup_win: dict[str, list[int]] = {}

    for c in cands:
        if c.idx <= busy_until:
            continue
        ts = df.index[c.idx]
        day = ts.tz_convert(TZ_LONDON).date()
        if day != cur_day:
            cur_day = day
            trades_today = 0
        if max_trades_day is not None and trades_today >= max_trades_day:
            continue

        prob = 0.0
        if ai_model is not None:
            prob = float(ai_model.predict_proba(np.array([[c.features[k] for k in FEATURE_KEYS]], dtype=float))[0][1])
            if prob < p_star:
                continue

        lbl, pnl_r, out_str, ex_i = _simulate_partial(hi, lo, cl, c, float(spr[c.idx]), cfg)
        busy_until = ex_i + cfg.cooldown_bars
        trades_today += 1
        eq += pnl_r
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
        per_setup.setdefault(c.setup, []).append(pnl_r)
        per_setup_win.setdefault(c.setup, []).append(lbl)
        trades.append(
            {
                "timestamp": int(ts.timestamp()),
                "time_iso": ts.isoformat(),
                "setup": c.setup,
                "setup_type": SETUP_NAMES.get(c.setup, c.setup),
                "direction": "BUY" if c.direction == 1 else "SELL",
                "regime": c.regime,
                "session": c.session,
                "entry": round(c.entry, 2),
                "sl": round(c.sl, 2),
                "tp1": round(c.tp1, 2),
                "tp2": round(c.tp2, 2),
                "outcome": out_str,
                "tp1_hit": bool(lbl),
                "pnl_r": round(pnl_r, 3),
                "ai_prob": round(prob * 100.0, 1),
            }
        )

    n = len(trades)
    tp1_wins = sum(1 for t in trades if t["tp1_hit"])
    losses = sum(1 for t in trades if t["outcome"] == "LOSS")
    gp = sum(t["pnl_r"] for t in trades if t["pnl_r"] > 0)
    gl = -sum(t["pnl_r"] for t in trades if t["pnl_r"] < 0)
    days = max(1.0, (df.index[-1] - df.index[0]).total_seconds() / 86400.0) if len(df) > 1 else 1.0

    setup_summary = []
    for sid in ("S1", "S2", "S3", "S4", "S5"):
        rs = per_setup.get(sid, [])
        ws = per_setup_win.get(sid, [])
        if not rs:
            continue
        setup_summary.append(
            {
                "setup": sid,
                "name": SETUP_NAMES[sid],
                "trades": len(rs),
                "tp1_wr": round(float(np.mean(ws)) * 100.0, 1),
                "net_r": round(float(np.sum(rs)), 2),
                "exp_r": round(float(np.mean(rs)), 3),
            }
        )

    return {
        "total_trades": n,
        "tp1_wins": tp1_wins,
        "losses": losses,
        "win_rate_tp1": round(tp1_wins / n * 100.0, 1) if n else 0.0,
        "profit_factor": round(gp / gl, 2) if gl > 0 else round(gp, 2),
        "net_r": round(eq, 2),
        "expectancy_r": round(eq / n, 3) if n else 0.0,
        "max_drawdown_r": round(max_dd, 2),
        "trades_per_day": round(n / days, 2),
        "by_setup": setup_summary,
        "trades": list(reversed(trades)),
    }


class LiveMultiTracker:
    def __init__(self, cfg: MultiConfig = MULTI_CFG) -> None:
        self.cfg = cfg
        self._running: dict[str, Any] | None = None
        self._last_msg: str | None = None
        self.ai_model: Any = None
        self.p_star: float = 0.0
        self.ai_enabled: bool = False
        self.load_ai()

    def load_ai(self) -> None:
        if MODEL_PATH.exists():
            try:
                with open(MODEL_PATH, "rb") as f:
                    p = pickle.load(f)
                self.ai_model = p.get("model")
                self.p_star = float(p.get("p_star", 0.0))
                self.ai_enabled = bool(p.get("ai_enabled", False))
            except Exception:
                self.ai_model = None

    def reset_running(self) -> None:
        self._running = None

    def evaluate(self, df_ctx: pd.DataFrame, df_h1: pd.DataFrame, df_h4: pd.DataFrame) -> dict[str, Any]:
        row = df_ctx.iloc[-1]
        ts = df_ctx.index[-1]
        ts_int = int(ts.timestamp())
        iso = ts.isoformat()
        price = float(row["close"])
        reg = str(row["regime"])
        h4_b = int(row["h4_bias"])
        h4_txt = "BULL" if h4_b == 1 else ("BEAR" if h4_b == -1 else "NETRAL")
        sess, allowed = _session_info(ts)

        if self._running is not None:
            r = self._running
            d = r["dir"]
            if abs(price - r["entry"]) <= 35.0:
                if (d == 1 and price <= r["sl"]) or (d == -1 and price >= r["sl"]):
                    res = "BREAK-EVEN" if r["tp1_hit"] else "STOP LOSS"
                    self._last_msg = f"{r['setup']} {'BUY' if d==1 else 'SELL'} selesai: {res}."
                    self._running = None
                elif not r["tp1_hit"] and ((d == 1 and price >= r["tp1"]) or (d == -1 and price <= r["tp1"])):
                    r["tp1_hit"] = True
                    r["sl"] = r["entry"] + d * 0.16
                elif r["tp1_hit"] and ((d == 1 and price >= r["tp2"]) or (d == -1 and price <= r["tp2"])):
                    self._last_msg = f"{r['setup']} {'BUY' if d==1 else 'SELL'} selesai: TP2 HIT!"
                    self._running = None
            if self._running is not None:
                pnl = d * (price - r["entry"])
                return {
                    "regime": reg,
                    "session": sess,
                    "h4_bias": h4_txt,
                    "active_setups": sorted(list(allowed)),
                    "signal": TradeSignal(
                        timestamp=ts_int,
                        time_iso=iso,
                        direction="BUY" if d == 1 else "SELL",
                        entry=round(r["entry"], 2),
                        sl=round(r["sl"], 2),
                        tp=round(r["tp2"], 2),
                        risk_reward=2.0,
                        ai_confidence=r["ai_prob"],
                        method_score=3,
                        checks=r["checks"],
                        reason=f"RUNNING {r['setup']} ({pnl:+.2f}$). TP1 {r['tp1']:.2f} ({'HIT ✓' if r['tp1_hit'] else 'Belum'}) | TP2 {r['tp2']:.2f} | SL {r['sl']:.2f}.",
                        setup_type="RUNNING_TRADE",
                        features={},
                    ).to_dict(),
                    "tp1": round(r["tp1"], 2),
                    "tp2": round(r["tp2"], 2),
                    "tp1_hit": r["tp1_hit"],
                }

        # Scan latest closed candle for candidates (sinkron dengan aturan sesi backtest)
        cands = generate_candidates(df_ctx.iloc[-120:-1], df_h1, df_h4, self.cfg, respect_session=True)
        latest_i = len(df_ctx.iloc[-120:-1]) - 1
        fresh = [c for c in cands if c.idx >= latest_i - 1]
        best = None
        best_prob = 0.0
        for c in fresh:
            prob = 0.0
            if self.ai_model is not None:
                prob = float(self.ai_model.predict_proba(np.array([[c.features[k] for k in FEATURE_KEYS]], dtype=float))[0][1]) * 100.0
            if self.ai_enabled and prob < self.p_star * 100.0:
                continue
            if best is None or prob >= best_prob:
                best = c
                best_prob = prob

        # Build informative checklist details per setup (aba-aba kondisi)
        a_m5 = float(row["atr_m5"])
        e20_v = float(row["ema20_m5"])
        e50_v = float(row["ema50_m5"])
        bb_u_v = float(row["bb_up"]) if pd.notna(row["bb_up"]) else price
        bb_l_v = float(row["bb_lo"]) if pd.notna(row["bb_lo"]) else price
        sp_v = float(row.get("spread", 0.16))
        win12 = df_ctx.iloc[-13:-1] if len(df_ctx) >= 13 else df_ctx
        r_hi = float(win12["high"].max()) if len(win12) else price
        r_lo = float(win12["low"].min()) if len(win12) else price
        r_span = r_hi - r_lo
        sq_ok = (self.cfg.squeeze_min * a_m5 <= r_span <= self.cfg.squeeze_max * a_m5)

        def _detail_for(sid: str) -> str:
            triggered = any(c.setup == sid for c in fresh)
            if triggered:
                return "TERPICU • Siap / sedang dievaluasi"
            if sess == "BLOCK":
                return "Sesi BLOCK • Menunggu jam trading dibuka"
            if sid not in allowed:
                return f"Tidak aktif di sesi {sess}"
            if sp_v > self.cfg.max_spread:
                return f"Spread tinggi (${sp_v:.2f} > ${self.cfg.max_spread:.2f})"
            if sid == "S1":
                if reg not in ("TREND_UP", "TREND_DOWN"):
                    return f"Rezim {reg} • Butuh TREND_UP/DOWN"
                dist_e20 = price - e20_v
                return f"Trend OK • Jarak ke EMA20 {dist_e20:+.2f}$ (EMA20 {e20_v:.2f}, EMA50 {e50_v:.2f})"
            if sid == "S2":
                if reg not in ("TREND_UP", "TREND_DOWN"):
                    return f"Rezim {reg} • Range {r_lo:.2f}–{r_hi:.2f}"
                if not sq_ok:
                    return f"Range lebar ({r_span:.2f}$, butuh {self.cfg.squeeze_min*a_m5:.2f}–{self.cfg.squeeze_max*a_m5:.2f}$)"
                return f"Squeeze OK • Breakout > {r_hi:.2f} atau < {r_lo:.2f}"
            if sid == "S3":
                return f"Pantau fakeout balik ke range {r_lo:.2f}–{r_hi:.2f} (H4 Bias: {h4_txt}, hindari lawan H4)"
            if sid == "S4":
                return f"Cari reaksi S&D H1 (H4 Bias: {h4_txt}, hindari lawan H4)"
            if sid == "S5":
                if reg != "RANGE":
                    return f"Rezim {reg} • Butuh RANGE"
                return f"Range OK • Pantau rejection BB {bb_l_v:.2f} / {bb_u_v:.2f}"
            return "Aktif di sesi ini"

        checks = [
            MethodCheck(
                name=SETUP_NAMES[sid],
                passed=any(c.setup == sid for c in fresh),
                detail=_detail_for(sid),
            )
            for sid in ("S1", "S2", "S3", "S4", "S5")
        ]

        if best is not None:
            self._running = {
                "setup": best.setup,
                "dir": best.direction,
                "entry": price,
                "sl": best.sl,
                "tp1": best.tp1,
                "tp2": best.tp2,
                "tp1_hit": False,
                "ai_prob": round(best_prob, 1),
                "checks": checks,
            }
            return {
                "regime": reg,
                "session": sess,
                "h4_bias": h4_txt,
                "active_setups": sorted(list(allowed)),
                "signal": TradeSignal(
                    timestamp=ts_int,
                    time_iso=iso,
                    direction="BUY" if best.direction == 1 else "SELL",
                    entry=round(price, 2),
                    sl=round(best.sl, 2),
                    tp=round(best.tp2, 2),
                    risk_reward=2.0,
                    ai_confidence=round(best_prob, 1),
                    method_score=3,
                    checks=checks,
                    reason=f"ENTRY {best.setup} ({'BUY' if best.direction==1 else 'SELL'}) | TP1 {best.tp1:.2f} (50%) | TP2 {best.tp2:.2f} | SL {best.sl:.2f} | AI {best_prob:.1f}%.",
                    setup_type="RUNNING_TRADE",
                    features={},
                ).to_dict(),
                "tp1": round(best.tp1, 2),
                "tp2": round(best.tp2, 2),
                "tp1_hit": False,
            }

        msg = self._last_msg or f"Rezim: {reg} | Sesi: {sess} | H4 Bias: {h4_txt} (risiko {'penuh' if h4_txt!='NETRAL' else 'normal'}). Menunggu kandidat S1–S5."
        self._last_msg = None
        return {
            "regime": reg,
            "session": sess,
            "h4_bias": h4_txt,
            "active_setups": sorted(list(allowed)),
            "signal": TradeSignal(
                timestamp=ts_int,
                time_iso=iso,
                direction="WAIT",
                entry=None,
                sl=None,
                tp=None,
                risk_reward=None,
                ai_confidence=0.0,
                method_score=0,
                checks=checks,
                reason=msg,
                setup_type="NO_SETUP",
                features={},
            ).to_dict(),
            "tp1": None,
            "tp2": None,
            "tp1_hit": False,
        }
