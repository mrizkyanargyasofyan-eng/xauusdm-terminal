"""5 Otak Besar (C3 HARD-CAP SL <= $10.00, Non-Swing Intraday/Scalping Engine v8.0).

Consolidates the 12 verified triggers (M1/M3/M4 + N1-N9) plus Flag+Pennant (Nectar Books)
and Inversion FVG M15 (trading5.zip) into 5 distinct Super-Brains with:
- Max 1 active trade + 30-min same-direction dedup per Brain
- Hard-cap SL <= $10.00 (min(natural_sl, $10.00)) preserving full entry frequency
- TP 1:3.0 + Profit-Lock +0.60R -> +0.15R
- Selective causal filters: NO_OPP < 0.5R (H1/H4 SnD), EMA 50-200, body>=60% / ext25%
- Strictly causal Confluence badge (1/5, 2/5, 3+/5 distinct Brains within -30..0 min)
- 10-second alert events for ABA-ABA cancellations (exact reason) and RUNNING weakening warnings
  (non-auto-cut so valid retests are not killed early).
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .dual_brain_m5 import (
    M5_SETUP_NAMES,
    _atr14,
    _compute_strict_bos_ms,
    _tf_bias_series,
    _to_unix_s,
    evaluate_m5_brain_live,
)
from .strategy import MethodCheck, TradeSignal
from .triple_edge import (
    ALL_SETUP_IDS,
    LIVE_DATA_DIR,
    M15_SETUP_IDS,
    M5_SETUP_IDS,
    SETUP_NAMES,
    TRIPLE_CFG,
    TripleConfig,
    _append_live_trade,
    _apply_one_time_live_reset,
    _attach_h4_bias,
    _compute_ms_series,
    _get_snr_pivots,
    _read_live_trades,
    _write_json_atomic,
    backtest_triple_edge,
)

BRAIN_IDS = ("B1", "B2", "B3", "B4", "B5")

BRAIN_NAMES: dict[str, str] = {
    "B1": "B1: Breakout",
    "B2": "B2: Pullback",
    "B3": "B3: SNR / OB / IFVG",
    "B4": "B4: Sweep Sniper",
    "B5": "B5: Trendline MTF",
}

BRAIN_DESC: dict[str, str] = {
    "B1": "M1 + N1 + N5 + Flag/Pennant",
    "B2": "N2 + M3 (FVG)",
    "B3": "M4 + N3 + N6 (OB) + IFVG M15",
    "B4": "N4 + N7 (DB/DT Grab)",
    "B5": "N8 (M5) + N9 (M15→M5)",
}

BRAIN_MEMBERS: dict[str, tuple[str, ...]] = {
    "B1": ("M1", "N1", "N5", "FP"),
    "B2": ("N2", "M3"),
    "B3": ("M4", "N3", "N6", "IFVG15"),
    "B4": ("N4", "N7"),
    "B5": ("N8", "N9"),
}

ALL_TRIGGER_NAMES: dict[str, str] = {
    **SETUP_NAMES,
    "FP": "FP: Flag+Pennant (M5)",
    "IFVG15": "IFVG15: Inversion FVG (M15)",
}

SETUP_TO_BRAIN: dict[str, str] = {
    sid: bid for bid, members in BRAIN_MEMBERS.items() for sid in members
}

# C3 Hard-Cap specification
HARD_MAX_SL_USD = 10.00
DEDUP_WINDOW_SEC = 1800
CONFLUENCE_WINDOW_SEC = 1800
NO_OPP_SETUPS = frozenset({"N2", "N4", "N5", "N7", "N9"})
BODY60_SETUPS = frozenset({"N3", "N5", "N8"})
EXT25_SETUPS = frozenset({"N4", "N7"})
H4_EMA200_SETUPS = frozenset({"N5", "N6", "N8"})
H1_EMA200_SETUPS = frozenset({"N4"})
M15_EMA200_SETUPS = frozenset({"M1"})
M15_TF_SETUPS = frozenset({"M1", "M3", "M4", "IFVG15"})

RUNNING_BRAINS_PATH = LIVE_DATA_DIR / "five_brains_running.json"


def _compute_risk_tier(
    conf: int,
    ts_s: int,
    cost_r: float,
    warning: str | None = None,
    touch_count: int = 1,
    is_est: bool = False,
) -> tuple[str, str, int]:
    """Empirical 3-factor risk classifier (Scheme A, verified on M1 7Y 5,910 trades).
    LOW  (3-5): 7Y WR 66.2% PF 1.62 | 2026 PF 2.03
    MID  (2)  : 7Y WR 64.1% PF 1.24 | 2026 PF 1.46
    HIGH (0-1): 7Y WR 63.3% PF 1.03 | 2026 PF 1.13
    """
    hr_wib = ((int(ts_s) // 3600) + 7) % 24
    c_pts = 2 if conf >= 2 else 0
    s_pts = 2 if (1 <= hr_wib < 7) else (0 if (14 <= hr_wib < 21) else 1)
    k_pts = 1 if cost_r <= 0.04 else 0
    score = c_pts + s_pts + k_pts

    c_lbl = f"Konfluensi {conf}/5 (+{c_pts})" if conf >= 2 else "Sendiri 1/5 (+0)"
    s_lbl = "Sesi 01–07 WIB (+2)" if s_pts == 2 else ("Jam 14–21 WIB (+0)" if s_pts == 0 else "Sesi normal (+1)")
    k_lbl = f"Biaya {'est. ' if is_est else ''}{cost_r * 100:.1f}% ({'+' + str(k_pts)})"
    reason = f"Skor {score}/5: {c_lbl} • {s_lbl} • {k_lbl}"

    if warning:
        return "HIGH", f"Otomatis HIGH RISK (posisi melemah). {reason}", score
    if touch_count >= 2:
        return "HIGH", f"Otomatis HIGH RISK (sentuhan zona ke-{touch_count}). {reason}", score
    tier = "LOW" if score >= 3 else ("MID" if score == 2 else "HIGH")
    return tier, reason, score


def _load_brain_slots() -> dict[str, dict[str, Any] | None]:
    empty: dict[str, dict[str, Any] | None] = {bid: None for bid in BRAIN_IDS}
    if not RUNNING_BRAINS_PATH.exists():
        return empty
    try:
        with open(RUNNING_BRAINS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            for bid in BRAIN_IDS:
                v = data.get(bid)
                if isinstance(v, dict) and v.get("entry") is not None:
                    empty[bid] = v
    except Exception:
        pass
    return empty


def _save_brain_slots(slots: dict[str, dict[str, Any] | None]) -> None:
    try:
        _write_json_atomic(RUNNING_BRAINS_PATH, slots)
    except Exception:
        pass


def _ema_arr(s: pd.Series, span: int) -> np.ndarray:
    return s.ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float64)


def _bar_quality(op: float, hi: float, lo: float, cl: float, direction: int) -> tuple[float, float]:
    rng = max(hi - lo, 1e-9)
    body_r = abs(cl - op) / rng
    ext_r = (hi - cl) / rng if direction == 1 else (cl - lo) / rng
    return body_r, ext_r


def build_htf_snd_zones(
    df_htf: pd.DataFrame,
    tf_mins: int,
    k: int = 3,
    max_age_bars: int = 50,
    max_width_atr: float = 2.0,
) -> list[tuple[int, int, float, float, int]]:
    """Strictly causal H1/H4 SnD zones (BOS+CHoCH, no 0.5 P/D).
    Returns sorted tuples: (birth_ts, dir (+1 Demand / -1 Supply), top, bot, exp_ts).
    """
    if df_htf is None or df_htf.empty or len(df_htf) < 35:
        return []
    op = df_htf["open"].to_numpy(dtype=float)
    hi = df_htf["high"].to_numpy(dtype=float)
    lo = df_htf["low"].to_numpy(dtype=float)
    cl = df_htf["close"].to_numpy(dtype=float)
    atr = _atr14(df_htf).clip(lower=0.2).to_numpy(dtype=float)
    ts_s = _to_unix_s(df_htf.index)
    shift_s = tf_mins * 60
    _, ph, pl = _compute_strict_bos_ms(hi, lo, cl, k=k)

    sh_lv = sl_lv = np.nan
    sh_i = sl_i = -1
    events: list[tuple[int, int, float, float, int]] = []
    for i in range(25, len(cl)):
        if not np.isnan(ph[i]):
            sh_lv = float(ph[i]); sh_i = i - k
        if not np.isnan(pl[i]):
            sl_lv = float(pl[i]); sl_i = i - k
        if np.isnan(sh_lv) or np.isnan(sl_lv):
            continue
        ev_dir = 0
        if cl[i] > sh_lv and cl[i - 1] <= sh_lv:
            ev_dir = 1; sh_lv = np.nan
        elif cl[i] < sl_lv and cl[i - 1] >= sl_lv:
            ev_dir = -1; sl_lv = np.nan
        if ev_dir == 0:
            continue

        origin_start = max(1, (sl_i if ev_dir == 1 else sh_i) - 2) if (sl_i > 0 and sh_i > 0) else max(1, i - 15)
        origin_start = max(origin_start, i - 25)
        zone: tuple[float, float] | None = None
        for q in range(origin_start, i):
            if (ev_dir == 1 and cl[q] < op[q]) or (ev_dir == -1 and cl[q] > op[q]):
                zt, zb = float(hi[q]), float(lo[q])
                if 0.3 <= (zt - zb) <= max_width_atr * float(atr[i]):
                    zone = (zt, zb)
                    break
        if zone is None:
            for q in range(i - 1, max(0, i - 12), -1):
                if (ev_dir == 1 and cl[q] < op[q]) or (ev_dir == -1 and cl[q] > op[q]):
                    zt, zb = float(hi[q]), float(lo[q])
                    if 0.3 <= (zt - zb) <= max_width_atr * float(atr[i]):
                        zone = (zt, zb)
                        break
        if zone is None:
            continue
        birth_ts = int(ts_s[i] + shift_s)
        events.append((birth_ts, ev_dir, zone[0], zone[1], birth_ts + max_age_bars * shift_s))
    events.sort(key=lambda x: x[0])
    return events


def _opp_snd_reason(
    active_zones: list[tuple[int, int, float, float, int]],
    zd: int,
    entry: float,
    risk: float,
) -> str | None:
    for _, ez, zt, zb, _ in active_zones:
        if ez == -zd:
            if zd == 1 and zb >= entry - 0.1 * risk and (zb - entry) <= 0.5 * risk:
                return f"Ada zona Supply lawan {zb:.2f}–{zt:.2f} terlalu dekat (<0.5R di depan entry)"
            if zd == -1 and zt <= entry + 0.1 * risk and (entry - zt) <= 0.5 * risk:
                return f"Ada zona Demand lawan {zb:.2f}–{zt:.2f} terlalu dekat (<0.5R di depan entry)"
    return None


def _ema_stack_ok(df: pd.DataFrame, direction: int, use_closed: bool = True) -> tuple[bool, bool]:
    """Return (has_enough_bars, aligned_ok) for EMA50 vs EMA200 on latest closed bar."""
    if df is None or len(df) < 200:
        # Don't falsely block if warmup data wasn't available
        return (False, True)
    c = df["close"]
    e50 = _ema_arr(c, 50)
    e200 = _ema_arr(c, 200)
    idx = -2 if (use_closed and len(df) >= 2) else -1
    ok = (e50[idx] > e200[idx]) if direction == 1 else (e50[idx] < e200[idx])
    return (True, bool(ok))


def _check_flag_pennant_at(
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    atr: np.ndarray,
    spr: np.ndarray,
    h4b: np.ndarray,
    i: int,
    max_sl: float = 12.0,
    max_sp: float = 0.30,
) -> dict[str, Any] | None:
    if i < 20 or i >= len(cl):
        return None
    sp = float(spr[i]) if i < len(spr) else 0.16
    a = float(atr[i])
    rng = max(float(hi[i] - lo[i]), 1e-9)
    br = abs(float(cl[i] - op[i])) / rng
    if sp > max_sp or br < 0.55 or a <= 0:
        return None
    for cons_len in (6, 8, 10):
        for pole_len in (4, 5, 6):
            c0, c1 = i - cons_len, i
            p0, p1 = c0 - pole_len, c0
            if p0 < 1:
                continue
            pole_move = float(cl[p1 - 1] - op[p0])
            if abs(pole_move) < 2.0 * a:
                continue
            dd = 1 if pole_move > 0 else -1
            if int(h4b[i]) != dd:
                continue
            pole_hi = float(np.max(hi[p0:p1]))
            pole_lo = float(np.min(lo[p0:p1]))
            pole_rng = max(pole_hi - pole_lo, 1e-6)
            c_hi = hi[c0:c1]; c_lo = lo[c0:c1]
            ch = float(np.max(c_hi)); clw = float(np.min(c_lo))
            if dd == 1 and (pole_hi - clw) > 0.50 * pole_rng:
                continue
            if dd == -1 and (ch - pole_lo) > 0.50 * pole_rng:
                continue
            xs = np.arange(cons_len, dtype=float)
            xm = xs.mean(); denom = float(np.sum((xs - xm) ** 2))
            su = float(np.sum((xs - xm) * (c_hi - c_hi.mean())) / denom)
            sl_s = float(np.sum((xs - xm) * (c_lo - c_lo.mean())) / denom)
            ok = False; kind = ""
            if dd == 1 and su < 0 and sl_s < 0 and 0.4 <= (sl_s / su) <= 2.2:
                edge = float(c_hi.mean() + su * (cons_len - xm))
                ok = cl[i] > max(edge, float(np.max(c_hi[-3:]))) and cl[i] > op[i]
                kind = "Flag"
            elif dd == -1 and su > 0 and sl_s > 0 and 0.4 <= (su / sl_s) <= 2.2:
                edge = float(c_lo.mean() + sl_s * (cons_len - xm))
                ok = cl[i] < min(edge, float(np.min(c_lo[-3:]))) and cl[i] < op[i]
                kind = "Flag"
            elif su < 0 and sl_s > 0:
                if dd == 1:
                    edge = float(c_hi.mean() + su * (cons_len - xm))
                    ok = cl[i] > edge and cl[i] > op[i]
                else:
                    edge = float(c_lo.mean() + sl_s * (cons_len - xm))
                    ok = cl[i] < edge and cl[i] < op[i]
                kind = "Pennant"
            if not ok:
                continue
            sl_p = (clw - 0.20 * a - sp) if dd == 1 else (ch + 0.20 * a + sp)
            ent_ref = float(cl[i]) + dd * 0.10
            nat_risk = dd * (ent_ref - sl_p)
            if 2.0 <= nat_risk <= max_sl and (sp + 0.10) / nat_risk <= 0.05:
                return {
                    "dir": dd,
                    "kind": kind,
                    "sl": float(sl_p),
                    "zone_hi": round(ch, 2),
                    "zone_lo": round(clw, 2),
                    "warn_edge": round(clw if dd == 1 else ch, 2),
                    "body_pct": round(br * 100.0, 0),
                }
    return None


def _eval_fp_live(df_m5_raw: pd.DataFrame, df_h4_raw: pd.DataFrame) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    if df_m5_raw is None or len(df_m5_raw) < 40 or df_h4_raw is None or df_h4_raw.empty:
        return None, None, "FP: data M5/H4 belum cukup"
    d = df_m5_raw.iloc[-80:].copy()
    d["atr"] = _atr14(d).clip(lower=0.2)
    d = d.join(_tf_bias_series(df_h4_raw.iloc[-250:], "h4_b", False).reindex(d.index, method="ffill").fillna(0))
    if "spread" not in d.columns:
        d["spread"] = 0.16
    op, hi, lo, cl = d["open"].values, d["high"].values, d["low"].values, d["close"].values
    atr, spr, h4b = d["atr"].values, d["spread"].values, d["h4_b"].values
    idx = len(cl) - 2  # last closed M5 bar
    sig = _check_flag_pennant_at(op, hi, lo, cl, atr, spr, h4b, idx, max_sl=12.0, max_sp=0.30)
    if sig is not None:
        dd = int(sig["dir"])
        entry = float(cl[-1]) + dd * 0.10
        nat_risk = dd * (entry - sig["sl"])
        if 2.0 <= nat_risk <= 12.0:
            cap_risk = min(nat_risk, HARD_MAX_SL_USD)
            sl_p = entry - dd * cap_risk
            trig = {
                "setup": "FP",
                "dir": dd,
                "entry": entry,
                "sl": sl_p,
                "tp2": entry + dd * 3.0 * cap_risk,
                "warn_edge": sig["warn_edge"],
                "entry_reason": f"{sig['kind']} M5 Breakout zona {sig['zone_lo']:.2f}–{sig['zone_hi']:.2f} searah H4, body {sig['body_pct']:.0f}%.",
                "invalidation": f"SL maks ${HARD_MAX_SL_USD:.0f} ({sl_p:.2f}) • Lock +0.15R di +0.60R • Peringatan jika close M5 balik tembus {sig['warn_edge']:.2f}.",
            }
            return trig, None, f"FP {sig['kind']} {'BUY' if dd==1 else 'SELL'} aktif"

    # Check if forming a valid tight consolidation after a pole (ABA-ABA)
    a = float(atr[idx])
    for cons_len in (6, 8):
        p0, c0 = idx - cons_len - 5, idx - cons_len
        if p0 < 1:
            continue
        pm = float(cl[c0 - 1] - op[p0])
        dd = 1 if pm > 0 else -1
        if abs(pm) >= 2.0 * a and int(h4b[idx]) == dd:
            ch = float(np.max(hi[c0 : idx + 1])); clw = float(np.min(lo[c0 : idx + 1]))
            prng = max(float(np.max(hi[p0:c0])) - float(np.min(lo[p0:c0])), 1e-6)
            if (dd == 1 and (float(np.max(hi[p0:c0])) - clw) <= 0.50 * prng) or (dd == -1 and (ch - float(np.min(lo[p0:c0]))) <= 0.50 * prng):
                if (ch - clw) <= 10.5:
                    aba = {
                        "setup": "FP",
                        "name": ALL_TRIGGER_NAMES["FP"],
                        "direction": "BUY" if dd == 1 else "SELL",
                        "zone": f"{clw:.2f}–{ch:.2f}",
                        "reason": f"Pola Flag/Pennant M5 terbentuk searah H4 {'BULL' if dd==1 else 'BEAR'} (zona {clw:.2f}–{ch:.2f}).",
                        "trigger": f"M5 close menembus {'atas ' + f'{ch:.2f}' if dd==1 else 'bawah ' + f'{clw:.2f}'} (body ≥55%, SL ≤${HARD_MAX_SL_USD:.0f}).",
                        "invalidation": f"BATAL jika M5 close menembus sisi sebaliknya ({'<' if dd==1 else '>'} {clw if dd==1 else ch:.2f}) atau tren H4 berubah.",
                    }
                    return None, aba, f"ABA-ABA FP {'BUY' if dd==1 else 'SELL'} {clw:.2f}–{ch:.2f}"
    return None, None, "FP: menunggu pola Flag/Pennant"


def _scan_ifvg15_state(
    df_m15_raw: pd.DataFrame,
    df_h4_raw: pd.DataFrame,
    max_sl: float = 15.0,
    max_age: int = 36,
    max_sp: float = 0.30,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    if df_m15_raw is None or len(df_m15_raw) < 40 or df_h4_raw is None or df_h4_raw.empty:
        return None, None, "IFVG15: data M15/H4 belum cukup"
    d = df_m15_raw.iloc[-120:].copy()
    d["atr"] = _atr14(d).clip(lower=0.2)
    d = d.join(_tf_bias_series(df_h4_raw.iloc[-250:], "h4_b", False).reindex(d.index, method="ffill").fillna(0))
    if "spread" not in d.columns:
        d["spread"] = 0.16
    op, hi, lo, cl = d["open"].values, d["high"].values, d["low"].values, d["close"].values
    atr, spr, h4b = d["atr"].values, d["spread"].values, d["h4_b"].values
    br = np.abs(cl - op) / np.maximum(hi - lo, 1e-9)

    fvgs: list[list[Any]] = []  # [orig_dir, top, bot, bi, inv, inv_i, ti]
    last_i = len(cl) - 2  # closed bar
    trig_out: dict[str, Any] | None = None
    aba_out: dict[str, Any] | None = None

    for i in range(10, last_i + 1):
        a = float(atr[i]); sp = float(spr[i])
        if lo[i] > hi[i - 2] and (lo[i] - hi[i - 2]) >= 0.25 * a and cl[i - 1] > op[i - 1] and br[i - 1] >= 0.55:
            fvgs.append([1, float(lo[i]), float(hi[i - 2]), i, False, -1, -1])
        elif hi[i] < lo[i - 2] and (lo[i - 2] - hi[i]) >= 0.25 * a and cl[i - 1] < op[i - 1] and br[i - 1] >= 0.55:
            fvgs.append([-1, float(lo[i - 2]), float(hi[i]), i, False, -1, -1])
        kept = []
        for f in fvgs:
            fd, zt, zb, bi, inv, ii, ti = f
            if not inv:
                if (i - bi) > max_age:
                    continue
                if (fd == 1 and cl[i] < zb - 0.1 * a and br[i] >= 0.50) or (fd == -1 and cl[i] > zt + 0.1 * a and br[i] >= 0.50):
                    f[4] = True; f[5] = i; f[6] = -1
                kept.append(f); continue
            zd = -fd
            if (i - ii) > max_age:
                continue
            if (zd == 1 and cl[i] < zb - 0.15 * a) or (zd == -1 and cl[i] > zt + 0.15 * a):
                continue
            if i > ii and ((zd == 1 and lo[i] <= zt) or (zd == -1 and hi[i] >= zb)) and ti == -1:
                ti = i; f[6] = i
            if i == last_i and int(h4b[i]) == zd and sp <= max_sp:
                if ti != -1 and (i - ti) <= 3:
                    hit = ((zd == 1 and cl[i] > zt and cl[i] > op[i]) or (zd == -1 and cl[i] < zb and cl[i] < op[i])) and br[i] >= 0.55
                    if hit:
                        ent = float(cl[-1]) + zd * 0.10
                        sl_p = (min(zb, float(np.min(lo[ti : i + 1]))) - 0.2 * a - sp) if zd == 1 else (max(zt, float(np.max(hi[ti : i + 1]))) + 0.2 * a + sp)
                        nat_risk = zd * (ent - sl_p)
                        if 2.0 <= nat_risk <= max_sl and (sp + 0.10) / nat_risk <= 0.05:
                            cap_risk = min(nat_risk, HARD_MAX_SL_USD)
                            sl_cap = ent - zd * cap_risk
                            trig_out = {
                                "setup": "IFVG15",
                                "dir": zd,
                                "entry": ent,
                                "sl": sl_cap,
                                "tp2": ent + zd * 3.0 * cap_risk,
                                "warn_edge": round(zb if zd == 1 else zt, 2),
                                "entry_reason": f"Inversion FVG M15 flip {zb:.2f}–{zt:.2f} searah H4 {'BULL' if zd==1 else 'BEAR'}, body {br[i]*100:.0f}%.",
                                "invalidation": f"SL maks ${HARD_MAX_SL_USD:.0f} ({sl_cap:.2f}) • Lock +0.15R di +0.60R • Peringatan jika M15 close tembus {'<' if zd==1 else '>'} {zb if zd==1 else zt:.2f}.",
                            }
                            continue
                if aba_out is None and abs(float(cl[-1]) - 0.5 * (zt + zb)) <= 8.0:
                    aba_out = {
                        "setup": "IFVG15",
                        "name": ALL_TRIGGER_NAMES["IFVG15"],
                        "direction": "BUY" if zd == 1 else "SELL",
                        "zone": f"{zb:.2f}–{zt:.2f}",
                        "reason": f"Zona Inversion FVG M15 {zb:.2f}–{zt:.2f} siap retest searah H4 {'BULL' if zd==1 else 'BEAR'}.",
                        "trigger": f"M15 retest zona & close menolak ke {'atas ' + f'{zt:.2f}' if zd==1 else 'bawah ' + f'{zb:.2f}'} (body ≥55%).",
                        "invalidation": f"BATAL jika M15 close menembus penuh {'<' if zd==1 else '>'} {zb if zd==1 else zt:.2f}.",
                    }
            kept.append(f)
        fvgs = kept[-16:]

    if trig_out is not None:
        return trig_out, None, f"IFVG15 {'BUY' if trig_out['dir']==1 else 'SELL'} aktif"
    if aba_out is not None:
        return None, aba_out, f"ABA-ABA IFVG15 {aba_out['direction']} {aba_out['zone']}"
    return None, None, "IFVG15: menunggu Inversion FVG M15"


def _compute_m15_candidates_live(
    tracker_cfg: TripleConfig,
    df_m15_raw: pd.DataFrame,
    df_h1_raw: pd.DataFrame,
    df_h4_raw: pd.DataFrame,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run live M1/M3/M4 candidate detection strictly matching triple_edge.py."""
    df15 = _attach_h4_bias(df_m15_raw.iloc[-180:], df_h4_raw.iloc[-120:], 15)
    r15 = df15.iloc[-2]
    live_row = df15.iloc[-1]
    ts = df15.index[-1]
    price = float(live_row["close"])
    sp = float(live_row.get("spread", 0.16))
    dw = int(ts.dayofweek)
    h4_b = int(r15["h4_bias"])
    h4_txt = "BULL" if h4_b == 1 else ("BEAR" if h4_b == -1 else "NETRAL")
    e20_15, e50_15 = float(r15["e20"]), float(r15["e50"])
    a15 = float(r15["atr"])
    regime = "TREND_UP" if e20_15 > e50_15 else "TREND_DOWN"
    op15, hi15, lo15, cl15, atr15, e20s, e50s = (
        df15["open"].values, df15["high"].values, df15["low"].values,
        df15["close"].values, df15["atr"].values, df15["e20"].values, df15["e50"].values,
    )
    ms_arr = _compute_ms_series(hi15[:-1], lo15[:-1], cl15[:-1], tracker_cfg.ms_fractal_k)
    ms_now = int(ms_arr[-1]) if len(ms_arr) else 0
    ms_txt = "BULL" if ms_now == 1 else ("BEAR" if ms_now == -1 else "NETRAL")
    sig_i = len(df15) - 2
    bb = tracker_cfg.m1_base_bars
    bh_now = float(np.max(hi15[sig_i - bb : sig_i]))
    bl_now = float(np.min(lo15[sig_i - bb : sig_i]))
    bw_now = bh_now - bl_now

    out: dict[str, dict[str, Any]] = {
        "M1": {"triggered": None, "aba": None, "detail": "M1: menunggu base break"},
        "M3": {"triggered": None, "aba": None, "detail": "M3: menunggu FVG pullback"},
        "M4": {"triggered": None, "aba": None, "detail": "M4: menunggu SNR bounce H4"},
    }
    near_res: float | None = None
    near_sup: float | None = None
    fvg_zone: dict[str, Any] | None = None

    # M1
    if 0.8 * a15 <= bw_now <= 3.2 * a15 and h4_b != 0 and sp <= tracker_cfg.max_spread and dw != 6:
        rng_b = max(float(r15["high"] - r15["low"]), 1e-6)
        body_r = abs(float(r15["close"] - r15["open"])) / rng_b
        d15 = 1 if (float(r15["close"]) > bh_now and float(r15["close"]) > float(r15["open"])) else (
            -1 if (float(r15["close"]) < bl_now and float(r15["close"]) < float(r15["open"])) else 0
        )
        if d15 != 0 and d15 == h4_b and body_r >= tracker_cfg.m1_body_ratio and (0.8 * a15 <= rng_b <= 2.3 * a15) and ((d15 == 1 and e20_15 > e50_15) or (d15 == -1 and e20_15 < e50_15)):
            entry = price + d15 * tracker_cfg.slippage
            sl_p = (bl_now - 0.15 * a15 - sp) if d15 == 1 else (bh_now + 0.15 * a15 + sp)
            nat_risk = d15 * (entry - sl_p)
            if 0.5 * a15 <= nat_risk <= 3.5 * a15 and nat_risk <= tracker_cfg.m1_max_sl_usd and (sp + tracker_cfg.slippage) / nat_risk <= tracker_cfg.m1_max_cost_r:
                cap_r = min(nat_risk, HARD_MAX_SL_USD)
                sl_c = entry - d15 * cap_r
                out["M1"]["triggered"] = {
                    "setup": "M1", "dir": d15, "entry": entry, "sl": sl_c, "tp2": entry + d15 * tracker_cfg.m1_rr * cap_r,
                    "warn_edge": round(bl_now if d15 == 1 else bh_now, 2),
                    "entry_reason": f"Breakout Base {bl_now:.2f}–{bh_now:.2f} searah H4 {h4_txt}, body {body_r*100:.0f}%.",
                    "invalidation": f"SL maks ${HARD_MAX_SL_USD:.0f} ({sl_c:.2f}) • Lock +0.15R di +0.60R • Peringatan jika M15 close tembus {bl_now if d15==1 else bh_now:.2f}.",
                }
        elif (h4_b == 1 and e20_15 > e50_15) or (h4_b == -1 and e20_15 < e50_15):
            d_aba = h4_b
            trig_lvl = bh_now if d_aba == 1 else bl_now
            inv_lvl = bl_now if d_aba == 1 else bh_now
            out["M1"]["detail"] = f"ABA-ABA {'BUY' if d_aba==1 else 'SELL'} {'>' if d_aba==1 else '<'} {trig_lvl:.2f}"
            out["M1"]["aba"] = {
                "setup": "M1", "name": ALL_TRIGGER_NAMES["M1"], "direction": "BUY" if d_aba == 1 else "SELL",
                "zone": f"{bl_now:.2f}–{bh_now:.2f}",
                "reason": f"Base M15 {bl_now:.2f}–{bh_now:.2f} searah H4 {h4_txt} & M15 EMA50/200.",
                "trigger": f"M15 close menembus {trig_lvl:.2f} (body ≥55%).",
                "invalidation": f"BATAL jika M15 close menembus luar base ({'<' if d_aba==1 else '>'} {inv_lvl:.2f}) atau tren H4 berubah.",
            }

    # M3 (FVG Pullback M15)
    fvgs: list[dict[str, Any]] = []
    for k in range(3, len(df15) - 1):
        ak = float(atr15[k])
        if lo15[k] > hi15[k - 2] and (lo15[k] - hi15[k - 2]) >= tracker_cfg.m3_min_gap_atr * ak and cl15[k - 1] > op15[k - 1]:
            fvgs.append({"dir": 1, "top": float(lo15[k]), "bot": float(hi15[k - 2]), "born": k})
        elif hi15[k] < lo15[k - 2] and (lo15[k - 2] - hi15[k]) >= tracker_cfg.m3_min_gap_atr * ak and cl15[k - 1] < op15[k - 1]:
            fvgs.append({"dir": -1, "top": float(lo15[k - 2]), "bot": float(hi15[k]), "born": k})
        alive = []
        for f in fvgs:
            if (k - f["born"]) > tracker_cfg.m3_max_age_bars:
                continue
            if f["dir"] == 1 and lo15[k] < f["bot"] - 0.1 * ak:
                continue
            if f["dir"] == -1 and hi15[k] > f["top"] + 0.1 * ak:
                continue
            alive.append(f)
        fvgs = alive
    if fvgs and sp <= tracker_cfg.max_spread and dw != 6:
        f = fvgs[-1]
        fd = int(f["dir"]); ftop, fbot = float(f["top"]), float(f["bot"])
        fvg_zone = {"direction": "BUY" if fd == 1 else "SELL", "top": round(ftop, 2), "bot": round(fbot, 2), "age": int(sig_i - f["born"])}
        ema_ok = (fd == 1 and e20_15 > e50_15) or (fd == -1 and e20_15 < e50_15)
        ms_ok = (not tracker_cfg.m3_require_ms) or (ms_now == fd)
        if ema_ok and ms_ok:
            touched = (fd == 1 and float(r15["low"]) <= ftop and float(r15["close"]) > fbot and float(r15["close"]) > float(r15["open"])) or (
                fd == -1 and float(r15["high"]) >= fbot and float(r15["close"]) < ftop and float(r15["close"]) < float(r15["open"])
            )
            if touched:
                entry = price + fd * tracker_cfg.slippage
                sl_f = (fbot - 0.25 * a15 - sp) if fd == 1 else (ftop + 0.25 * a15 + sp)
                nat_risk = fd * (entry - sl_f)
                if 0.5 * a15 <= nat_risk <= tracker_cfg.m3_max_risk_atr * a15 and nat_risk <= tracker_cfg.m3_max_sl_usd and (sp + tracker_cfg.slippage) / nat_risk <= tracker_cfg.m3_max_cost_r:
                    cap_r = min(nat_risk, HARD_MAX_SL_USD)
                    sl_c = entry - fd * cap_r
                    out["M3"]["triggered"] = {
                        "setup": "M3", "dir": fd, "entry": entry, "sl": sl_c, "tp2": entry + fd * tracker_cfg.m3_rr * cap_r,
                        "warn_edge": round(fbot if fd == 1 else ftop, 2),
                        "entry_reason": f"Retest FVG M15 {fbot:.2f}–{ftop:.2f} searah MS {ms_txt}.",
                        "invalidation": f"SL maks ${HARD_MAX_SL_USD:.0f} ({sl_c:.2f}) • Lock +0.15R di +0.60R • Peringatan jika M15 close tembus {fbot if fd==1 else ftop:.2f}.",
                    }
            else:
                out["M3"]["detail"] = f"ABA-ABA {'BUY' if fd==1 else 'SELL'} FVG {fbot:.2f}–{ftop:.2f}"
                out["M3"]["aba"] = {
                    "setup": "M3", "name": ALL_TRIGGER_NAMES["M3"], "direction": "BUY" if fd == 1 else "SELL",
                    "zone": f"{fbot:.2f}–{ftop:.2f}",
                    "reason": f"FVG M15 {fbot:.2f}–{ftop:.2f} searah MS {ms_txt} menunggu retest.",
                    "trigger": f"M15 masuk zona & close memantul searah {'BUY' if fd==1 else 'SELL'}.",
                    "invalidation": f"BATAL jika M15 close menembus penuh {'<' if fd==1 else '>'} {fbot if fd==1 else ftop:.2f}.",
                }

    # M4 (SNR Bounce H4)
    snr_h1 = _get_snr_pivots(df_h1_raw.iloc[-160:], 3, 1)
    snr_h4 = _get_snr_pivots(df_h4_raw.iloc[-120:], 3, 4)
    cutoff = ts - pd.Timedelta(hours=120)
    sup_lvls = [lv for av, d_p, lv in snr_h1 + snr_h4 if d_p == 1 and av >= cutoff]
    res_lvls = [lv for av, d_p, lv in snr_h1 + snr_h4 if d_p == -1 and av >= cutoff]
    if res_lvls:
        c_res = [x for x in res_lvls if x >= price - 1.5]
        near_res = round(min(c_res, key=lambda x: abs(x - price)), 2) if c_res else round(min(res_lvls, key=lambda x: abs(x - price)), 2)
    if sup_lvls:
        c_sup = [x for x in sup_lvls if x <= price + 1.5]
        near_sup = round(min(c_sup, key=lambda x: abs(x - price)), 2) if c_sup else round(min(sup_lvls, key=lambda x: abs(x - price)), 2)
    if h4_b != 0 and sp <= tracker_cfg.max_spread and dw != 6:
        tol = tracker_cfg.m4_tol
        lv = near_sup if h4_b == 1 else near_res
        if lv is not None and abs(price - lv) <= max(tracker_cfg.m4_max_entry_dist + 3.0, 5.0):
            touch = (h4_b == 1 and float(r15["low"]) <= lv + tol and float(r15["close"]) > lv and float(r15["close"]) > float(r15["open"])) or (
                h4_b == -1 and float(r15["high"]) >= lv - tol and float(r15["close"]) < lv and float(r15["close"]) < float(r15["open"])
            )
            if touch and abs(float(r15["close"]) - lv) <= tracker_cfg.m4_max_entry_dist:
                cap_r = min(tracker_cfg.m4_sl_usd, HARD_MAX_SL_USD)
                sl_c = price - h4_b * cap_r
                out["M4"]["triggered"] = {
                    "setup": "M4", "dir": h4_b, "entry": price, "sl": sl_c, "tp2": price + h4_b * tracker_cfg.m4_rr * cap_r,
                    "warn_edge": round(lv - tol if h4_b == 1 else lv + tol, 2),
                    "entry_reason": f"Pantulan {'Support' if h4_b==1 else 'Resistance'} {lv:.2f} (±${tol:.2f}) searah H4 {h4_txt}.",
                    "invalidation": f"SL maks ${HARD_MAX_SL_USD:.0f} ({sl_c:.2f}) • Lock +0.15R di +0.60R • Peringatan jika M15 close tembus {lv - tol if h4_b==1 else lv + tol:.2f}.",
                }
            else:
                z_lbl = f"{lv - tol:.2f}–{lv + tol:.2f}"
                out["M4"]["detail"] = f"ABA-ABA {'BUY' if h4_b==1 else 'SELL'} SNR {z_lbl}"
                out["M4"]["aba"] = {
                    "setup": "M4", "name": ALL_TRIGGER_NAMES["M4"], "direction": "BUY" if h4_b == 1 else "SELL",
                    "zone": z_lbl,
                    "reason": f"Mengikuti tren H4 {h4_txt} di level {'Support' if h4_b==1 else 'Resistance'} {lv:.2f}.",
                    "trigger": f"M15 menyentuh {z_lbl} & close memantul searah H4.",
                    "invalidation": f"BATAL jika M15 close menembus keluar zona {z_lbl}.",
                }

    meta = {
        "regime": regime,
        "h4_txt": h4_txt,
        "ms_txt": ms_txt,
        "spread": round(sp, 3),
        "price": price,
        "ts": ts,
        "bh_now": round(bh_now, 2),
        "bl_now": round(bl_now, 2),
        "near_res": near_res,
        "near_sup": near_sup,
        "fvg_zone": fvg_zone,
    }
    return out, meta


class LiveFiveBrainTracker:
    """Real-time 5 Otak Besar (C3 HARD-CAP SL <= $10.00) tracker with 10s alerts."""

    def __init__(self, cfg: TripleConfig = TRIPLE_CFG) -> None:
        self.cfg = cfg
        _apply_one_time_live_reset()
        self._brains: dict[str, dict[str, Any] | None] = _load_brain_slots()
        self._last_dir_ts: dict[str, dict[int, int]] = {bid: {1: 0, -1: 0} for bid in BRAIN_IDS}
        self._prev_aba: dict[str, dict[str, Any] | None] = {bid: None for bid in BRAIN_IDS}
        self._aba_miss_since: dict[str, float | None] = {bid: None for bid in BRAIN_IDS}
        self._warned_ids: set[str] = set()
        self._recent_alerts: list[dict[str, Any]] = []
        self._alert_seq: int = 0
        self._recent_signals: list[tuple[int, str, int]] = []  # (ts_s, brain_id, dir)
        self._cancel_cooldown: dict[str, float] = {}
        self._last_msgs: dict[str, str] = {}

    def _emit_alert(self, kind: str, brain: str, title: str, reason: str) -> None:
        now = int(time.time())
        self._alert_seq += 1
        self._recent_alerts.append({
            "id": f"{kind}-{brain}-{now}-{self._alert_seq}",
            "kind": kind,  # ABA_CANCEL | RUNNING_WARN | LOCK | CLOSE
            "brain": brain,
            "title": title,
            "reason": reason,
            "ts": now,
        })
        # Keep only alerts from last 25s (clients auto-dismiss at 10s)
        self._recent_alerts = [a for a in self._recent_alerts if (now - a["ts"]) <= 25][-12:]

    def _emit_cancel_throttled(self, key: str, brain: str, title: str, reason: str, cooldown_s: float = 45.0) -> None:
        now = time.time()
        if now - self._cancel_cooldown.get(key, 0.0) < cooldown_s:
            return
        self._cancel_cooldown[key] = now
        self._emit_alert("ABA_CANCEL", brain, title, reason)

    def reset_running(self) -> None:
        self._brains = {bid: None for bid in BRAIN_IDS}
        _save_brain_slots(self._brains)

    def close_slot(self, brain_id: str, exit_price: float) -> dict[str, Any] | None:
        key = brain_id.strip().upper()
        if key not in self._brains:
            return None
        r = self._brains[key]
        if r is None:
            return None
        d = int(r["dir"])
        risk = max(float(r["risk"]), 1e-6)
        pnl_r = d * (float(exit_price) - float(r["entry"])) / risk
        outcome = "MANUAL_WIN" if pnl_r > 0 else "MANUAL_LOSS"
        now_dt = datetime.now(timezone.utc)
        trig_sid = r.get("trigger_setup", key)
        _append_live_trade({
            "timestamp": int(now_dt.timestamp()),
            "time_iso": r.get("entry_time_iso", now_dt.isoformat()),
            "exit_time_iso": now_dt.isoformat(),
            "year": int(now_dt.year),
            "setup": key,
            "trigger_setup": trig_sid,
            "setup_type": f"{BRAIN_NAMES[key]} ({trig_sid})",
            "brain": key,
            "direction": "BUY" if d == 1 else "SELL",
            "timeframe": r.get("timeframe", "5m"),
            "entry": round(float(r["entry"]), 2),
            "sl": round(float(r["sl"]), 2),
            "tp1": round(float(r["lock_trigger"]), 2),
            "tp2": round(float(r["tp2"]), 2),
            "outcome": outcome,
            "win": 1 if pnl_r > 0 else 0,
            "pnl_r": round(float(pnl_r), 3),
            "confluence": int(r.get("confluence", 1)),
            "sl_usd": round(risk, 2),
            "entry_reason": r.get("entry_reason", ""),
        })
        self._last_msgs[key] = f"{key} ({trig_sid}) {'BUY' if d==1 else 'SELL'} ditutup manual @ {float(exit_price):.2f} ({pnl_r:+.2f}R)."
        self._emit_alert("CLOSE", key, f"{BRAIN_NAMES[key]} Ditutup Manual", f"Exit @ {float(exit_price):.2f} ({pnl_r:+.2f}R)")
        self._brains[key] = None
        _save_brain_slots(self._brains)
        return {
            "status": "ok",
            "setup": key,
            "trigger_setup": trig_sid,
            "direction": "BUY" if d == 1 else "SELL",
            "exit_price": round(float(exit_price), 2),
            "outcome": outcome,
            "pnl_r": round(float(pnl_r), 3),
        }

    def _causal_confluence(self, now_s: int, bid: str, zd: int) -> int:
        self._recent_signals = [x for x in self._recent_signals if (now_s - x[0]) <= CONFLUENCE_WINDOW_SEC]
        brains = {bid}
        for ts_x, bx, dx in self._recent_signals:
            if dx == zd and (now_s - ts_x) <= CONFLUENCE_WINDOW_SEC:
                brains.add(bx)
        for obid, rec in self._brains.items():
            if rec is not None and int(rec["dir"]) == zd:
                brains.add(obid)
        return len(brains)

    def _open_brain(self, bid: str, trig: dict[str, Any], now_s: int) -> None:
        d = int(trig["dir"])
        entry = float(trig["entry"])
        raw_sl = float(trig["sl"])
        nat_risk = max(d * (entry - raw_sl), 1e-6)
        risk = min(nat_risk, HARD_MAX_SL_USD)
        sl = entry - d * risk
        rr = 3.0
        tp2 = entry + d * rr * risk
        trig_sid = str(trig.get("setup", bid))
        tf = "15m" if trig_sid in M15_TF_SETUPS else "5m"
        conf = self._causal_confluence(now_s, bid, d)
        warn_edge = trig.get("warn_edge")
        if warn_edge is None:
            import re
            rsn = str(trig.get("entry_reason", ""))
            m_rng = re.search(r"(\d{3,5}\.\d{2})\s*[–—-]\s*(\d{3,5}\.\d{2})", rsn)
            if m_rng:
                a_v, b_v = float(m_rng.group(1)), float(m_rng.group(2))
                warn_edge = min(a_v, b_v) if d == 1 else max(a_v, b_v)
            else:
                m_lv = re.search(r"~(\d{3,5}\.\d{2})", rsn)
                if m_lv:
                    warn_edge = float(m_lv.group(1))
        self._recent_signals.append((now_s, bid, d))
        self._last_dir_ts[bid][d] = now_s
        self._brains[bid] = {
            "brain": bid,
            "setup": bid,
            "trigger_setup": trig_sid,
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
            "tp2": tp2,
            "rr": rr,
            "confluence": conf,
            "warn_edge": warn_edge,
            "warning": None,
            "entry_time_iso": datetime.now(timezone.utc).isoformat(),
            "invalidation": trig.get("invalidation", ""),
            "entry_reason": f"[{trig_sid}] {trig.get('entry_reason', '')}",
        }
        _save_brain_slots(self._brains)

    def _update_running(self, bid: str, price: float, ts_year: int, iso: str, df_m5_raw: pd.DataFrame, df_m15_raw: pd.DataFrame) -> None:
        r = self._brains[bid]
        if r is None:
            return
        d = int(r["dir"])
        if abs(price - r["entry"]) > 100.0:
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
            r["warning"] = None
            msg = f"{bid} ({r['trigger_setup']}) LOCKED! Profit terkunci di {r['lock_price']:.2f} (+{r['lock_val_r']:.2f}R)."
            self._last_msgs[bid] = msg
            self._emit_alert("LOCK", bid, f"{BRAIN_NAMES[bid]} Profit Lock", msg)
            _save_brain_slots(self._brains)

        if closed_outcome is not None:
            exit_p = r["tp2"] if closed_outcome == "WIN_TP" else r["cur_sl"]
            pnl_r = d * (exit_p - r["entry"]) / r["risk"]
            trig_sid = r.get("trigger_setup", bid)
            _append_live_trade({
                "timestamp": int(datetime.now(timezone.utc).timestamp()),
                "time_iso": r.get("entry_time_iso", iso),
                "exit_time_iso": datetime.now(timezone.utc).isoformat(),
                "year": ts_year,
                "setup": bid,
                "trigger_setup": trig_sid,
                "setup_type": f"{BRAIN_NAMES[bid]} ({trig_sid})",
                "brain": bid,
                "direction": "BUY" if d == 1 else "SELL",
                "timeframe": r.get("timeframe", "5m"),
                "entry": round(float(r["entry"]), 2),
                "sl": round(float(r["sl"]), 2),
                "tp1": round(float(r["lock_trigger"]), 2),
                "tp2": round(float(r["tp2"]), 2),
                "outcome": closed_outcome,
                "win": 1 if pnl_r > 0 else 0,
                "pnl_r": round(float(pnl_r), 3),
                "confluence": int(r.get("confluence", 1)),
                "sl_usd": round(float(r["risk"]), 2),
                "entry_reason": r.get("entry_reason", ""),
            })
            lbl = "TP HIT!" if closed_outcome == "WIN_TP" else ("PROFIT LOCK (+0.15R)" if closed_outcome == "WIN_LOCK" else "STOP LOSS.")
            self._last_msgs[bid] = f"{bid} ({trig_sid}) {'BUY' if d==1 else 'SELL'} selesai: {lbl}"
            self._emit_alert("CLOSE", bid, f"{BRAIN_NAMES[bid]} Selesai", f"{lbl} ({pnl_r:+.2f}R)")
            self._brains[bid] = None
            _save_brain_slots(self._brains)
            return

        # Non-auto-cut RUNNING weakening warning (only before profit-lock triggers!)
        if not r["lock_active"]:
            df_ref = df_m15_raw if r.get("timeframe") == "15m" else df_m5_raw
            if df_ref is not None and len(df_ref) >= 16:
                cl_last = float(df_ref["close"].iloc[-2])
                atr_last = float(_atr14(df_ref.iloc[-30:]).iloc[-2])
                float_r = d * (cl_last - float(r["entry"])) / float(r["risk"])
                warn_reason: str | None = None
                edge = r.get("warn_edge")
                if edge is not None:
                    e_val = float(edge)
                    if bid == "B5":
                        if (d == 1 and cl_last < e_val - 0.50 * atr_last) or (d == -1 and cl_last > e_val + 0.50 * atr_last):
                            warn_reason = f"Close {r['timeframe'].upper()} ({cl_last:.2f}) balik ≥0.50 ATR ke dalam garis/zona ({e_val:.2f}) — indikasi false breakout."
                    else:
                        if (d == 1 and cl_last < e_val - 0.25 * atr_last) or (d == -1 and cl_last > e_val + 0.25 * atr_last):
                            warn_reason = f"Close {r['timeframe'].upper()} ({cl_last:.2f}) menembus batas invalidasi ({e_val:.2f})."
                if warn_reason is None and float_r <= -0.75:
                    warn_reason = f"Floating mendekati SL ({float_r:+.2f}R, close {cl_last:.2f})."

                if warn_reason is not None:
                    r["warning"] = warn_reason
                    wkey = f"{bid}-{r.get('entry_time_iso', '')}-{warn_reason[:24]}"
                    if wkey not in self._warned_ids:
                        self._warned_ids.add(wkey)
                        self._emit_alert(
                            "RUNNING_WARN",
                            bid,
                            f"Peringatan {BRAIN_NAMES[bid]} Melemah",
                            f"{warn_reason} Tidak di-cut otomatis — gunakan Tutup Layer jika mau keluar lebih awal.",
                        )
                else:
                    r["warning"] = None

    def _serialize_brain(self, bid: str, price: float, aba: dict[str, Any] | None, detail: str, now_s: int, spread: float = 0.20) -> dict[str, Any]:
        r = self._brains[bid]
        if r is not None:
            d = int(r["dir"])
            pnl_usd = d * (price - r["entry"])
            pnl_r = pnl_usd / r["risk"]
            conf_val = int(r.get("confluence", 1))
            cost_r_live = (float(spread) + self.cfg.slippage) / max(float(r["risk"]), 0.1)
            r_tier, r_reason, r_score = _compute_risk_tier(conf_val, now_s, cost_r_live, warning=r.get("warning"), is_est=False)
            lock_txt = (
                f"LOCKED +{r['lock_val_r']:.2f}R @ {r['lock_price']:.2f}"
                if r["lock_active"]
                else f"Lock di {r['lock_trigger']:.2f} (+{r['lock_trig_r']:.2f}R)"
            )
            return {
                "id": bid,
                "name": BRAIN_NAMES[bid],
                "brain": bid,
                "members": BRAIN_DESC[bid],
                "trigger_setup": r.get("trigger_setup", bid),
                "timeframe": r.get("timeframe", "5m"),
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
                "confluence": conf_val,
                "risk_tier": r_tier,
                "risk_reason": r_reason,
                "risk_score": r_score,
                "warning": r.get("warning"),
                "entry_reason": r.get("entry_reason", ""),
                "invalidation": r.get("invalidation", ""),
                "aba_aba": None,
                "detail": f"RUNNING {'BUY' if d==1 else 'SELL'} ({pnl_usd:+.2f}$ | {pnl_r:+.2f}R) • {lock_txt}",
            }
        if aba is not None:
            zd = 1 if aba["direction"] == "BUY" else -1
            conf = self._causal_confluence(now_s, bid, zd)
            cost_r_est = (float(spread) + self.cfg.slippage) / 8.5
            r_tier, r_reason, r_score = _compute_risk_tier(conf, now_s, cost_r_est, warning=None, is_est=True)
            return {
                "id": bid,
                "name": BRAIN_NAMES[bid],
                "brain": bid,
                "members": BRAIN_DESC[bid],
                "trigger_setup": aba.get("setup"),
                "timeframe": "15m" if aba.get("setup") in M15_TF_SETUPS else "5m",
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
                "confluence": conf,
                "risk_tier": r_tier,
                "risk_reason": r_reason,
                "risk_score": r_score,
                "warning": None,
                "entry_reason": aba.get("reason", ""),
                "invalidation": aba.get("invalidation", ""),
                "aba_aba": aba,
                "detail": detail,
            }
        return {
            "id": bid,
            "name": BRAIN_NAMES[bid],
            "brain": bid,
            "members": BRAIN_DESC[bid],
            "trigger_setup": None,
            "timeframe": "5m/15m",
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
            "confluence": 0,
            "risk_tier": None,
            "risk_reason": "",
            "risk_score": None,
            "warning": None,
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
        m15_cands, meta = _compute_m15_candidates_live(self.cfg, df_m15_raw, df_h1_raw, df_h4_raw)
        price = float(meta["price"])
        ts = meta["ts"]
        ts_int = int(ts.timestamp())
        iso = ts.isoformat()
        hr = int(ts.hour)
        dw = int(ts.dayofweek)
        sess_label = "ASIA" if hr < 7 else ("LONDON" if hr < 12 else ("OVERLAP" if hr < 17 else "LATE_NY"))
        now_s = int(time.time())

        # 1) Always update active RUNNING brains first
        for bid in BRAIN_IDS:
            if self._brains[bid] is not None:
                self._update_running(bid, price, int(ts.year), iso, df_m5_raw, df_m15_raw)

        # 2) Global entry pauses (News ±30m USD High-Impact or Sunday UTC)
        news_blocked = bool(news_guard and news_guard.get("blocked"))
        open_monday_blocked = (dw == 6)
        entry_pause_reason: str | None = None
        if news_blocked:
            ae = (news_guard or {}).get("active_event") or {}
            entry_pause_reason = f"PAUSE NEWS: {ae.get('title', 'USD High-Impact')} (buka {ae.get('resume_wib', '')} WIB)"
        elif open_monday_blocked:
            entry_pause_reason = "Libur open awal pekan (Minggu UTC) — entry dibuka 00:00 UTC."

        # 3) Gather M5 candidates + Flag/Pennant + IFVG15
        m5_eval: dict[str, Any] | None = None
        if df_m30_raw is not None and not df_m30_raw.empty and len(df_m5_raw) >= 120:
            m5_eval = evaluate_m5_brain_live(
                df_m5_raw, df_m15_raw, df_m30_raw, df_h1_raw, df_h4_raw,
                slippage=self.cfg.slippage, max_spread=self.cfg.m5_max_spread,
                max_cost_r=self.cfg.m5_max_cost_r, tp_rr=self.cfg.m5_rr,
            )
        fp_trig, fp_aba, fp_det = _eval_fp_live(df_m5_raw, df_h4_raw)
        ifvg_trig, ifvg_aba, ifvg_det = _scan_ifvg15_state(df_m15_raw, df_h4_raw)

        # Precompute fresh H1/H4 SnD zones for NO_OPP < 0.5R filter
        z_h1 = build_htf_snd_zones(df_h1_raw.iloc[-180:], 60, k=3, max_age_bars=50, max_width_atr=2.0)
        z_h4 = build_htf_snd_zones(df_h4_raw.iloc[-180:], 240, k=3, max_age_bars=40, max_width_atr=2.0)
        active_snd = [z for z in (z_h1 + z_h4) if z[0] <= ts_int <= z[4]][-40:]

        # Build per-brain candidate map
        raw_cands: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None, str]] = {}
        for sid in ("M1", "M3", "M4"):
            d = m15_cands[sid]
            raw_cands[sid] = (d["triggered"], d["aba"], d["detail"])
        for sid in M5_SETUP_IDS:
            if m5_eval is not None:
                sd = m5_eval["slots"][sid]
                raw_cands[sid] = (sd["triggered"], sd["aba"], sd["detail"])
            else:
                raw_cands[sid] = (None, None, "Data M30 belum tersedia")
        raw_cands["FP"] = (fp_trig, fp_aba, fp_det)
        raw_cands["IFVG15"] = (ifvg_trig, ifvg_aba, ifvg_det)

        def check_c3(sid: str, trig: dict[str, Any]) -> str | None:
            """Return rejection reason if C3 filter blocks trigger, else None."""
            zd = int(trig["dir"])
            entry = float(trig["entry"])
            risk = max(zd * (entry - float(trig["sl"])), 1e-6)
            if sid in NO_OPP_SETUPS:
                opp_msg = _opp_snd_reason(active_snd, zd, entry, risk)
                if opp_msg:
                    return opp_msg
            if sid in H4_EMA200_SETUPS:
                has_b, ok = _ema_stack_ok(df_h4_raw, zd)
                if has_b and not ok:
                    return f"Filter H4 EMA50/200 belum searah {'BUY' if zd==1 else 'SELL'}."
            if sid in H1_EMA200_SETUPS:
                has_b, ok = _ema_stack_ok(df_h1_raw, zd)
                if has_b and not ok:
                    return f"Filter H1 EMA50/200 belum searah {'BUY' if zd==1 else 'SELL'}."
            if sid in M15_EMA200_SETUPS:
                has_b, ok = _ema_stack_ok(df_m15_raw, zd)
                if has_b and not ok:
                    return f"Filter M15 EMA50/200 belum searah {'BUY' if zd==1 else 'SELL'}."
            if sid in BODY60_SETUPS or sid in EXT25_SETUPS:
                df_ref = df_m15_raw if sid in M15_TF_SETUPS else df_m5_raw
                if df_ref is not None and len(df_ref) >= 2:
                    rr = df_ref.iloc[-2]
                    br, ext = _bar_quality(float(rr["open"]), float(rr["high"]), float(rr["low"]), float(rr["close"]), zd)
                    if sid in BODY60_SETUPS and br < 0.60:
                        return f"Body candle sinyal kurang penuh ({br*100:.0f}% < 60%)."
                    if sid in EXT25_SETUPS and ext > 0.25:
                        return f"Close kurang tajam di ujung 25% candle ({ext*100:.0f}% > 25%)."
            return None

        # 4) Evaluate each of the 5 Super-Brains
        brains_out: list[dict[str, Any]] = []
        for bid in BRAIN_IDS:
            members = BRAIN_MEMBERS[bid]
            chosen_aba: dict[str, Any] | None = None
            chosen_detail = f"Memantau {BRAIN_DESC[bid]}"
            filter_block_msg: str | None = None

            if entry_pause_reason is None and self._brains[bid] is None:
                opened = False
                for sid in members:
                    trig, aba, det = raw_cands[sid]
                    if trig is not None:
                        zd = int(trig["dir"])
                        if (ts_int - self._last_dir_ts[bid][zd]) <= DEDUP_WINDOW_SEC:
                            filter_block_msg = f"{sid} ditahan cooldown 30 mnt searah di {bid}."
                            continue
                        rej = check_c3(sid, trig)
                        if rej is not None:
                            filter_block_msg = f"{sid} batal karena filter C3: {rej}"
                            self._emit_cancel_throttled(f"filt-{bid}-{sid}", bid, f"{BRAIN_NAMES[bid]} ({sid}) Gagal Entry", f"Karena {rej[0].lower()}{rej[1:]}" if rej else "Karena tidak lolos filter C3.")
                            continue
                        trig_copy = dict(trig)
                        trig_copy["setup"] = sid
                        self._open_brain(bid, trig_copy, ts_int)
                        opened = True
                        break
                    if chosen_aba is None and aba is not None:
                        chosen_aba = aba
                        chosen_detail = det
                if not opened and filter_block_msg and chosen_aba is None:
                    chosen_detail = filter_block_msg
            elif entry_pause_reason is not None and self._brains[bid] is None:
                chosen_detail = entry_pause_reason

            # Detect ABA-ABA -> WAIT cancellation with 15s anti-flicker debounce & honest reason!
            now_f = time.time()
            prev_a = self._prev_aba[bid]
            if self._brains[bid] is not None:
                self._prev_aba[bid] = None
                self._aba_miss_since[bid] = None
                self._recent_alerts = [a for a in self._recent_alerts if not (a["kind"] == "ABA_CANCEL" and a["brain"] == bid)]
            elif chosen_aba is not None:
                self._prev_aba[bid] = chosen_aba
                self._aba_miss_since[bid] = None
                # Remove any stale cancel alert if ABA-ABA is active again
                self._recent_alerts = [a for a in self._recent_alerts if not (a["kind"] == "ABA_CANCEL" and a["brain"] == bid)]
            elif prev_a is not None:
                explicit_why = filter_block_msg or entry_pause_reason
                if explicit_why:
                    msg_why = explicit_why if explicit_why.lower().startswith("karena") else f"Karena {explicit_why}"
                    self._emit_cancel_throttled(
                        f"aba-{bid}-{prev_a.get('setup', '')}",
                        bid,
                        f"ABA-ABA {BRAIN_NAMES[bid]} Batal",
                        msg_why,
                        cooldown_s=30.0,
                    )
                    self._prev_aba[bid] = None
                    self._aba_miss_since[bid] = None
                else:
                    if self._aba_miss_since[bid] is None:
                        self._aba_miss_since[bid] = now_f
                    elif (now_f - self._aba_miss_since[bid]) >= 15.0:
                        z_txt = str(prev_a.get("zone", "")).strip()
                        why = (
                            f"Karena harga ({price:.2f}) menjauh / kondisi zona {z_txt} ({prev_a.get('setup', '')}) sudah tidak terpenuhi selama >15 detik."
                            if z_txt
                            else f"Karena kondisi setup {prev_a.get('setup', '')} sudah tidak terpenuhi selama >15 detik."
                        )
                        self._emit_cancel_throttled(
                            f"aba-{bid}-{prev_a.get('setup', '')}",
                            bid,
                            f"ABA-ABA {BRAIN_NAMES[bid]} Batal",
                            why,
                            cooldown_s=60.0,
                        )
                        self._prev_aba[bid] = None
                        self._aba_miss_since[bid] = None
            brains_out.append(self._serialize_brain(bid, price, chosen_aba, chosen_detail, ts_int, spread=float(meta["spread"])))

        # Prune alerts older than 20s and hide stale ABA_CANCEL for currently active brains
        now_wall = int(time.time())
        active_brain_ids = {s["id"] for s in brains_out if s["status"] in ("ABA_ABA", "RUNNING")}
        fresh_alerts = [
            a for a in self._recent_alerts
            if (now_wall - a["ts"]) <= 20 and not (a["kind"] == "ABA_CANCEL" and a["brain"] in active_brain_ids)
        ]

        common_levels = {
            "regime": meta["regime"],
            "session": sess_label,
            "h4_bias": f"{meta['h4_txt']} • MS {meta['ms_txt']}",
            "four_tf_label": m5_eval["four_tf_label"] if m5_eval else f"H4:{meta['h4_txt']}",
            "spread": meta["spread"],
            "max_spread": self.cfg.max_spread,
            "base_high": meta["bh_now"],
            "base_low": meta["bl_now"],
            "base_m5_high": m5_eval["base_m5_high"] if m5_eval else None,
            "base_m5_low": m5_eval["base_m5_low"] if m5_eval else None,
            "supply_zone": {"proximal": meta["near_res"], "distal": round(meta["near_res"] + self.cfg.m4_tol, 2), "score": 1} if meta["near_res"] is not None else None,
            "demand_zone": {"proximal": meta["near_sup"], "distal": round(meta["near_sup"] - self.cfg.m4_tol, 2), "score": 1} if meta["near_sup"] is not None else None,
            "fvg_zone": meta["fvg_zone"],
            "slots": brains_out,
            "alerts": fresh_alerts,
            "news_guard": news_guard,
            "open_monday_blocked": open_monday_blocked,
        }

        checks = [
            MethodCheck(name=s["name"], passed=(s["status"] == "RUNNING"), detail=s["detail"])
            for s in brains_out
        ]

        running_slots = [s for s in brains_out if s["status"] == "RUNNING"]
        aba_slots = [s for s in brains_out if s["status"] == "ABA_ABA"]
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
                    method_score=primary.get("confluence", len(running_slots)),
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
            else f"Sesi: {sess_label} | H4: {meta['h4_txt']} • MS: {meta['ms_txt']}. Memantau 5 Metode (SL maks $10)."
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


def _gen_fp_trades(d5: pd.DataFrame, max_sl: float = 12.0) -> list[dict[str, Any]]:
    op, hi, lo, cl = d5["open"].values, d5["high"].values, d5["low"].values, d5["close"].values
    atr, spr, h4b = d5["atr"].values, d5["spread"].values, d5["h4_b"].values
    dows, yrs = d5.index.day_of_week.values, d5.index.year.values
    ts_s = _to_unix_s(d5.index)
    out = []
    busy = -1
    for i in range(40, len(cl) - 4):
        if dows[i] == 6 or i <= busy:
            continue
        sig = _check_flag_pennant_at(op, hi, lo, cl, atr, spr, h4b, i, max_sl=max_sl, max_sp=0.30)
        if sig is None:
            continue
        dd = int(sig["dir"])
        ent = float(op[i + 1]) + dd * 0.10
        nat_risk = dd * (ent - sig["sl"])
        if not (2.0 <= nat_risk <= max_sl) or (float(spr[i]) + 0.10) / nat_risk > 0.05:
            continue
        out.append({
            "timestamp": int(ts_s[i]),
            "year": int(yrs[i]),
            "setup": "FP",
            "brain": "B1",
            "direction": "BUY" if dd == 1 else "SELL",
            "timeframe": "5m",
            "entry": ent,
            "sl": float(sig["sl"]),
            "entry_reason": f"{sig['kind']} M5 breakout {sig['zone_lo']:.2f}–{sig['zone_hi']:.2f} searah H4, body {sig['body_pct']:.0f}%",
        })
        busy = i + 8
    return out


def _gen_ifvg15_trades(d15: pd.DataFrame, max_sl: float = 15.0, max_age: int = 36) -> list[dict[str, Any]]:
    op, hi, lo, cl = d15["open"].values, d15["high"].values, d15["low"].values, d15["close"].values
    atr, spr, h4b = d15["atr"].values, d15["spread"].values, d15["h4_b"].values
    dows, yrs = d15.index.day_of_week.values, d15.index.year.values
    ts_s = _to_unix_s(d15.index)
    br = np.abs(cl - op) / np.maximum(hi - lo, 1e-9)
    fvgs: list[list[Any]] = []
    out = []
    busy = -1
    for i in range(25, len(cl) - 4):
        a = float(atr[i]); sp = float(spr[i])
        if lo[i] > hi[i - 2] and (lo[i] - hi[i - 2]) >= 0.25 * a and cl[i - 1] > op[i - 1] and br[i - 1] >= 0.55:
            fvgs.append([1, float(lo[i]), float(hi[i - 2]), i, False, -1, -1])
        elif hi[i] < lo[i - 2] and (lo[i - 2] - hi[i]) >= 0.25 * a and cl[i - 1] < op[i - 1] and br[i - 1] >= 0.55:
            fvgs.append([-1, float(lo[i - 2]), float(hi[i]), i, False, -1, -1])
        kept = []
        fired = False
        for f in fvgs:
            fd, zt, zb, bi, inv, ii, ti = f
            if not inv:
                if (i - bi) > max_age:
                    continue
                if (fd == 1 and cl[i] < zb - 0.1 * a and br[i] >= 0.50) or (fd == -1 and cl[i] > zt + 0.1 * a and br[i] >= 0.50):
                    f[4] = True; f[5] = i; f[6] = -1
                kept.append(f); continue
            zd = -fd
            if (i - ii) > max_age:
                continue
            if (zd == 1 and cl[i] < zb - 0.15 * a) or (zd == -1 and cl[i] > zt + 0.15 * a):
                continue
            if i > ii and ((zd == 1 and lo[i] <= zt) or (zd == -1 and hi[i] >= zb)) and ti == -1:
                ti = i; f[6] = i
            if not fired and ti != -1 and (i - ti) <= 3 and dows[i] != 6 and sp <= 0.30 and i > busy and int(h4b[i]) == zd:
                hit = ((zd == 1 and cl[i] > zt and cl[i] > op[i]) or (zd == -1 and cl[i] < zb and cl[i] < op[i])) and br[i] >= 0.55
                if hit:
                    ent = float(op[i + 1]) + zd * 0.10
                    sl_p = (min(zb, float(np.min(lo[ti : i + 1]))) - 0.2 * a - sp) if zd == 1 else (max(zt, float(np.max(hi[ti : i + 1]))) + 0.2 * a + sp)
                    nat_risk = zd * (ent - sl_p)
                    if 2.0 <= nat_risk <= max_sl and (sp + 0.10) / nat_risk <= 0.05:
                        out.append({
                            "timestamp": int(ts_s[i]),
                            "year": int(yrs[i]),
                            "setup": "IFVG15",
                            "brain": "B3",
                            "direction": "BUY" if zd == 1 else "SELL",
                            "timeframe": "15m",
                            "entry": ent,
                            "sl": sl_p,
                            "entry_reason": f"IFVG M15 flip {zb:.2f}–{zt:.2f} searah H4, body {br[i]*100:.0f}%",
                        })
                        busy = i + 8
                        fired = True
                        continue
            kept.append(f)
        fvgs = kept[-16:]
    return out


def backtest_five_brains(
    df_m1: pd.DataFrame,
    df_m5: pd.DataFrame,
    df_m15: pd.DataFrame,
    df_m30: pd.DataFrame,
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
    cfg: TripleConfig = TRIPLE_CFG,
    hard_sl_cap: float = HARD_MAX_SL_USD,
) -> dict[str, Any]:
    """Full dynamic 5-Brain C3 backtest executed on REAL M1 bars (amb ~ 0.0%).
    Enforces max 1 active position + 30-min same-dir dedup inside each Brain + hard_sl_cap.
    """
    import inspect
    from . import triple_edge as te_mod

    src = inspect.getsource(backtest_triple_edge).replace(
        'all_trades.sort(key=lambda t: t["timestamp"])',
        'all_trades.sort(key=lambda t: t["timestamp"]); return all_trades',
    )
    ns = dict(te_mod.__dict__)
    exec(src, ns)
    raw12 = ns["backtest_triple_edge"](df_m5, df_m15, df_h1, df_h4, cfg, df_m30_raw=df_m30)

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["atr"] = _atr14(d).clip(lower=0.2)
        d = d.join(_tf_bias_series(df_h4, "h4_b", False).reindex(d.index, method="ffill").fillna(0))
        return d

    d5, d15 = prep(df_m5), prep(df_m15)
    fp_list = _gen_fp_trades(d5, max_sl=12.0)
    ifvg_list = _gen_ifvg15_trades(d15, max_sl=15.0)
    raw_all = sorted(raw12 + fp_list + ifvg_list, key=lambda t: t["timestamp"])

    # Precompute causal filters
    z_h1 = build_htf_snd_zones(df_h1, 60, k=3, max_age_bars=50, max_width_atr=2.0)
    z_h4 = build_htf_snd_zones(df_h4, 240, k=3, max_age_bars=40, max_width_atr=2.0)
    z_all = sorted(z_h1 + z_h4, key=lambda x: x[0])

    def bmap(df: pd.DataFrame) -> dict[int, tuple[float, float, float]]:
        op, hi, lo, cl = df["open"].values, df["high"].values, df["low"].values, df["close"].values
        rng = np.maximum(hi - lo, 1e-9)
        br = np.abs(cl - op) / rng
        eb = (hi - cl) / rng
        es = (cl - lo) / rng
        ts = _to_unix_s(df.index)
        return {int(tt): (float(b), float(a), float(c)) for tt, b, a, c in zip(ts, br, eb, es)}

    bm5, bm15 = bmap(df_m5), bmap(df_m15)
    m15_ts = _to_unix_s(df_m15.index) + 900
    h1_ts = _to_unix_s(df_h1.index) + 3600
    h4_ts = _to_unix_s(df_h4.index) + 14400
    h4_e50, h4_e200 = _ema_arr(df_h4["close"], 50), _ema_arr(df_h4["close"], 200)
    h1_e50, h1_e200 = _ema_arr(df_h1["close"], 50), _ema_arr(df_h1["close"], 200)
    m15_e50, m15_e200 = _ema_arr(df_m15["close"], 50), _ema_arr(df_m15["close"], 200)

    # M1 arrays for exact dynamic execution
    ts1 = _to_unix_s(df_m1.index)
    op1, hi1, lo1, cl1 = df_m1["open"].values, df_m1["high"].values, df_m1["low"].values, df_m1["close"].values
    sp1 = df_m1["spread"].values if "spread" in df_m1.columns else np.full(len(cl1), 0.20)

    zptr = 0
    active_z: list[tuple[int, int, float, float, int]] = []
    brain_free_t: dict[str, int] = {b: -1 for b in BRAIN_IDS}
    brain_last_dir_t: dict[str, dict[int, int]] = {b: {1: -10**12, -1: -10**12} for b in BRAIN_IDS}
    recent_sigs: list[tuple[int, str, int]] = []
    trades_out: list[dict[str, Any]] = []

    for t in raw_all:
        sid = str(t["setup"])
        bid = SETUP_TO_BRAIN.get(sid)
        if bid is None:
            continue
        ts = int(t["timestamp"])
        while zptr < len(z_all) and z_all[zptr][0] <= ts:
            active_z.append(z_all[zptr]); zptr += 1
        active_z = [z for z in active_z if ts <= z[4]][-40:]

        zd = 1 if t["direction"] == "BUY" else -1
        # C3 filter checks (FP & IFVG15 already satisfy their own H4/body>=55% rules)
        if sid in NO_OPP_SETUPS:
            nat_risk_est = abs(float(t["entry"]) - float(t["sl"]))
            if _opp_snd_reason(active_z, zd, float(t["entry"]), nat_risk_est) is not None:
                continue
        if sid in BODY60_SETUPS or sid in EXT25_SETUPS:
            bs = (bm15 if sid in M15_TF_SETUPS else bm5).get(ts) or (1.0, 0.0, 0.0)
            br, ext = bs[0], (bs[1] if zd == 1 else bs[2])
            if sid in BODY60_SETUPS and br < 0.60:
                continue
            if sid in EXT25_SETUPS and ext > 0.25:
                continue
        if sid in H4_EMA200_SETUPS:
            i4 = int(np.searchsorted(h4_ts, ts, side="right")) - 1
            if not (i4 >= 200 and ((h4_e50[i4] > h4_e200[i4]) if zd == 1 else (h4_e50[i4] < h4_e200[i4]))):
                continue
        if sid in H1_EMA200_SETUPS:
            i1 = int(np.searchsorted(h1_ts, ts, side="right")) - 1
            if not (i1 >= 200 and ((h1_e50[i1] > h1_e200[i1]) if zd == 1 else (h1_e50[i1] < h1_e200[i1]))):
                continue
        if sid in M15_EMA200_SETUPS:
            i15 = int(np.searchsorted(m15_ts, ts, side="right")) - 1
            if not (i15 >= 200 and ((m15_e50[i15] > m15_e200[i15]) if zd == 1 else (m15_e50[i15] < m15_e200[i15]))):
                continue

        # Dynamic Brain slot & dedup check using real M1 exit timestamp!
        ent_t = ts + (900 if sid in M15_TF_SETUPS else 300)
        if ent_t < brain_free_t[bid]:
            continue
        if (ent_t - brain_last_dir_t[bid][zd]) <= DEDUP_WINDOW_SEC:
            continue

        idx = int(np.searchsorted(ts1, ent_t, side="left"))
        if idx >= len(cl1) - 2:
            continue
        ent = float(op1[idx]) + zd * cfg.slippage
        nat_sl = float(t["sl"])
        nat_risk = zd * (ent - nat_sl)
        if nat_risk <= 0.5:
            continue
        risk = min(nat_risk, hard_sl_cap)
        sl_p = ent - zd * risk
        tp_p = ent + zd * 3.0 * risk
        cost_r = (float(sp1[idx]) + cfg.slippage) / risk
        cur_sl = sl_p
        locked = False
        end_i = min(len(cl1), idx + 720)
        outcome = "TIME_LOSS"
        pnl_r = 0.0
        exit_i = end_i - 1
        for j in range(idx, end_i):
            hs = (lo1[j] <= cur_sl) if zd == 1 else (hi1[j] >= cur_sl)
            ht = (hi1[j] >= tp_p) if zd == 1 else (lo1[j] <= tp_p)
            if hs:
                pnl_r = zd * (cur_sl - ent) / risk - cost_r
                outcome = "WIN_LOCK" if (locked and pnl_r > 0) else "LOSS"
                exit_i = j
                break
            if ht:
                pnl_r = 3.0 - cost_r
                outcome = "WIN_TP"
                exit_i = j
                break
            if not locked:
                hl = (hi1[j] >= ent + cfg.lock_trig_r * risk) if zd == 1 else (lo1[j] <= ent - cfg.lock_trig_r * risk)
                if hl:
                    cur_sl = ent + zd * cfg.lock_val_r * risk
                    locked = True
        else:
            pnl_r = zd * (cl1[end_i - 1] - ent) / risk - cost_r
            outcome = "TIME_WIN" if pnl_r > 0 else "TIME_LOSS"

        brain_free_t[bid] = int(ts1[exit_i])
        brain_last_dir_t[bid][zd] = ent_t
        recent_sigs = [x for x in recent_sigs if (ent_t - x[0]) <= CONFLUENCE_WINDOW_SEC]
        conf_brains = {bid}
        for _, bx, dx in recent_sigs:
            if dx == zd:
                conf_brains.add(bx)
        recent_sigs.append((ent_t, bid, zd))

        r_tier, _, r_score = _compute_risk_tier(len(conf_brains), ent_t, cost_r)
        trades_out.append({
            "timestamp": ent_t,
            "time_iso": datetime.fromtimestamp(ent_t, tz=timezone.utc).isoformat(),
            "year": int(datetime.fromtimestamp(ent_t, tz=timezone.utc).year),
            "setup": bid,
            "trigger_setup": sid,
            "setup_type": f"{BRAIN_NAMES[bid]} ({sid})",
            "brain": bid,
            "direction": "BUY" if zd == 1 else "SELL",
            "timeframe": "15m" if sid in M15_TF_SETUPS else "5m",
            "entry": round(ent, 2),
            "sl": round(sl_p, 2),
            "tp1": round(ent + zd * cfg.lock_trig_r * risk, 2),
            "tp2": round(tp_p, 2),
            "outcome": outcome,
            "win": 1 if pnl_r > 0 else 0,
            "pnl_r": round(float(pnl_r), 3),
            "confluence": len(conf_brains),
            "risk_tier": r_tier,
            "risk_score": r_score,
            "sl_usd": round(risk, 2),
            "entry_reason": f"[{sid}] {t.get('entry_reason', '')}",
        })

    def _agg(sub: list[dict[str, Any]], days: int) -> dict[str, Any]:
        if not sub:
            return {"total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "profit_factor": 0.0, "net_r": 0.0, "expectancy_r": 0.0, "max_drawdown_r": 0.0, "trades_per_day": 0.0, "by_setup": [], "by_brain": [], "by_year": [], "by_confluence": [], "by_risk_tier": [], "trades": []}
        rs = np.array([t["pnl_r"] for t in sub], dtype=float)
        wins = sum(t["win"] for t in sub)
        gp, gl = float(rs[rs > 0].sum()), float(abs(rs[rs < 0].sum()))
        eq = np.cumsum(rs)
        dd = float(np.max(np.maximum.accumulate(eq) - eq))
        by_setup = []
        by_brain = []
        for bid in BRAIN_IDS:
            bsub = [t for t in sub if t["brain"] == bid]
            if not bsub:
                continue
            brs = np.array([t["pnl_r"] for t in bsub], dtype=float)
            bgp, bgl = float(brs[brs > 0].sum()), float(abs(brs[brs < 0].sum()))
            bw = sum(t["win"] for t in bsub)
            by_setup.append({
                "setup": bid, "name": BRAIN_NAMES[bid], "brain": bid, "members": BRAIN_DESC[bid],
                "trades": len(bsub), "wr": round(bw / len(bsub) * 100.0, 1),
                "net_r": round(float(brs.sum()), 2), "exp_r": round(float(brs.mean()), 3),
            })
            by_brain.append({
                "brain": bid, "name": BRAIN_NAMES[bid], "members": BRAIN_DESC[bid],
                "trades": len(bsub), "trades_per_day": round(len(bsub) / max(days, 1), 2),
                "wr": round(bw / len(bsub) * 100.0, 1),
                "pf": round(bgp / bgl, 2) if bgl > 0 else 99.0,
                "net_r": round(float(brs.sum()), 2), "exp_r": round(float(brs.mean()), 3),
                "avg_sl_usd": round(float(np.mean([t["sl_usd"] for t in bsub])), 2),
            })
        by_year = []
        for yr in sorted({t["year"] for t in sub}):
            ys = [t for t in sub if t["year"] == yr]
            by_year.append({"year": yr, "trades": len(ys), "wr": round(sum(t["win"] for t in ys) / len(ys) * 100.0, 1), "net_r": round(sum(t["pnl_r"] for t in ys), 2)})
        by_conf = []
        for lbl, cond in (("1/5 (Sendiri)", lambda c: c == 1), ("2/5 (Sepakat)", lambda c: c == 2), ("3+/5 (Kuat)", lambda c: c >= 3)):
            cs = [t for t in sub if cond(int(t.get("confluence", 1)))]
            if not cs:
                continue
            crs = np.array([t["pnl_r"] for t in cs], dtype=float)
            cgp, cgl = float(crs[crs > 0].sum()), float(abs(crs[crs < 0].sum()))
            by_conf.append({
                "tier": lbl, "trades": len(cs), "wr": round(sum(t["win"] for t in cs) / len(cs) * 100.0, 1),
                "pf": round(cgp / cgl, 2) if cgl > 0 else 99.0, "net_r": round(float(crs.sum()), 2), "exp_r": round(float(crs.mean()), 3),
            })
        by_risk = []
        for rkey, rlbl in (("LOW", "LOW RISK (3–5)"), ("MID", "MID RISK (2)"), ("HIGH", "HIGH RISK (0–1)")):
            rs_sub = [t for t in sub if t.get("risk_tier") == rkey]
            if not rs_sub:
                continue
            rrs = np.array([t["pnl_r"] for t in rs_sub], dtype=float)
            rgp, rgl = float(rrs[rrs > 0].sum()), float(abs(rrs[rrs < 0].sum()))
            by_risk.append({
                "tier": rkey, "label": rlbl, "trades": len(rs_sub),
                "wr": round(sum(t["win"] for t in rs_sub) / len(rs_sub) * 100.0, 1),
                "pf": round(rgp / rgl, 2) if rgl > 0 else 99.0,
                "net_r": round(float(rrs.sum()), 2), "exp_r": round(float(rrs.mean()), 3),
            })
        return {
            "total_trades": len(sub), "wins": wins, "losses": len(sub) - wins,
            "win_rate": round(wins / len(sub) * 100.0, 1),
            "profit_factor": round(gp / gl, 2) if gl > 0 else 99.0,
            "net_r": round(float(rs.sum()), 2), "expectancy_r": round(float(rs.mean()), 3),
            "max_drawdown_r": round(dd, 2), "trades_per_day": round(len(sub) / max(days, 1), 2),
            "avg_sl_usd": round(float(np.mean([t["sl_usd"] for t in sub])), 2),
            "by_setup": by_setup, "by_brain": by_brain, "by_year": by_year, "by_confluence": by_conf, "by_risk_tier": by_risk,
            "trades": list(reversed(sub[-60:])),
        }

    wk_all = len({dt for dt in df_m5.index.date if dt.weekday() < 5})
    cut = int(len(trades_out) * 0.80)
    oos = trades_out[cut:]
    wk_oos = len({datetime.fromtimestamp(t["timestamp"], tz=timezone.utc).date() for t in oos if datetime.fromtimestamp(t["timestamp"], tz=timezone.utc).weekday() < 5})
    t26 = [t for t in trades_out if t["year"] == 2026]
    wk_26 = len({dt for dt in df_m5.index[df_m5.index.year == 2026].date if dt.weekday() < 5})
    months_26 = []
    for m in range(1, 13):
        g = [t for t in t26 if datetime.fromtimestamp(t["timestamp"], tz=timezone.utc).month == m]
        if g:
            months_26.append({"month": m, "trades": len(g), "wr": round(sum(t["win"] for t in g) / len(g) * 100.0, 1), "net_r": round(sum(t["pnl_r"] for t in g), 2)})

    return {
        "engine": "8.0-five-brains-c3-sl10",
        "date_range": f"{df_m5.index[0].strftime('%Y-%m-%d')} s/d {df_m5.index[-1].strftime('%Y-%m-%d')}",
        "bars": {"m1": len(df_m1), "m5": len(df_m5), "m15": len(df_m15), "m30": len(df_m30), "h1": len(df_h1), "h4": len(df_h4)},
        "hard_sl_cap_usd": hard_sl_cap,
        "full": _agg(trades_out, wk_all),
        "test_20": _agg(oos, max(wk_oos, 1)),
        "year_2026": {**_agg(t26, max(wk_26, 1)), "by_month": months_26},
    }
