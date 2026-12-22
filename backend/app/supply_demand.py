"""
Metode 2: Supply-Demand Base (H4 bias -> H1 zona RBR/DBD + Skor 0-10 -> M15 konfirmasi A/B/C).
Dijalankan secara independen (terpisah dari Metode 1 Scalping Breakout M5).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .scalping_m5 import _atr14, compute_h4_bias_series
from .strategy import MethodCheck, TradeSignal

TZ_LONDON = ZoneInfo("Europe/London")


@dataclass
class SDConfig:
    swing_n: int = 3
    base_min: int = 1
    base_max: int = 5
    base_body_max_atr: float = 0.5
    impulse_body_min_atr: float = 1.0
    impulse_range_min_atr: float = 2.0
    zone_max_width_atr: float = 1.5
    zone_max_age_h1: int = 150
    min_score: int = 5
    confirm_window_m15: int = 12
    max_sl_dist: float = 15.00
    min_rr: float = 2.0
    max_spread: float = 0.40
    slippage: float = 0.10
    time_stop_m15: int = 48
    use_breakeven: bool = False
    max_loss_streak: int = 4


SD_CFG = SDConfig()


@dataclass
class SDZone:
    zone_id: int
    direction: int  # 1 = Demand (RBR), -1 = Supply (DBD)
    proximal: float
    distal: float
    created_time: pd.Timestamp
    atr_h1: float
    score: int
    status: str = "FRESH"  # FRESH | TOUCHED | BROKEN | EXPIRED
    pattern: str = "RBR"


def detect_h1_zones(
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
    cfg: SDConfig = SD_CFG,
) -> list[SDZone]:
    """Deteksi zona RBR (Demand) dan DBD (Supply) di H1 secara kausal tanpa look-ahead."""
    h = df_h1[["open", "high", "low", "close"]].copy()
    atr_s = _atr14(h).clip(lower=0.5)
    op = h["open"].values
    hi = h["high"].values
    lo = h["low"].values
    cl = h["close"].values
    atr = atr_s.values
    n = len(h)

    # H4 50% range untuk skor lokasi (diskon/premium)
    h4_hh = df_h4["high"].rolling(30, min_periods=5).max()
    h4_ll = df_h4["low"].rolling(30, min_periods=5).min()
    h4_mid_tbl = pd.DataFrame(
        {"t": df_h4.index + pd.Timedelta(hours=4), "h4_mid": ((h4_hh + h4_ll) / 2.0).values}
    ).sort_values("t")
    h1_key = pd.DataFrame({"t": h.index + pd.Timedelta(hours=1)}).sort_values("t")
    h4_m = pd.merge_asof(h1_key, h4_mid_tbl, on="t", direction="backward")
    h4_mid = h4_m["h4_mid"].values

    # Confirmed H1 swings (SWING_N = 3)
    sw_n = cfg.swing_n
    sh_arr = np.full(n, np.nan)
    sl_arr = np.full(n, np.nan)
    cur_sh = cur_sl = np.nan
    for i in range(n):
        c = i - sw_n
        if c >= sw_n:
            if all(hi[c] > hi[c - k] and hi[c] > hi[c + k] for k in range(1, sw_n + 1)):
                cur_sh = float(hi[c])
            if all(lo[c] < lo[c - k] and lo[c] < lo[c + k] for k in range(1, sw_n + 1)):
                cur_sl = float(lo[c])
        sh_arr[i] = cur_sh
        sl_arr[i] = cur_sl

    zones: list[SDZone] = []
    zid = 1
    used_ends: set[int] = set()

    # Candle i adalah candle keluar yang baru saja close
    for i in range(15, n):
        a = float(atr[i])
        body_out = abs(cl[i] - op[i])
        if body_out < cfg.impulse_body_min_atr * a:
            continue

        bull_out = cl[i] > op[i]
        bear_out = cl[i] < op[i]

        # Cari base 1..5 candle kecil tepat sebelum i
        for base_len in range(cfg.base_min, cfg.base_max + 1):
            b_start = i - base_len
            b_end = i - 1
            if b_start < 6 or b_end in used_ends:
                continue

            # Semua candle dalam base harus kecil
            if not all(abs(cl[k] - op[k]) <= cfg.base_body_max_atr * atr[k] for k in range(b_start, b_end + 1)):
                continue

            base_hi = float(np.max(hi[b_start : b_end + 1]))
            base_lo = float(np.min(lo[b_start : b_end + 1]))
            width = base_hi - base_lo
            if width > cfg.zone_max_width_atr * a or width <= 0.1:
                continue

            # Leg sebelum base (5 candle sebelum b_start)
            pre_s = max(0, b_start - 5)
            if bull_out:
                leg_in = base_hi - float(np.min(lo[pre_s:b_start]))
                imp_in = any((cl[k] - op[k]) >= cfg.impulse_body_min_atr * atr[k] for k in range(pre_s, b_start))
                leg_out = float(hi[i]) - base_lo
                if not ((leg_in >= cfg.impulse_range_min_atr * a or imp_in) and leg_out >= cfg.impulse_range_min_atr * a and cl[i] > base_hi):
                    continue
                proximal = float(max(max(op[k], cl[k]) for k in range(b_start, b_end + 1)))
                distal = base_lo
                d = 1
                pat = "RBR"
            elif bear_out:
                leg_in = float(np.max(hi[pre_s:b_start])) - base_lo
                imp_in = any((op[k] - cl[k]) >= cfg.impulse_body_min_atr * atr[k] for k in range(pre_s, b_start))
                leg_out = base_hi - float(lo[i])
                if not ((leg_in >= cfg.impulse_range_min_atr * a or imp_in) and leg_out >= cfg.impulse_range_min_atr * a and cl[i] < base_lo):
                    continue
                proximal = float(min(min(op[k], cl[k]) for k in range(b_start, b_end + 1)))
                distal = base_hi
                d = -1
                pat = "DBD"
            else:
                continue

            # Hitung skor kualitas zona (0-10)
            score = 0
            # 1) Kekuatan impuls keluar (0-2)
            score += 2 if leg_out >= 3.0 * a else (1 if leg_out >= 2.0 * a else 0)
            # 2) Kerapatan base (0-2)
            if base_len <= 3:
                score += 1
                if width <= 0.8 * a:
                    score += 1
            # 3) Break of structure (0 or 2)
            if d == 1 and not np.isnan(sh_arr[i]) and cl[i] > sh_arr[i]:
                score += 2
            elif d == -1 and not np.isnan(sl_arr[i]) and cl[i] < sl_arr[i]:
                score += 2
            # 4) Lokasi diskon/premium H4 (0 or 2)
            if not np.isnan(h4_mid[i]):
                if (d == 1 and proximal < h4_mid[i]) or (d == -1 and proximal > h4_mid[i]):
                    score += 2
            # 5) Ruang ke target (0 or 2)
            est_sl = abs(proximal - distal) + 0.2 * a + 0.2
            opp = sh_arr[i] if d == 1 else sl_arr[i]
            if np.isnan(opp) or (d == 1 and opp - proximal >= cfg.min_rr * est_sl) or (d == -1 and proximal - opp >= cfg.min_rr * est_sl):
                score += 2

            zones.append(
                SDZone(
                    zone_id=zid,
                    direction=d,
                    proximal=round(proximal, 2),
                    distal=round(distal, 2),
                    created_time=h.index[i] + pd.Timedelta(hours=1),
                    atr_h1=a,
                    score=score,
                    status="FRESH",
                    pattern=pat,
                )
            )
            zid += 1
            used_ends.add(b_end)
            break

    return zones


def _in_sd_hours(ts: pd.Timestamp) -> bool:
    tl = ts.tz_convert(TZ_LONDON)
    if tl.weekday() == 4 and tl.hour >= 18:
        return False
    return 8 <= tl.hour < 17


def _is_friday_close_sd(ts: pd.Timestamp) -> bool:
    tl = ts.tz_convert(TZ_LONDON)
    return tl.weekday() == 4 and tl.hour >= 21


def run_sd_backtest(
    df_m15: pd.DataFrame,
    df_h1: pd.DataFrame,
    df_h4: pd.DataFrame,
    cfg: SDConfig = SD_CFG,
) -> dict[str, Any]:
    """Event loop backtest untuk Metode 2 (Supply-Demand Base) di M15."""
    m15 = df_m15.copy()
    if "spread" not in m15.columns:
        m15["spread"] = 0.16

    atr_h1_s = _atr14(df_h1).clip(lower=0.5)
    pct_h1 = atr_h1_s.rolling(6000, min_periods=100).rank(pct=True)
    h1_vol = pd.DataFrame(
        {
            "t": df_h1.index + pd.Timedelta(hours=1),
            "atr_h1": atr_h1_s.values,
            "vol_ok": ((pct_h1 >= 0.20) & (pct_h1 <= 0.95)).fillna(True).values,
        }
    ).sort_values("t")
    h4_bias_tbl = compute_h4_bias_series(df_h4)
    h4_bias_tbl = h4_bias_tbl.assign(t=h4_bias_tbl.index).sort_values("t")

    close_t = pd.DataFrame({"t": m15.index + pd.Timedelta(minutes=15)}).sort_values("t")
    m_h1 = pd.merge_asof(close_t, h1_vol, on="t", direction="backward")
    m_h4 = pd.merge_asof(close_t, h4_bias_tbl, on="t", direction="backward")

    m15["atr_h1"] = m_h1["atr_h1"].ffill().fillna(4.0).values
    m15["vol_ok"] = m_h1["vol_ok"].fillna(True).values
    m15["h4_bias"] = m_h4["h4_bias"].fillna(0).astype(int).values

    all_zones = detect_h1_zones(df_h1, df_h4, cfg)
    zones_by_time = sorted(all_zones, key=lambda z: z.created_time)
    z_ptr = 0
    active_zones: list[SDZone] = []
    setups: list[dict[str, Any]] = []
    pos: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []

    op = m15["open"].values
    hi = m15["high"].values
    lo = m15["low"].values
    cl = m15["close"].values
    spr = m15["spread"].values
    atr_h1 = m15["atr_h1"].values
    vol_ok = m15["vol_ok"].values
    h4_b = m15["h4_bias"].values

    loss_streak = 0
    pause_until_day = None
    eq = peak = max_dd = 0.0

    for i in range(10, len(m15) - 1):
        ts = m15.index[i]
        c_close_time = ts + pd.Timedelta(minutes=15)
        day_lon = ts.tz_convert(TZ_LONDON).date()

        # Activate H1 zones whose creation candle has closed <= c_close_time
        while z_ptr < len(zones_by_time) and zones_by_time[z_ptr].created_time <= c_close_time:
            z = zones_by_time[z_ptr]
            active_zones.append(
                SDZone(z.zone_id, z.direction, z.proximal, z.distal, z.created_time, z.atr_h1, z.score, "FRESH", z.pattern)
            )
            z_ptr += 1

        # Update zone age & broken status
        kept_zones: list[SDZone] = []
        for z in active_zones:
            age_h1 = (c_close_time - z.created_time).total_seconds() / 3600.0
            if age_h1 > cfg.zone_max_age_h1:
                continue
            if (z.direction == 1 and cl[i] < z.distal) or (z.direction == -1 and cl[i] > z.distal):
                continue  # BROKEN
            kept_zones.append(z)
        active_zones = kept_zones

        # 1) Manage open position
        if pos is not None:
            d = pos["dir"]
            hit_sl = (lo[i] <= pos["sl"]) if d == 1 else (hi[i] >= pos["sl"])
            hit_tp = (hi[i] >= pos["tp"]) if d == 1 else (lo[i] <= pos["tp"])
            outcome = None
            exit_p = cl[i]
            if hit_sl:
                outcome = "BE" if pos["be"] else "LOSS"
                exit_p = pos["sl"]
            elif hit_tp:
                outcome = "WIN"
                exit_p = pos["tp"]
            elif (i - pos["entry_idx"]) >= cfg.time_stop_m15 or _is_friday_close_sd(ts):
                outcome = "TIMEOUT"
                exit_p = cl[i]
            elif cfg.use_breakeven and not pos["be"]:
                fav = (hi[i] - pos["entry"]) if d == 1 else (pos["entry"] - lo[i])
                if fav >= pos["risk"]:
                    pos["sl"] = pos["entry"] + d * pos["spread"]
                    pos["be"] = True

            if outcome is not None:
                pnl_net = d * (exit_p - pos["entry"]) / pos["risk"] - pos["cost_r"]
                eq += pnl_net
                peak = max(peak, eq)
                max_dd = max(max_dd, peak - eq)
                if outcome == "LOSS":
                    loss_streak += 1
                    if loss_streak >= cfg.max_loss_streak:
                        pause_until_day = day_lon
                elif outcome == "WIN":
                    loss_streak = 0
                trades.append(
                    {
                        "timestamp": int(pos["entry_ts"].timestamp()),
                        "time_iso": pos["entry_ts"].isoformat(),
                        "direction": "BUY" if d == 1 else "SELL",
                        "entry": round(pos["entry"], 2),
                        "sl": round(pos["sl"], 2),
                        "tp": round(pos["tp"], 2),
                        "outcome": outcome,
                        "pnl_r": round(pnl_net, 2),
                        "ai_confidence": 0.0,
                        "setup_type": f"{pos['pattern']} (Skor {pos['score']}/10, {pos['conf_type']})",
                        "risk_usd": round(pos["risk"], 2),
                    }
                )
                pos = None
            continue

        bias = int(h4_b[i])
        if bias == 0 or (pause_until_day is not None and day_lon <= pause_until_day):
            if pause_until_day is not None and day_lon > pause_until_day:
                pause_until_day = None
                loss_streak = 0
            continue

        # 2) Trigger TOUCHED on FRESH zones matching H4 bias & score >= min_score
        for z in active_zones:
            if z.status == "FRESH" and z.score >= cfg.min_score and z.direction == bias:
                touched = (lo[i] <= z.proximal) if z.direction == 1 else (hi[i] >= z.proximal)
                if touched:
                    z.status = "TOUCHED"
                    setups.append({"zone": z, "start": i})

        # 3) Check confirmation A/B/C for active setups
        next_setups = []
        for s in setups:
            z: SDZone = s["zone"]
            if (z.direction == 1 and cl[i] < z.distal) or (z.direction == -1 and cl[i] > z.distal):
                continue
            if i - s["start"] > cfg.confirm_window_m15:
                continue
            if pos is not None:
                next_setups.append(s)
                continue

            d = z.direction
            rng = max(hi[i] - lo[i], 1e-6)
            conf_type = None
            if d == 1:
                wick_dn = min(op[i], cl[i]) - lo[i]
                if lo[i] <= z.proximal and wick_dn >= 0.5 * rng and cl[i] > z.proximal:
                    conf_type = "A:Rejection"
                elif cl[i] > op[i] and cl[i - 1] < op[i - 1] and cl[i] > hi[i - 1] and abs(cl[i] - op[i]) >= abs(cl[i - 1] - op[i - 1]):
                    conf_type = "B:Engulfing"
                elif i >= 4 and cl[i] > max(hi[i - 1], hi[i - 2]) and i - s["start"] >= 2:
                    conf_type = "C:MiniBOS"
            else:
                wick_up = hi[i] - max(op[i], cl[i])
                if hi[i] >= z.proximal and wick_up >= 0.5 * rng and cl[i] < z.proximal:
                    conf_type = "A:Rejection"
                elif cl[i] < op[i] and cl[i - 1] > op[i - 1] and cl[i] < lo[i - 1] and abs(cl[i] - op[i]) >= abs(cl[i - 1] - op[i - 1]):
                    conf_type = "B:Engulfing"
                elif i >= 4 and cl[i] < min(lo[i - 1], lo[i - 2]) and i - s["start"] >= 2:
                    conf_type = "C:MiniBOS"

            if conf_type is None:
                next_setups.append(s)
                continue

            spread_now = float(spr[i])
            if not (_in_sd_hours(ts) and vol_ok[i] and spread_now <= cfg.max_spread):
                next_setups.append(s)
                continue

            entry_p = float(op[i + 1]) + d * cfg.slippage
            buf = 0.2 * float(atr_h1[i]) + spread_now
            sl_p = (z.distal - buf) if d == 1 else (z.distal + buf)
            sl_dist = abs(entry_p - sl_p)
            if sl_dist > cfg.max_sl_dist or sl_dist < 0.5:
                continue

            tp_p = entry_p + d * cfg.min_rr * sl_dist
            # Room to opposing FRESH zone
            blocked = any(
                oz.status == "FRESH" and oz.direction == -d and ((d == 1 and entry_p < oz.proximal < tp_p) or (d == -1 and tp_p < oz.proximal < entry_p))
                for oz in active_zones
            )
            if blocked:
                continue

            pos = {
                "dir": d,
                "entry": entry_p,
                "sl": sl_p,
                "tp": tp_p,
                "risk": sl_dist,
                "cost_r": (spread_now + cfg.slippage) / sl_dist,
                "spread": spread_now,
                "entry_idx": i + 1,
                "entry_ts": m15.index[i + 1],
                "be": False,
                "pattern": z.pattern,
                "score": z.score,
                "conf_type": conf_type,
            }
        setups = next_setups

    nt = len(trades)
    wins = sum(1 for t in trades if t["outcome"] == "WIN")
    losses = sum(1 for t in trades if t["outcome"] == "LOSS")
    timeouts = sum(1 for t in trades if t["outcome"] == "TIMEOUT")
    gp = sum(t["pnl_r"] for t in trades if t["pnl_r"] > 0)
    gl = -sum(t["pnl_r"] for t in trades if t["pnl_r"] < 0)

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
        "trades": list(reversed(trades)),
    }


class LiveSupplyDemandTracker:
    """Pelacak sinyal live untuk Metode 2 (Supply-Demand Base RBR/DBD)."""

    def __init__(self, cfg: SDConfig = SD_CFG) -> None:
        self.cfg = cfg
        self._running: dict[str, Any] | None = None
        self._last_msg: str | None = None

    def reset_running(self) -> None:
        self._running = None

    def evaluate(
        self,
        df_m15: pd.DataFrame,
        df_h1: pd.DataFrame,
        df_h4: pd.DataFrame,
    ) -> dict[str, Any]:
        ts = int(df_m15.index[-1].timestamp())
        iso = df_m15.index[-1].isoformat()
        price = float(df_m15["close"].iloc[-1])

        h4_tbl = compute_h4_bias_series(df_h4)
        h4_b = int(h4_tbl["h4_bias"].iloc[-1]) if not h4_tbl.empty else 0
        h4_txt = "BULL" if h4_b == 1 else ("BEAR" if h4_b == -1 else "NETRAL")
        atr_h1 = float(_atr14(df_h1).iloc[-1])

        zones = detect_h1_zones(df_h1.iloc[:-1], df_h4.iloc[:-1], self.cfg)
        last_t = df_m15.index[-1]
        fresh_zones = [
            z for z in zones
            if z.score >= self.cfg.min_score
            and (last_t - z.created_time).total_seconds() / 3600.0 <= self.cfg.zone_max_age_h1
            and ((z.direction == 1 and price >= z.distal) or (z.direction == -1 and price <= z.distal))
        ]
        fresh_zones_sorted = sorted(fresh_zones, key=lambda z: abs(price - z.proximal))[:4]
        zone_dicts = [
            {
                "id": z.zone_id,
                "pattern": z.pattern,
                "direction": "DEMAND" if z.direction == 1 else "SUPPLY",
                "proximal": z.proximal,
                "distal": z.distal,
                "score": z.score,
                "status": z.status,
            }
            for z in fresh_zones_sorted
        ]

        if self._running is not None:
            r = self._running
            d = r["dir"]
            if abs(price - r["entry"]) <= 40.0 and (
                (d == 1 and (price >= r["tp"] or price <= r["sl"])) or (d == -1 and (price <= r["tp"] or price >= r["sl"]))
            ):
                hit_tp = (price >= r["tp"]) if d == 1 else (price <= r["tp"])
                self._last_msg = f"S&D {'BUY' if d==1 else 'SELL'} selesai: {'TAKE PROFIT' if hit_tp else 'STOP LOSS'}."
                self._running = None
            else:
                pnl = d * (price - r["entry"])
                sig = TradeSignal(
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
                    reason=f"POSISI S&D RUNNING ({pnl:+.2f}$). Entry {r['entry']:.2f} | TP {r['tp']:.2f} | SL {r['sl']:.2f}.",
                    setup_type="RUNNING_TRADE",
                    features={},
                )
                return {"signal": sig.to_dict(), "zones": zone_dicts}

        matching = [z for z in fresh_zones_sorted if z.direction == h4_b]
        nearest = matching[0] if matching else (fresh_zones_sorted[0] if fresh_zones_sorted else None)

        # Check M15 last closed candle inside nearest matching zone
        c_row = df_m15.iloc[-2]
        p_row = df_m15.iloc[-3]
        c_hi, c_lo, c_op, c_cl = float(c_row["high"]), float(c_row["low"]), float(c_row["open"]), float(c_row["close"])
        rng = max(c_hi - c_lo, 1e-6)

        in_zone = False
        conf_type = None
        if nearest is not None and nearest.direction == h4_b:
            d = nearest.direction
            in_zone = (c_lo <= nearest.proximal and c_cl >= nearest.distal) if d == 1 else (c_hi >= nearest.proximal and c_cl <= nearest.distal)
            if in_zone:
                if d == 1:
                    if (min(c_op, c_cl) - c_lo) >= 0.5 * rng and c_cl > nearest.proximal:
                        conf_type = "A:Rejection"
                    elif c_cl > c_op and float(p_row["close"]) < float(p_row["open"]) and c_cl > float(p_row["high"]):
                        conf_type = "B:Engulfing"
                else:
                    if (c_hi - max(c_op, c_cl)) >= 0.5 * rng and c_cl < nearest.proximal:
                        conf_type = "A:Rejection"
                    elif c_cl < c_op and float(p_row["close"]) > float(p_row["open"]) and c_cl < float(p_row["low"]):
                        conf_type = "B:Engulfing"

        checks = [
            MethodCheck(
                name="1. Bias Tren H4",
                passed=h4_b != 0,
                detail=f"H4 {h4_txt}" + (" → cari Demand RBR" if h4_b == 1 else (" → cari Supply DBD" if h4_b == -1 else " → NETRAL (tahan)")),
            ),
            MethodCheck(
                name="2. Zona H1 Fresh (Skor ≥ 6)",
                passed=len(matching) > 0,
                detail=(
                    f"{nearest.pattern} {nearest.proximal:.2f}–{nearest.distal:.2f} (Skor {nearest.score}/10)"
                    if nearest and nearest.direction == h4_b
                    else "Belum ada zona H1 FRESH searah H4"
                ),
            ),
            MethodCheck(
                name="3. Konfirmasi M15 (A/B/C)",
                passed=conf_type is not None,
                detail=f"Konfirmasi {conf_type} terdeteksi" if conf_type else "Menunggu harga sentuh zona + konfirmasi M15",
            ),
        ]

        if nearest is not None and nearest.direction == h4_b and conf_type is not None:
            d = nearest.direction
            buf = 0.2 * atr_h1 + 0.16
            sl_p = round((nearest.distal - buf) if d == 1 else (nearest.distal + buf), 2)
            sl_dist = abs(price - sl_p)
            if sl_dist <= self.cfg.max_sl_dist and sl_dist >= 0.5:
                tp_p = round(price + d * self.cfg.min_rr * sl_dist, 2)
                self._running = {"dir": d, "entry": price, "sl": sl_p, "tp": tp_p, "checks": checks}
                sig = TradeSignal(
                    timestamp=ts,
                    time_iso=iso,
                    direction="BUY" if d == 1 else "SELL",
                    entry=round(price, 2),
                    sl=sl_p,
                    tp=tp_p,
                    risk_reward=self.cfg.min_rr,
                    ai_confidence=0.0,
                    method_score=3,
                    checks=checks,
                    reason=f"ENTRY S&D {'BUY' if d==1 else 'SELL'} ({nearest.pattern} Skor {nearest.score}/10, {conf_type}). Entry {price:.2f} | SL {sl_p:.2f} | TP {tp_p:.2f}.",
                    setup_type="RUNNING_TRADE",
                    features={},
                )
                return {"signal": sig.to_dict(), "zones": zone_dicts}

        # Aba-aba if price is near/inside a matching FRESH zone
        if nearest is not None and nearest.direction == h4_b and abs(price - nearest.proximal) <= 1.5 * atr_h1:
            d = nearest.direction
            buf = 0.2 * atr_h1 + 0.16
            proj_sl = round((nearest.distal - buf) if d == 1 else (nearest.distal + buf), 2)
            proj_risk = abs(nearest.proximal - proj_sl)
            proj_tp = round(nearest.proximal + d * self.cfg.min_rr * proj_risk, 2)
            side = "BUY" if d == 1 else "SELL"
            cond = (
                f"ABA-ABA S&D {side}: Zona {nearest.pattern} ({nearest.proximal:.2f}–{nearest.distal:.2f}, Skor {nearest.score}/10) siap disentuh. "
                f"Jika M15 menyentuh {nearest.proximal:.2f} + muncul Rejection/Engulfing → ENTRY {side} (SL ~{proj_sl:.2f}, TP ~{proj_tp:.2f})."
            )
            sig = TradeSignal(
                timestamp=ts,
                time_iso=iso,
                direction="STANDBY_BUY" if d == 1 else "STANDBY_SELL",
                entry=nearest.proximal,
                sl=proj_sl,
                tp=proj_tp,
                risk_reward=self.cfg.min_rr,
                ai_confidence=0.0,
                method_score=2,
                checks=checks,
                reason=cond,
                setup_type="ABA_ABA",
                features={},
                trigger_price=nearest.proximal,
                aba_aba_condition=cond,
            )
            return {"signal": sig.to_dict(), "zones": zone_dicts}

        msg = self._last_msg or f"Menunggu setup S&D Base (H4: {h4_txt}, Zona Fresh: {len(matching)})."
        self._last_msg = None
        sig = TradeSignal(
            timestamp=ts,
            time_iso=iso,
            direction="WAIT",
            entry=None,
            sl=None,
            tp=None,
            risk_reward=None,
            ai_confidence=0.0,
            method_score=1 if h4_b != 0 else 0,
            checks=checks,
            reason=msg,
            setup_type="NO_SETUP",
            features={},
        )
        return {"signal": sig.to_dict(), "zones": zone_dicts}
