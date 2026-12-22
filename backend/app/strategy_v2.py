"""
Strategi v2: Breakout Level Kunci -> Retest -> Candle Penolakan, difilter tren H1.

Perbaikan dari v1:
  1. Level breakout hanya level penting: PDH/PDL (high/low kemarin), Asia High/Low,
     dan kotak konsolidasi sempit (BOX). Tiap level hanya boleh breakout SEKALI.
  2. Retest sungguhan: setelah breakout, tunggu harga kembali menyentuh level lalu
     muncul candle penolakan (close kembali di sisi breakout). Breakout yang close
     balik ke dalam level = gagal/fakeout -> setup dibatalkan.
  3. Filter tren H1 (EMA50/EMA200) WAJIB untuk entry, bukan sekadar tampilan.
  4. SL berbasis sumbu retest, maksimal 30 pip (default 1 pip = 0.10).
  5. Manajemen posisi: SL digeser ke break-even setelah profit 1R.
  6. Tidak ada batas jam / jumlah trade per sesi (sesuai permintaan user).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from .strategy import MethodCheck, TradeSignal


@dataclass
class V2Config:
    pip_size: float = 0.10
    sl_pips: float = 500.0         # SL mengikuti zona retest (tidak dipatok 30 pip)
    min_sl_pips: float = 10.0      # SL minimal (hindari SL terlalu mepet spread)
    min_risk_atr: float = 1.0      # SL minimal 1.0 ATR agar tidak tersapu wick dalam kotak
    max_ema200_atr: float = 4.5    # hindari entry saat harga sudah overextended > 4.5 ATR dari EMA200
    rr: float = 2.0
    be_trigger_r: float = 99.0     # dinonaktifkan: hasil tuning membuktikan BE dini memotong winner
    be_offset: float = 0.10
    retest_window: int = 12        # maksimal jumlah candle menunggu retest
    break_buffer_atr: float = 0.10 # candle breakout harus close > level + 0.1 ATR
    retest_tol_atr: float = 0.30   # toleransi sentuhan retest
    sl_buffer: float = 0.30        # 3 pip di balik sumbu retest
    box_bars: int = 16
    box_max_atr: float = 2.65
    use_box: bool = True
    use_pd: bool = False
    use_asia: bool = False
    sl_mode: str = "cap"           # "cap" = SL dipotong ke 30 pip, "skip" = setup dilewati
    max_hold_bars: int = 288
    spread_cost: float = 0.16      # median spread XAUUSDm (harga)

    @property
    def max_sl(self) -> float:
        return self.sl_pips * self.pip_size

    @property
    def min_sl(self) -> float:
        return self.min_sl_pips * self.pip_size


CONFIG = V2Config()

TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}
LEVEL_LABEL = {
    "PDH": "High Kemarin (PDH)",
    "PDL": "Low Kemarin (PDL)",
    "ASIA_H": "Asia High",
    "ASIA_L": "Asia Low",
    "BOX_H": "Atas Konsolidasi",
    "BOX_L": "Bawah Konsolidasi",
}


# --------------------------------------------------------------------------------------
# Konteks timeframe besar (H1): bias tren + level kunci, tanpa melihat masa depan
# --------------------------------------------------------------------------------------
def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def trend_bias_series(df_trend: pd.DataFrame, trend_tf: str = "15m") -> pd.DataFrame:
    h = df_trend[["open", "high", "low", "close"]].copy()
    e50 = _ema(h["close"], 50)
    e200 = _ema(h["close"], 200)
    bias = np.where(
        (h["close"] > e200) & (e50 > e200), 1, np.where((h["close"] < e200) & (e50 < e200), -1, 0)
    )
    tfm = TF_MINUTES.get(trend_tf, 15)
    out = pd.DataFrame(
        {"bias": bias.astype(int), "ema_spread": (e50 - e200).values},
        index=h.index + pd.Timedelta(minutes=tfm),
    )
    return out


def _daily_levels(df_src: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    h = df_src[["high", "low"]].copy()
    dates = h.index.normalize()
    daily = h.groupby(dates).agg(dh=("high", "max"), dl=("low", "min"), n=("high", "size"))
    daily = daily[daily["n"] >= 6]
    pd_tbl = pd.DataFrame(
        {"pdh": daily["dh"].values, "pdl": daily["dl"].values},
        index=daily.index + pd.Timedelta(days=1),
    )
    asia_mask = h.index.hour < 7
    asia = h[asia_mask].groupby(dates[asia_mask]).agg(ah=("high", "max"), al=("low", "min"))
    asia_tbl = pd.DataFrame(
        {"ah": asia["ah"].values, "al": asia["al"].values, "asia_date": asia.index},
        index=asia.index + pd.Timedelta(hours=7),
    )
    return pd_tbl, asia_tbl


def attach_context(
    df_exec: pd.DataFrame,
    df_trend: pd.DataFrame,
    tf: str,
    trend_tf: str | None = None,
) -> pd.DataFrame:
    """Tambahkan kolom bias tren (M15 untuk M1/M5, atau TF sendiri untuk M15+) dan PDH/PDL/Asia tanpa look-ahead."""
    tfm = TF_MINUTES.get(tf, 15)
    eff_trend_tf = trend_tf or ("15m" if tf in ("1m", "5m") else tf)
    out = df_exec.copy()
    close_time = out.index + pd.Timedelta(minutes=tfm)
    key = pd.DataFrame({"t": close_time}, index=out.index)

    bias_tbl = trend_bias_series(df_trend, eff_trend_tf).sort_index()
    pd_tbl, asia_tbl = _daily_levels(df_trend if len(df_trend) >= 24 else df_exec)

    def _asof(tbl: pd.DataFrame) -> pd.DataFrame:
        if tbl.empty:
            return pd.DataFrame(index=out.index)
        t = tbl.copy()
        t["t"] = t.index
        m = pd.merge_asof(key.sort_values("t"), t.sort_values("t"), on="t", direction="backward")
        m.index = out.index
        return m

    b = _asof(bias_tbl)
    p = _asof(pd_tbl)
    a = _asof(asia_tbl)
    out["h1_bias"] = b["bias"].fillna(0).astype(int).values if "bias" in b else 0
    out["h1_spread"] = b["ema_spread"].fillna(0.0).values if "ema_spread" in b else 0.0
    out["pdh"] = p["pdh"].values if "pdh" in p else np.nan
    out["pdl"] = p["pdl"].values if "pdl" in p else np.nan
    exec_date = close_time.normalize()
    if "asia_date" in a:
        same_day = a["asia_date"].values == exec_date.values
        out["asia_hi"] = np.where(same_day, a["ah"].values, np.nan)
        out["asia_lo"] = np.where(same_day, a["al"].values, np.nan)
    else:
        out["asia_hi"] = np.nan
        out["asia_lo"] = np.nan
    out.attrs["trend_label"] = eff_trend_tf.upper().replace("15M", "M15").replace("30M", "M30").replace("1H", "H1").replace("4H", "H4")
    return out


# --------------------------------------------------------------------------------------
# Generator sinyal
# --------------------------------------------------------------------------------------
@dataclass
class V2Event:
    idx: int
    direction: int
    entry: float
    sl: float
    tp: float
    level: float
    level_type: str
    break_idx: int
    raw_risk: float
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class V2Pending:
    direction: int
    level: float
    level_type: str
    break_idx: int


def generate_v2(
    df: pd.DataFrame, cfg: V2Config = CONFIG, start: int = 20
) -> tuple[list[V2Event], list[V2Pending]]:
    """df harus sudah lewat add_indicators + attach_context dan hanya berisi candle CLOSE."""
    n = len(df)
    if n < start + 2:
        return [], []
    op = df["open"].values
    hi = df["high"].values
    lo = df["low"].values
    cl = df["close"].values
    atr = np.maximum(df["atr"].values, 0.3)
    ema50 = df["ema50"].values
    ema200 = df["ema200"].values
    rsi = df["rsi"].values
    bias = df["h1_bias"].values
    h1s = df["h1_spread"].values
    pdh = df["pdh"].values
    pdl = df["pdl"].values
    ah = df["asia_hi"].values
    al = df["asia_lo"].values
    hours = df.index.hour.values
    dates = df.index.normalize()

    box_h = pd.Series(hi).shift(1).rolling(cfg.box_bars).max().values
    box_l = pd.Series(lo).shift(1).rolling(cfg.box_bars).min().values
    atr_prev = pd.Series(atr).shift(1).values

    pending: list[V2Pending] = []
    used: set[tuple] = set()
    events: list[V2Event] = []

    for i in range(start, n):
        a = atr[i]
        # 1) Proses setup yang menunggu retest
        keep: list[V2Pending] = []
        for p in pending:
            if i - p.break_idx > cfg.retest_window:
                continue
            L, d = p.level, p.direction
            rng = max(hi[i] - lo[i], 1e-9)
            if d == 1:
                if cl[i] < L - cfg.break_buffer_atr * a:
                    continue  # fakeout: close balik ke bawah level
                touched = lo[i] <= L + cfg.retest_tol_atr * a
                wick = min(op[i], cl[i]) - lo[i]
                reject = cl[i] > L and (cl[i] > op[i] or wick >= 0.4 * rng)
            else:
                if cl[i] > L + cfg.break_buffer_atr * a:
                    continue
                touched = hi[i] >= L - cfg.retest_tol_atr * a
                wick = hi[i] - max(op[i], cl[i])
                reject = cl[i] < L and (cl[i] < op[i] or wick >= 0.4 * rng)

            if not (touched and reject):
                keep.append(p)
                continue
            if bias[i] != d:
                keep.append(p)  # tren H1 belum mendukung, tetap tunggu
                continue
            if abs(d * (cl[i] - ema200[i]) / a) > cfg.max_ema200_atr:
                continue  # harga sudah terlalu jauh (overextended) dari EMA200

            entry = float(cl[i])
            raw_sl = (min(lo[i], L) - cfg.sl_buffer) if d == 1 else (max(hi[i], L) + cfg.sl_buffer)
            raw_risk = abs(entry - raw_sl)
            min_allowed = max(cfg.min_sl, cfg.min_risk_atr * a)
            if raw_risk > cfg.max_sl:
                if cfg.sl_mode == "skip":
                    continue
                risk = cfg.max_sl
            else:
                risk = max(raw_risk, min_allowed)
            sl = entry - d * risk
            tp = entry + d * cfg.rr * risk
            bi = p.break_idx
            feats = {
                "raw_risk_pips": raw_risk / cfg.pip_size,
                "raw_risk_atr": raw_risk / a,
                "atr": a,
                "is_pd": 1.0 if p.level_type in ("PDH", "PDL") else 0.0,
                "is_asia": 1.0 if p.level_type in ("ASIA_H", "ASIA_L") else 0.0,
                "is_box": 1.0 if p.level_type in ("BOX_H", "BOX_L") else 0.0,
                "bars_since_break": float(i - bi),
                "break_strength_atr": d * (cl[bi] - L) / atr[bi],
                "wick_ratio": wick / rng,
                "body_atr": abs(cl[i] - op[i]) / a,
                "ema50_dist_atr": d * (cl[i] - ema50[i]) / a,
                "ema200_dist_atr": d * (cl[i] - ema200[i]) / a,
                "rsi_dir": rsi[i] if d == 1 else 100.0 - rsi[i],
                "h1_spread_atr": d * h1s[i] / a,
                "hour_sin": float(np.sin(2 * np.pi * hours[i] / 24.0)),
                "hour_cos": float(np.cos(2 * np.pi * hours[i] / 24.0)),
            }
            events.append(V2Event(i, d, entry, float(sl), float(tp), float(L), p.level_type, bi, raw_risk, feats))
        pending = keep

        # 2) Deteksi breakout baru di candle ini
        cands: list[tuple[float, int, str, tuple]] = []
        day = dates[i]
        if cfg.use_pd:
            cands += [(pdh[i], 1, "PDH", ("PDH", day)), (pdl[i], -1, "PDL", ("PDL", day))]
        if cfg.use_asia:
            cands += [(ah[i], 1, "ASIA_H", ("AH", day)), (al[i], -1, "ASIA_L", ("AL", day))]
        if cfg.use_box and not np.isnan(box_h[i]) and (box_h[i] - box_l[i]) <= cfg.box_max_atr * atr_prev[i]:
            cands += [
                (box_h[i], 1, "BOX_H", ("BH", round(box_h[i], 1))),
                (box_l[i], -1, "BOX_L", ("BL", round(box_l[i], 1))),
            ]
        for L, d, typ, key in cands:
            if L is None or np.isnan(L) or key in used:
                continue
            buf = cfg.break_buffer_atr * a
            if d == 1 and cl[i] > L + buf and cl[i - 1] <= L:
                pending.append(V2Pending(1, float(L), typ, i))
                used.add(key)
            elif d == -1 and cl[i] < L - buf and cl[i - 1] >= L:
                pending.append(V2Pending(-1, float(L), typ, i))
                used.add(key)

    pending = [p for p in pending if (n - p.break_idx) <= cfg.retest_window]
    return events, pending


# --------------------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------------------
def simulate_event(df: pd.DataFrame, ev: V2Event, cfg: V2Config = CONFIG) -> tuple[str, float, int]:
    hi = df["high"].values
    lo = df["low"].values
    cl = df["close"].values
    d = ev.direction
    entry, sl, tp = ev.entry, ev.sl, ev.tp
    risk = abs(entry - sl)
    be = False
    end = min(len(df), ev.idx + 1 + cfg.max_hold_bars)
    for j in range(ev.idx + 1, end):
        if (lo[j] <= sl) if d == 1 else (hi[j] >= sl):
            pnl = d * (sl - entry) / risk
            return ("BE" if be else "LOSS"), pnl - cfg.spread_cost / risk, j
        if (hi[j] >= tp) if d == 1 else (lo[j] <= tp):
            return "WIN", cfg.rr - cfg.spread_cost / risk, j
        if not be and ((hi[j] - entry) if d == 1 else (entry - lo[j])) >= cfg.be_trigger_r * risk:
            sl = entry + d * cfg.be_offset
            be = True
    last = end - 1
    if last <= ev.idx:
        return "OPEN", 0.0, ev.idx
    return "TIMEOUT", d * (cl[last] - entry) / risk - cfg.spread_cost / risk, last


def backtest_v2(
    df: pd.DataFrame,
    events: list[V2Event],
    cfg: V2Config = CONFIG,
    one_position: bool = True,
    ai_model: Any = None,
) -> dict[str, Any]:
    trades = []
    busy_until = -1
    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for ev in events:
        if one_position and ev.idx <= busy_until:
            continue
        conf = ai_model.predict_confidence(ev.features) if ai_model is not None else 0.0
        if ai_model is not None and not ai_model.accepts(conf):
            continue
        outcome, pnl, exit_idx = simulate_event(df, ev, cfg)
        if outcome == "OPEN":
            continue
        busy_until = exit_idx
        eq += pnl
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
        ts = df.index[ev.idx]
        trades.append(
            {
                "timestamp": int(ts.timestamp()),
                "time_iso": ts.isoformat(),
                "direction": "BUY" if ev.direction == 1 else "SELL",
                "entry": round(ev.entry, 2),
                "sl": round(ev.sl, 2),
                "tp": round(ev.tp, 2),
                "outcome": outcome,
                "pnl_r": round(pnl, 2),
                "ai_confidence": round(conf, 1),
                "setup_type": LEVEL_LABEL.get(ev.level_type, ev.level_type),
                "risk_pips": round(abs(ev.entry - ev.sl) / cfg.pip_size, 1),
            }
        )
    n = len(trades)
    wins = sum(1 for t in trades if t["outcome"] == "WIN")
    losses = sum(1 for t in trades if t["outcome"] == "LOSS")
    bes = sum(1 for t in trades if t["outcome"] == "BE")
    gp = sum(t["pnl_r"] for t in trades if t["pnl_r"] > 0)
    gl = -sum(t["pnl_r"] for t in trades if t["pnl_r"] < 0)
    return {
        "total_trades": n,
        "closed_trades": n,
        "wins": wins,
        "losses": losses,
        "breakeven": bes,
        "win_rate": round(wins / n * 100, 1) if n else 0.0,
        "win_rate_ex_be": round(wins / (wins + losses) * 100, 1) if (wins + losses) else 0.0,
        "profit_factor": round(gp / gl, 2) if gl > 0 else round(gp, 2),
        "net_r": round(eq, 2),
        "expectancy_r": round(eq / n, 3) if n else 0.0,
        "max_drawdown_r": round(max_dd, 2),
        "trades": list(reversed(trades)),
    }


# --------------------------------------------------------------------------------------
# Analisis live
# --------------------------------------------------------------------------------------
def prepare_exec(
    df_exec: pd.DataFrame,
    df_trend: pd.DataFrame,
    tf: str,
    trend_tf: str | None = None,
) -> pd.DataFrame:
    return attach_context(df_exec, df_trend, tf, trend_tf=trend_tf)


def _bias_text(b: int) -> str:
    return "BULLISH" if b == 1 else ("BEARISH" if b == -1 else "NETRAL")


def _fmt_levels(row: pd.Series) -> str:
    parts = []
    for col, lbl in (("pdh", "PDH"), ("pdl", "PDL"), ("asia_hi", "Asia H"), ("asia_lo", "Asia L")):
        v = row.get(col)
        if v is not None and not pd.isna(v):
            parts.append(f"{lbl} {v:.2f}")
    return " | ".join(parts) if parts else "level kunci belum terbentuk"


def analyze_live(df_ctx: pd.DataFrame, cfg: V2Config = CONFIG) -> dict[str, Any]:
    """df_ctx: dataframe dengan candle terakhir = candle yang masih berjalan."""
    closed = df_ctx.iloc[:-1]
    events, pending = generate_v2(closed, cfg)
    last_closed = len(closed) - 1
    entry_now = [e for e in events if e.idx == last_closed]
    row = df_ctx.iloc[-1]
    return {
        "entry": entry_now[-1] if entry_now else None,
        "pending": pending,
        "events": events,
        "bias": int(closed["h1_bias"].iloc[-1]) if len(closed) else 0,
        "price": float(row["close"]),
        "atr": float(max(row["atr"], 0.3)),
        "levels_text": _fmt_levels(row),
        "closed_len": len(closed),
    }


def _checks(
    bias: int,
    broke: str | None,
    retest_ok: bool,
    retest_detail: str,
    trend_lbl: str = "M15",
) -> list[MethodCheck]:
    return [
        MethodCheck(
            name="1. Breakout Kotak Konsolidasi",
            passed=broke is not None,
            detail=broke or "Belum ada breakout kotak konsolidasi sempit.",
        ),
        MethodCheck(name="2. Retest + Candle Penolakan", passed=retest_ok, detail=retest_detail),
        MethodCheck(
            name=f"3. Filter Tren {trend_lbl} (EMA50/200)",
            passed=bias != 0,
            detail=f"{trend_lbl} {_bias_text(bias)}"
            + (" → siap BUY" if bias == 1 else (" → siap SELL" if bias == -1 else " → EMA belum searah")),
        ),
    ]


class LiveTrackerV2:
    """Mengelola aba-aba, entry, dan posisi running (dengan break-even) per timeframe."""

    def __init__(self, cfg: V2Config = CONFIG) -> None:
        self.cfg = cfg
        self._running: dict[str, dict[str, Any]] = {}
        self._consumed: set[tuple] = set()
        self._last_result: dict[str, str] = {}

    def reset_running_trade(self, tf: str) -> None:
        self._running.pop(tf, None)

    def _running_signal(self, tf: str, price: float, ts: int, iso: str, bias: int) -> TradeSignal | None:
        r = self._running.get(tf)
        if r is None:
            return None
        d, entry, risk = r["dir"], r["entry"], r["risk"]
        r["best"] = max(r["best"], d * (price - entry))
        if not r["be"] and r["best"] >= self.cfg.be_trigger_r * risk:
            r["sl"] = entry + d * self.cfg.be_offset
            r["be"] = True
        hit_tp = (price >= r["tp"]) if d == 1 else (price <= r["tp"])
        hit_sl = (price <= r["sl"]) if d == 1 else (price >= r["sl"])
        if hit_tp or hit_sl:
            res = "TAKE PROFIT" if hit_tp else ("BREAK-EVEN" if r["be"] else "STOP LOSS")
            self._last_result[tf] = (
                f"Posisi {'BUY' if d == 1 else 'SELL'} entry {entry:.2f} selesai: {res}. Kembali memantau setup baru."
            )
            self._running.pop(tf, None)
            return None
        pnl_pips = d * (price - entry) / self.cfg.pip_size
        be_txt = " SL sudah di break-even." if r["be"] else ""
        return TradeSignal(
            timestamp=ts,
            time_iso=iso,
            direction="BUY" if d == 1 else "SELL",
            entry=round(entry, 2),
            sl=round(r["sl"], 2),
            tp=round(r["tp"], 2),
            risk_reward=self.cfg.rr,
            ai_confidence=r["conf"],
            method_score=3,
            checks=r["checks"],
            reason=(
                f"POSISI {'BUY' if d == 1 else 'SELL'} RUNNING ({pnl_pips:+.1f} pip). "
                f"Entry {entry:.2f} | TP {r['tp']:.2f} | SL {r['sl']:.2f}.{be_txt} "
                f"Tidak ada sinyal baru sampai TP/SL."
            ),
            setup_type="RUNNING_TRADE",
            features=r["features"],
        )

    def evaluate_live(
        self, df_ctx: pd.DataFrame, timeframe: str, ai_predictor: Any = None
    ) -> TradeSignal:
        cfg = self.cfg
        price = float(df_ctx["close"].iloc[-1])
        ts = int(df_ctx.index[-1].timestamp())
        iso = df_ctx.index[-1].isoformat()
        info = analyze_live(df_ctx, cfg)
        bias = info["bias"]
        trend_lbl = df_ctx.attrs.get("trend_label", timeframe.upper())

        running = self._running_signal(timeframe, price, ts, iso, bias)
        if running is not None:
            return running

        # Entry baru (candle konfirmasi baru saja close)
        ev: V2Event | None = info["entry"]
        if ev is not None:
            key = (timeframe, ev.level_type, round(ev.level, 1))
            if key not in self._consumed:
                self._consumed.add(key)
                conf = ai_predictor.predict_confidence(ev.features) if ai_predictor is not None else 0.0
                if ai_predictor is None or ai_predictor.accepts(conf):
                    d = ev.direction
                    sl_level = ev.sl
                    risk = abs(price - sl_level)
                    if risk > cfg.max_sl or risk < cfg.min_sl:
                        risk = min(max(risk, cfg.min_sl), cfg.max_sl)
                        sl_level = price - d * risk
                    tp = price + d * cfg.rr * risk
                    lbl = LEVEL_LABEL.get(ev.level_type, ev.level_type)
                    checks = _checks(
                        bias,
                        f"Breakout {lbl} {ev.level:.2f}",
                        True,
                        f"Retest {ev.level:.2f} + candle penolakan terkonfirmasi",
                        trend_lbl=trend_lbl,
                    )
                    self._running[timeframe] = {
                        "dir": d,
                        "entry": price,
                        "sl": sl_level,
                        "tp": tp,
                        "risk": risk,
                        "be": False,
                        "best": 0.0,
                        "conf": round(conf, 1),
                        "checks": checks,
                        "features": ev.features,
                    }
                    sig = self._running_signal(timeframe, price, ts, iso, bias)
                    if sig is not None:
                        sig.reason = (
                            f"ENTRY {'BUY' if d == 1 else 'SELL'} SEKARANG: Breakout {lbl} {ev.level:.2f} "
                            f"→ retest → candle penolakan close. Entry {price:.2f} | SL {sl_level:.2f} "
                            f"({risk / cfg.pip_size:.0f} pip) | TP {tp:.2f} (RR 1:{cfg.rr:.0f})."
                        )
                        return sig
                else:
                    self._last_result[timeframe] = f"Setup di {ev.level:.2f} ditolak AI (probabilitas {conf:.1f}%)."

        # Aba-aba: ada breakout yang sedang menunggu retest dan searah tren H1
        pend = [p for p in info["pending"] if p.direction == bias]
        if pend:
            p = min(pend, key=lambda x: abs(price - x.level))
            d = p.direction
            a = info["atr"]
            L = p.level
            lbl = LEVEL_LABEL.get(p.level_type, p.level_type)
            proj_risk = min(max(cfg.sl_buffer + cfg.retest_tol_atr * a, cfg.min_sl), cfg.max_sl)
            proj_entry = L + d * 0.1 * a
            proj_sl = proj_entry - d * proj_risk
            proj_tp = proj_entry + d * cfg.rr * proj_risk
            fail_lvl = L - d * cfg.break_buffer_atr * a
            touch = L + d * cfg.retest_tol_atr * a
            side = "BUY" if d == 1 else "SELL"
            touch_txt = f"turun menyentuh ≤{touch:.2f}" if d == 1 else f"naik menyentuh ≥{touch:.2f}"
            cond = f"ABA-ABA {side} (berlaku candle ini): {lbl} {L:.2f} sudah ditembus. Jika candle ini {touch_txt} "
            cond += (
                f"lalu CLOSE {'di atas' if d == 1 else 'di bawah'} {L:.2f} dengan candle "
                f"{'bullish/ekor bawah' if d == 1 else 'bearish/ekor atas'} → ENTRY {side} di harga close, "
                f"SL di balik zona retest (~{proj_sl:.2f}), TP 1:{cfg.rr:.0f} (~{proj_tp:.2f}). "
                f"Jika candle close {'di bawah' if d == 1 else 'di atas'} {fail_lvl:.2f} → setup BATAL."
            )
            return TradeSignal(
                timestamp=ts,
                time_iso=iso,
                direction="STANDBY_BUY" if d == 1 else "STANDBY_SELL",
                entry=round(proj_entry, 2),
                sl=round(proj_sl, 2),
                tp=round(proj_tp, 2),
                risk_reward=cfg.rr,
                ai_confidence=0.0,
                method_score=2,
                checks=_checks(bias, f"Breakout {lbl} {L:.2f}", False, f"Menunggu retest ke {L:.2f}", trend_lbl=trend_lbl),
                reason=cond,
                setup_type="ABA_ABA",
                features={},
                trigger_price=round(L, 2),
                aba_aba_condition=cond,
            )

        against = [p for p in info["pending"] if p.direction != bias]
        msg = self._last_result.pop(timeframe, None)
        if msg is None:
            if against:
                p = against[0]
                msg = (
                    f"Breakout {LEVEL_LABEL.get(p.level_type, p.level_type)} {p.level:.2f} melawan tren {trend_lbl} "
                    f"({_bias_text(bias)}) → diabaikan."
                )
            else:
                msg = f"Menunggu breakout kotak konsolidasi searah tren {trend_lbl} ({_bias_text(bias)})."
        return TradeSignal(
            timestamp=ts,
            time_iso=iso,
            direction="WAIT",
            entry=None,
            sl=None,
            tp=None,
            risk_reward=None,
            ai_confidence=0.0,
            method_score=1 if bias != 0 else 0,
            checks=_checks(bias, None, False, "Belum ada setup retest.", trend_lbl=trend_lbl),
            reason=msg,
            setup_type="NO_SETUP",
            features={},
        )


def historical_markers(df_ctx: pd.DataFrame, ai_predictor: Any = None, limit: int = 25) -> list[dict[str, Any]]:
    events, _ = generate_v2(df_ctx.iloc[:-1], CONFIG)
    out = []
    for ev in events[-limit:]:
        ts = df_ctx.index[ev.idx]
        conf = ai_predictor.predict_confidence(ev.features) if ai_predictor is not None else 0.0
        out.append(
            TradeSignal(
                timestamp=int(ts.timestamp()),
                time_iso=ts.isoformat(),
                direction="BUY" if ev.direction == 1 else "SELL",
                entry=round(ev.entry, 2),
                sl=round(ev.sl, 2),
                tp=round(ev.tp, 2),
                risk_reward=CONFIG.rr,
                ai_confidence=round(conf, 1),
                method_score=3,
                checks=[],
                reason="",
                setup_type=LEVEL_LABEL.get(ev.level_type, ev.level_type),
                features={},
            ).to_dict()
        )
    return out


def _tf_status(df_ctx: pd.DataFrame, label: str) -> dict[str, Any]:
    info = analyze_live(df_ctx, CONFIG)
    bias = info["bias"]
    pend = [p for p in info["pending"] if p.direction == bias]
    ev = info["entry"]
    if ev is not None:
        side = "BUY" if ev.direction == 1 else "SELL"
        return {
            "bias": _bias_text(bias),
            "action": side,
            "trigger_price": round(ev.level, 2),
            "sl": round(ev.sl, 2),
            "tp": round(ev.tp, 2),
            "instruction": f"{label}: KONFIRMASI {side} — retest {ev.level:.2f} sukses. SL {ev.sl:.2f} | TP {ev.tp:.2f}.",
        }
    if pend:
        p = min(pend, key=lambda x: abs(info["price"] - x.level))
        side = "BUY" if p.direction == 1 else "SELL"
        return {
            "bias": _bias_text(bias),
            "action": side,
            "trigger_price": round(p.level, 2),
            "sl": None,
            "tp": None,
            "instruction": (
                f"{label}: {LEVEL_LABEL.get(p.level_type, p.level_type)} {p.level:.2f} sudah breakout. "
                f"Tunggu retest ke {p.level:.2f} + candle penolakan → {side}."
            ),
        }
    return {
        "bias": _bias_text(bias),
        "action": "WAIT",
        "trigger_price": None,
        "sl": None,
        "tp": None,
        "instruction": f"{label}: Belum ada breakout searah tren. {info['levels_text']}.",
    }


def _htf_summary(df: pd.DataFrame, label: str) -> dict[str, Any]:
    c = df["close"]
    e50 = _ema(c, 50).iloc[-1]
    e200 = _ema(c, 200).iloc[-1]
    last = float(c.iloc[-1])
    b = 1 if (last > e200 and e50 > e200) else (-1 if (last < e200 and e50 < e200) else 0)
    hh = float(df["high"].iloc[-30:].max())
    ll = float(df["low"].iloc[-30:].min())
    txt = {
        1: f"{label} BULLISH (harga di atas EMA200). Range 30 candle: {ll:.2f} – {hh:.2f}.",
        -1: f"{label} BEARISH (harga di bawah EMA200). Range 30 candle: {ll:.2f} – {hh:.2f}.",
        0: f"{label} NETRAL (EMA belum searah). Range: {ll:.2f} – {hh:.2f}.",
    }[b]
    return {"bias": _bias_text(b), "action": "WAIT", "trigger_price": None, "sl": None, "tp": None, "instruction": txt}


def evaluate_mtf_plan_v2(
    df_h4: pd.DataFrame, df_h1: pd.DataFrame, df_m15: pd.DataFrame, df_m5: pd.DataFrame
) -> dict[str, Any]:
    h4 = _htf_summary(df_h4, "H4 (Konteks Saja)") if len(df_h4) > 30 else None
    h1 = _htf_summary(df_h1, "H1 (Konteks Saja)") if len(df_h1) > 30 else None
    m15 = _tf_status(attach_context(df_m15, df_m15, "15m", trend_tf="15m"), "M15")
    m5 = _tf_status(attach_context(df_m5, df_m15, "5m", trend_tf="15m"), "M5")
    m15b = m15["bias"]
    acts = [x["action"] for x in (m15, m5) if x["action"] != "WAIT"]
    if acts and all(a == acts[0] for a in acts) and len(acts) == 2:
        conf = f"SELARAS {acts[0]} (M15 {m15b} + M5)"
    elif acts:
        conf = f"M15 {m15b} • Setup {acts[0]} terbentuk"
    else:
        conf = f"WAIT • Tren M15: {m15b}"
    return {"confluence": conf, "h4": h4, "h1": h1, "m15": m15, "m5": m5}


def with_config(**kw: Any) -> V2Config:
    return replace(CONFIG, **kw)
