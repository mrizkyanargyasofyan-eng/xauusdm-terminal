from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score

from .strategy import TradeSignal, evaluate_candle

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "xau_ai_model.pkl"

V2_FEATURE_KEYS = [
    "raw_risk_pips",
    "raw_risk_atr",
    "atr",
    "is_pd",
    "is_asia",
    "is_box",
    "bars_since_break",
    "break_strength_atr",
    "wick_ratio",
    "body_atr",
    "ema50_dist_atr",
    "ema200_dist_atr",
    "rsi_dir",
    "h1_spread_atr",
    "hour_sin",
    "hour_cos",
]


@dataclass
class BacktestTrade:
    timestamp: int
    time_iso: str
    direction: str
    entry: float
    sl: float
    tp: float
    outcome: str
    pnl_r: float
    ai_confidence: float
    setup_type: str


class XauAiModel:
    def __init__(self) -> None:
        self.model: Any = None
        self.feature_keys: list[str] = list(V2_FEATURE_KEYS)
        self.min_accept_prob: float = 0.0
        self.metadata: dict[str, Any] = {
            "trained": False,
            "samples": 0,
            "win_rate_train": 0.0,
            "cv_accuracy": 0.0,
            "cv_auc": 0.5,
            "min_accept_prob": 0.0,
            "timeframe": "v2",
            "model_type": "ExtraTreesClassifier",
        }
        self.load()

    def load(self) -> None:
        if MODEL_PATH.exists():
            try:
                with open(MODEL_PATH, "rb") as f:
                    payload = pickle.load(f)
                self.model = payload.get("model")
                self.feature_keys = payload.get("feature_keys", list(V2_FEATURE_KEYS))
                self.min_accept_prob = float(payload.get("min_accept_prob", 0.0))
                self.metadata = payload.get("metadata", self.metadata)
            except Exception:
                self.model = None

    def save(self) -> None:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "feature_keys": self.feature_keys,
                    "min_accept_prob": self.min_accept_prob,
                    "metadata": self.metadata,
                },
                f,
            )

    def accepts(self, confidence: float) -> bool:
        return confidence >= self.min_accept_prob

    def predict_confidence(self, features: dict[str, float]) -> float:
        if self.model is None or not features:
            return 50.0
        x = np.array([[features.get(k, 0.0) for k in self.feature_keys]], dtype=float)
        proba = float(self.model.predict_proba(x)[0][1]) * 100.0
        return round(max(10.0, min(95.0, proba)), 1)

    def train_from_v2_samples(
        self,
        X_rows: list[list[float]],
        y_rows: list[int],
        timeframe_label: str = "M5+M15+M30+H1 (v2)",
        min_accept_prob: float = 35.0,
    ) -> dict[str, Any]:
        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)

        candidates = [
            ("GradientBoostingClassifier", GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.04, random_state=42)),
            ("RandomForestClassifier", RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=8, random_state=42)),
            ("ExtraTreesClassifier", ExtraTreesClassifier(n_estimators=200, max_depth=5, min_samples_leaf=8, random_state=42)),
        ]
        cv_folds = min(5, max(2, min(int(np.sum(y == 1)), int(np.sum(y == 0)))))

        best_name = ""
        best_clf = None
        best_auc = -1.0
        best_acc = 0.0

        for name, clf in candidates:
            auc = float(np.mean(cross_val_score(clf, X, y, cv=cv_folds, scoring="roc_auc")))
            acc = float(np.mean(cross_val_score(clf, X, y, cv=cv_folds, scoring="accuracy"))) * 100.0
            if auc > best_auc:
                best_auc = auc
                best_acc = acc
                best_name = name
                best_clf = clf

        assert best_clf is not None
        best_clf.fit(X, y)
        self.model = best_clf
        self.feature_keys = list(V2_FEATURE_KEYS)
        # Only use AI as hard entry gate if CV AUC shows real signal (>0.54); otherwise use as advisory score
        self.min_accept_prob = min_accept_prob if best_auc >= 0.54 else 0.0

        self.metadata = {
            "trained": True,
            "samples": int(len(X)),
            "win_rate_train": round(float(np.mean(y)) * 100.0, 1),
            "cv_accuracy": round(best_acc, 1),
            "cv_auc": round(best_auc, 3),
            "min_accept_prob": self.min_accept_prob,
            "timeframe": timeframe_label,
            "model_type": best_name,
        }
        self.save()
        return self.metadata


def _simulate_trade_outcome(
    df: pd.DataFrame,
    entry_idx: int,
    direction: str,
    sl: float,
    tp: float,
    max_bars: int = 48,
) -> tuple[str, float]:
    end_idx = min(len(df), entry_idx + 1 + max_bars)
    for j in range(entry_idx + 1, end_idx):
        bar_high = float(df.iloc[j]["high"])
        bar_low = float(df.iloc[j]["low"])
        if direction == "BUY":
            if bar_low <= sl:
                return "LOSS", -1.0
            if bar_high >= tp:
                return "WIN", 2.0
        else:
            if bar_high >= sl:
                return "LOSS", -1.0
            if bar_low <= tp:
                return "WIN", 2.0
    return "OPEN", 0.0


def run_backtest(
    df: pd.DataFrame,
    ai_model: XauAiModel,
    min_ai_confidence: float = 0.0,
    min_cooldown: int = 4,
) -> dict[str, Any]:
    trades: list[BacktestTrade] = []
    last_idx = -min_cooldown
    equity_r = 0.0
    peak_r = 0.0
    max_dd_r = 0.0
    equity_curve: list[dict[str, Any]] = []

    for idx in range(45, len(df) - 1):
        if idx - last_idx < min_cooldown:
            continue
        sig: TradeSignal = evaluate_candle(df, idx, ai_predictor=ai_model)
        if sig.direction not in ("BUY", "SELL") or sig.entry is None or sig.sl is None or sig.tp is None:
            continue
        if sig.ai_confidence < min_ai_confidence:
            continue

        outcome, pnl_r = _simulate_trade_outcome(df, idx, sig.direction, sig.sl, sig.tp)
        trades.append(
            BacktestTrade(
                timestamp=sig.timestamp,
                time_iso=sig.time_iso,
                direction=sig.direction,
                entry=sig.entry,
                sl=sig.sl,
                tp=sig.tp,
                outcome=outcome,
                pnl_r=pnl_r,
                ai_confidence=sig.ai_confidence,
                setup_type=sig.setup_type,
            )
        )
        if outcome in ("WIN", "LOSS"):
            equity_r += pnl_r
            peak_r = max(peak_r, equity_r)
            max_dd_r = max(max_dd_r, peak_r - equity_r)
            equity_curve.append({"time": sig.time_iso, "equity_r": round(equity_r, 2)})
        last_idx = idx

    closed = [t for t in trades if t.outcome in ("WIN", "LOSS")]
    wins = [t for t in closed if t.outcome == "WIN"]
    losses = [t for t in closed if t.outcome == "LOSS"]

    total_closed = len(closed)
    win_rate = round((len(wins) / total_closed) * 100.0, 1) if total_closed > 0 else 0.0
    gross_profit = sum(t.pnl_r for t in wins)
    gross_loss = abs(sum(t.pnl_r for t in losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (round(gross_profit, 2) if gross_profit > 0 else 0.0)

    return {
        "total_trades": len(trades),
        "closed_trades": total_closed,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "net_r": round(equity_r, 2),
        "max_drawdown_r": round(max_dd_r, 2),
        "equity_curve": equity_curve,
        "trades": [asdict(t) for t in reversed(trades[-30:])],
    }
