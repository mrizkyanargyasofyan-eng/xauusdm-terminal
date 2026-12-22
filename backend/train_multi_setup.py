from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.market_data import load_mt5_csv
from app.multi_setup import (
    FEATURE_KEYS,
    MODEL_PATH,
    MULTI_CFG,
    _simulate_partial,
    generate_candidates,
    prepare_multi_df,
    run_multi_backtest,
)

REPORT_PATH = Path(__file__).resolve().parent / "models" / "multi_setup_report.json"


def main() -> None:
    df_m5 = load_mt5_csv("5m")
    df_m15 = load_mt5_csv("15m")
    df_h1 = load_mt5_csv("1h")
    df_h4 = load_mt5_csv("4h")
    print(f"Loaded M5={len(df_m5)}, M15={len(df_m15)}, H1={len(df_h1)}, H4={len(df_h4)}")

    df = prepare_multi_df(df_m5, df_m15, df_h1, df_h4)
    cands = generate_candidates(df, df_h1, df_h4, MULTI_CFG, respect_session=True)
    print(f"Total candidates (respect_session=True): {len(cands)}")

    # Split strictly chronologically by candidate order (60% Train / 20% Val / 20% Test)
    n_c = len(cands)
    k_tr = int(n_c * 0.60)
    k_va = int(n_c * 0.80)
    c_tr = cands[:k_tr]
    c_va = cands[k_tr:k_va]
    c_te = cands[k_va:]
    i_va = c_te[0].idx if c_te else len(df) - 1
    df_te = df.iloc[i_va:]
    print(f"Split candidates -> Train={len(c_tr)} | Val={len(c_va)} | Test={len(c_te)}")

    # Baseline backtests (Rules Only, max 12/day)
    bt_all = run_multi_backtest(df, cands, MULTI_CFG, max_trades_day=12)
    print(
        f"\n[BASELINE FULL] n={bt_all['total_trades']} ({bt_all['trades_per_day']}/day) "
        f"TP1_WR={bt_all['win_rate_tp1']}% PF={bt_all['profit_factor']} Net={bt_all['net_r']:+.2f}R Exp={bt_all['expectancy_r']:+.3f}R DD=-{bt_all['max_drawdown_r']:.2f}R"
    )
    for s in bt_all["by_setup"]:
        print(f"   {s['name']:<24} n={s['trades']:<4} TP1_WR={s['tp1_wr']:4.1f}% Net={s['net_r']:+6.2f}R Exp={s['exp_r']:+.3f}R")

    # Label Train / Val / Test candidates
    hi, lo, cl, spr = df["high"].values, df["low"].values, df["close"].values, df["spread"].values

    def _xy(cs):
        X, y, rs = [], [], []
        for c in cs:
            lbl, pnl_r, _, _ = _simulate_partial(hi, lo, cl, c, float(spr[c.idx]), MULTI_CFG)
            X.append([c.features[k] for k in FEATURE_KEYS])
            y.append(lbl)
            rs.append(pnl_r)
        return np.array(X, dtype=float), np.array(y, dtype=int), np.array(rs, dtype=float)

    X_tr, y_tr, _ = _xy(c_tr)
    X_va, y_va, r_va = _xy(c_va)
    X_te, y_te, _ = _xy(c_te)

    # Train simple regularized models on Train only
    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500)),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42),
    }

    best_name, best_model, best_val_auc = "", None, -1.0
    for name, mdl in models.items():
        if len(set(y_tr)) < 2:
            continue
        mdl.fit(X_tr, y_tr)
        p_va = mdl.predict_proba(X_va)[:, 1]
        auc_va = float(roc_auc_score(y_va, p_va)) if len(set(y_va)) > 1 else 0.5
        print(f"  Model {name:<20}: Val AUC = {auc_va:.3f}")
        if auc_va > best_val_auc:
            best_val_auc = auc_va
            best_name = name
            best_model = mdl

    # Calibrate p* on Validation set maximizing expectancy (keeping >= 15% of val trades)
    best_p_star = 0.0
    best_val_exp = float(np.mean(r_va)) if len(r_va) else -99.0
    if best_model is not None and len(X_va) > 0:
        p_va = best_model.predict_proba(X_va)[:, 1]
        for th in np.linspace(0.30, 0.70, 17):
            mask = p_va >= th
            if mask.sum() < max(20, int(0.15 * len(X_va))):
                continue
            exp_th = float(np.mean(r_va[mask]))
            if exp_th > best_val_exp:
                best_val_exp = exp_th
                best_p_star = round(float(th), 3)

    # Rebase indices for Test DataFrame slice
    c_te_local = []
    for c in c_te:
        cc = type(c)(**{**c.__dict__, "idx": c.idx - i_va})
        c_te_local.append(cc)

    bt_te_base = run_multi_backtest(df_te, c_te_local, MULTI_CFG, max_trades_day=12)
    bt_te_ai = run_multi_backtest(df_te, c_te_local, MULTI_CFG, ai_model=best_model, p_star=best_p_star, max_trades_day=12)
    test_auc = (
        float(roc_auc_score(y_te, best_model.predict_proba(X_te)[:, 1]))
        if (best_model is not None and len(set(y_te)) > 1)
        else 0.5
    )
    ai_enabled = bool(
        best_model is not None
        and best_p_star > 0.0
        and bt_te_ai["total_trades"] >= 15
        and bt_te_ai["expectancy_r"] > bt_te_base["expectancy_r"]
    )

    print(f"\n=== FINAL UNTOUCHED 20% TEST SET ===")
    print(f"  Baseline Rules : n={bt_te_base['total_trades']} ({bt_te_base['trades_per_day']}/day) TP1_WR={bt_te_base['win_rate_tp1']}% PF={bt_te_base['profit_factor']} Net={bt_te_base['net_r']:+.2f}R Exp={bt_te_base['expectancy_r']:+.3f}R DD=-{bt_te_base['max_drawdown_r']:.2f}R")
    print(f"  With AI (p*>={best_p_star:.2f}): n={bt_te_ai['total_trades']} ({bt_te_ai['trades_per_day']}/day) TP1_WR={bt_te_ai['win_rate_tp1']}% PF={bt_te_ai['profit_factor']} Net={bt_te_ai['net_r']:+.2f}R Exp={bt_te_ai['expectancy_r']:+.3f}R DD=-{bt_te_ai['max_drawdown_r']:.2f}R | Test_AUC={test_auc:.3f}")
    print(f"  AI Gate Enabled: {ai_enabled} (best_model={best_name}, val_auc={best_val_auc:.3f})")

    # Save model & report
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(
            {
                "model": best_model,
                "p_star": best_p_star,
                "ai_enabled": ai_enabled,
                "model_name": best_name,
                "val_auc": round(best_val_auc, 3),
                "test_auc": round(test_auc, 3),
            },
            f,
        )

    bt_all["trades"] = bt_all["trades"][:40]
    bt_te_base["trades"] = bt_te_base["trades"][:40]
    bt_te_ai["trades"] = bt_te_ai["trades"][:40]
    report = {
        "model_info": {
            "model_name": best_name,
            "train_samples": int(len(X_tr)),
            "val_samples": int(len(X_va)),
            "test_samples": int(len(X_te)),
            "val_auc": round(best_val_auc, 3),
            "test_auc": round(test_auc, 3),
            "p_star": best_p_star,
            "ai_enabled": ai_enabled,
        },
        "baseline_full": bt_all,
        "test_baseline": bt_te_base,
        "test_ai": bt_te_ai,
        "source": f"MT5 XAUUSDm ({len(df_m5)} bar M5, spread nyata + slippage 0.10)",
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
