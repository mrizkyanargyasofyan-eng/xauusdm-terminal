from __future__ import annotations

from sklearn.metrics import roc_auc_score

from app.ai_model import V2_FEATURE_KEYS, XauAiModel
from app.market_data import add_indicators, load_mt5_csv
from app.strategy_v2 import CONFIG, backtest_v2, generate_v2, prepare_exec, simulate_event


def main() -> None:
    df_m15 = add_indicators(load_mt5_csv("15m"))
    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    oos_sets: list[tuple[str, object, list]] = []

    for tf in ("5m", "15m", "30m"):
        raw = load_mt5_csv(tf)
        if raw.empty:
            continue
        split = int(len(raw) * 0.70)
        tr_exec = add_indicators(raw.iloc[:split])
        trend_df = df_m15 if tf == "5m" else tr_exec
        train_df = prepare_exec(tr_exec, trend_df, tf, trend_tf="15m" if tf == "5m" else tf)
        events_tr, _ = generate_v2(train_df, CONFIG)

        wins_tf = 0
        for ev in events_tr:
            outcome, _, _ = simulate_event(train_df, ev, CONFIG)
            if outcome in ("OPEN", "TIMEOUT"):
                continue
            X_rows.append([ev.features.get(k, 0.0) for k in V2_FEATURE_KEYS])
            y_val = 1 if outcome == "WIN" else 0
            y_rows.append(y_val)
            wins_tf += y_val
        print(f"[{tf} TRAIN] bars={len(train_df)} events={len(events_tr)} wins={wins_tf}")

        oos_exec = add_indicators(raw.iloc[split:])
        oos_trend = df_m15 if tf == "5m" else oos_exec
        oos_df = prepare_exec(oos_exec, oos_trend, tf, trend_tf="15m" if tf == "5m" else tf)
        events_oos, _ = generate_v2(oos_df, CONFIG)
        oos_sets.append((tf, oos_df, events_oos))

    model = XauAiModel()
    meta = model.train_from_v2_samples(
        X_rows,
        y_rows,
        timeframe_label="M5+M15+M30 (No H1 Lock)",
        min_accept_prob=35.0,
    )
    print("\n=== TRAINED AI MODEL (Strictly 70% Train, No H1 Lock) ===")
    print(meta)

    print("\n=== OUT-OF-SAMPLE VALIDATION (Untouched 30% Latest Data, SL Zona, Spread=0.16) ===")
    for tf, oos_df, events_oos in oos_sets:
        bt_rules = backtest_v2(oos_df, events_oos, CONFIG, one_position=True, ai_model=None)
        ys, ps = [], []
        for ev in events_oos:
            outcome, _, _ = simulate_event(oos_df, ev, CONFIG)
            if outcome in ("WIN", "LOSS"):
                ys.append(1 if outcome == "WIN" else 0)
                ps.append(model.predict_confidence(ev.features))
        auc = roc_auc_score(ys, ps) if len(set(ys)) > 1 else 0.5
        print(
            f"  [{tf.upper()} OOS] n={bt_rules['total_trades']:<3} "
            f"W/L={bt_rules['wins']}/{bt_rules['losses']:<3} WR={bt_rules['win_rate']:4.1f}% "
            f"PF={bt_rules['profit_factor']:4.2f} Net={bt_rules['net_r']:+5.1f}R DD=-{bt_rules['max_drawdown_r']:.1f}R | OOS_AUC={auc:.3f}"
        )


if __name__ == "__main__":
    main()
