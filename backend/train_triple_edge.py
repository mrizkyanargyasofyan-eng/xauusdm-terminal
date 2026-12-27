from __future__ import annotations

import json
from pathlib import Path

from app.market_data import load_mt5_csv
from app.triple_edge import TRIPLE_CFG, backtest_triple_edge

REPORT_PATH = Path(__file__).resolve().parent / "models" / "triple_edge_report.json"


def main() -> None:
    df_m5 = load_mt5_csv("5m")
    df_m15 = load_mt5_csv("15m")
    df_m30 = load_mt5_csv("30m")
    df_h1 = load_mt5_csv("1h")
    df_h4 = load_mt5_csv("4h")
    print(f"Loaded M5={len(df_m5)}, M15={len(df_m15)}, M30={len(df_m30)}, H1={len(df_h1)}, H4={len(df_h4)}")

    report = backtest_triple_edge(df_m5, df_m15, df_h1, df_h4, TRIPLE_CFG, df_m30_raw=df_m30)
    f = report["full"]
    t = report["test_20"]
    print(
        f"\n[FULL 7Y {report['date_range']}] n={f['total_trades']} ({f['trades_per_day']}/day) "
        f"WR={f['win_rate']}% PF={f['profit_factor']} Net={f['net_r']:+.2f}R Exp={f['expectancy_r']:+.3f}R DD=-{f['max_drawdown_r']:.2f}R"
    )
    print("  Per Otak:")
    for b in f.get("by_brain", []):
        print(
            f"   {b['name']:<28} n={b['trades']:<4} ({b['trades_per_day']:.2f}/day) "
            f"WR={b['wr']:4.1f}% PF={b['pf']:.2f} Net={b['net_r']:+7.2f}R Exp={b['exp_r']:+.3f}R"
        )
    print("  Per Metode:")
    for s in f["by_setup"]:
        print(f"   [{s.get('brain', '')}] {s['name']:<38} n={s['trades']:<4} WR={s['wr']:4.1f}% Net={s['net_r']:+7.2f}R Exp={s['exp_r']:+.3f}R")
    print("   Per Year:", ", ".join(f"{y['year']}: {y['net_r']:+.1f}R ({y['wr']}%)" for y in f["by_year"]))

    print(
        f"\n[TEST 20% OUT-OF-SAMPLE] n={t['total_trades']} ({t['trades_per_day']}/day) "
        f"WR={t['win_rate']}% PF={t['profit_factor']} Net={t['net_r']:+.2f}R Exp={t['expectancy_r']:+.3f}R DD=-{t['max_drawdown_r']:.2f}R"
    )
    for b in t.get("by_brain", []):
        print(
            f"   {b['name']:<28} n={b['trades']:<4} ({b['trades_per_day']:.2f}/day) "
            f"WR={b['wr']:4.1f}% PF={b['pf']:.2f} Net={b['net_r']:+7.2f}R"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Saved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
