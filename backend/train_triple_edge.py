from __future__ import annotations

import json
from pathlib import Path

from app.five_brains import backtest_five_brains
from app.market_data import load_mt5_csv
from app.triple_edge import TRIPLE_CFG

REPORT_PATH = Path(__file__).resolve().parent / "models" / "triple_edge_report.json"


def main() -> None:
    df_m1 = load_mt5_csv("1m")
    df_m5 = load_mt5_csv("5m")
    df_m15 = load_mt5_csv("15m")
    df_m30 = load_mt5_csv("30m")
    df_h1 = load_mt5_csv("1h")
    df_h4 = load_mt5_csv("4h")
    print(f"Loaded M1={len(df_m1)}, M5={len(df_m5)}, M15={len(df_m15)}, M30={len(df_m30)}, H1={len(df_h1)}, H4={len(df_h4)}")

    report = backtest_five_brains(df_m1, df_m5, df_m15, df_m30, df_h1, df_h4, TRIPLE_CFG)
    f = report["full"]
    t = report["test_20"]
    y26 = report["year_2026"]
    print(
        f"\n[FULL 7Y M1-VERIFIED {report['date_range']}] n={f['total_trades']} ({f['trades_per_day']}/day) "
        f"WR={f['win_rate']}% PF={f['profit_factor']} Net={f['net_r']:+.2f}R Exp={f['expectancy_r']:+.3f}R "
        f"DD=-{f['max_drawdown_r']:.2f}R avgSL=${f['avg_sl_usd']:.2f}"
    )
    print("  Per Otak Besar:")
    for b in f.get("by_brain", []):
        print(
            f"   {b['name']:<22} [{b['members']:<28}] n={b['trades']:<4} ({b['trades_per_day']:.2f}/d) "
            f"WR={b['wr']:4.1f}% PF={b['pf']:.2f} Net={b['net_r']:+7.2f}R avgSL=${b['avg_sl_usd']:.2f}"
        )
    print("  Per Konfluensi:")
    for c in f.get("by_confluence", []):
        print(f"   {c['tier']:<16} n={c['trades']:<4} WR={c['wr']:4.1f}% PF={c['pf']:.2f} Net={c['net_r']:+7.2f}R Exp={c['exp_r']:+.3f}R")
    print("  Per Tahun:", ", ".join(f"{y['year']}: {y['net_r']:+.1f}R ({y['wr']}%)" for y in f["by_year"]))

    print(
        f"\n[TEST 20% OOS] n={t['total_trades']} ({t['trades_per_day']}/day) "
        f"WR={t['win_rate']}% PF={t['profit_factor']} Net={t['net_r']:+.2f}R DD=-{t['max_drawdown_r']:.2f}R"
    )
    print(
        f"[2026] n={y26['total_trades']} ({y26['trades_per_day']}/day) "
        f"WR={y26['win_rate']}% PF={y26['profit_factor']} Net={y26['net_r']:+.2f}R DD=-{y26['max_drawdown_r']:.2f}R avgSL=${y26['avg_sl_usd']:.2f}"
    )
    print("  Bulanan 2026:", " ".join(f"B{m['month']:02d}:{m['net_r']:+.1f}({m['trades']},{m['wr']:.0f}%)" for m in y26["by_month"]))

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
