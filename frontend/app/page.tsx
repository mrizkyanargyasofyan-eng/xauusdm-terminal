"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  RefreshCw,
  ShieldAlert,
  Target,
  XCircle,
} from "lucide-react";
import TradingChart from "./components/TradingChart";
import { MarketPayload, TripleBacktestReport, TripleStats } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
const WS_BASE = API_BASE.replace(/^http/, "ws");
const TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h"] as const;

function formatCountdown(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const secs = s % 60;
  if (hrs > 0) return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function splitPipette(val: number): { main: string; pip: string } {
  const fixed = val.toFixed(3);
  return { main: fixed.slice(0, -1), pip: fixed.slice(-1) };
}

export default function Home() {
  const [timeframe, setTimeframe] = useState<(typeof TIMEFRAMES)[number]>("15m");
  const [data, setData] = useState<MarketPayload | null>(null);
  const [report, setReport] = useState<TripleBacktestReport | null>(null);
  const [liveStats, setLiveStats] = useState<TripleStats | null>(null);
  const [activeTab, setActiveTab] = useState<"live" | "full">("live");
  const [methodFilter, setMethodFilter] = useState<"ALL" | "M1" | "M3" | "M4">("ALL");
  const [loading, setLoading] = useState(true);
  const [wsConnected, setWsConnected] = useState(false);
  const [tickUp, setTickUp] = useState<boolean>(true);
  const prevPriceRef = useRef<number | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const fetchInitial = useCallback(async (tf: string) => {
    setLoading(true);
    try {
      const [mRes, bRes, lRes] = await Promise.all([
        fetch(`${API_BASE}/api/market?timeframe=${tf}&limit=250`),
        fetch(`${API_BASE}/api/backtest`),
        fetch(`${API_BASE}/api/live-trades`),
      ]);
      if (mRes.ok) setData(await mRes.json());
      if (bRes.ok) setReport(await bRes.json());
      if (lRes.ok) setLiveStats(await lRes.json());
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchInitial(timeframe);
  }, [timeframe, fetchInitial]);

  // Auto-sync statistik & riwayat live tanpa perlu refresh halaman
  useEffect(() => {
    const id = setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/live-trades`);
        if (res.ok) setLiveStats(await res.json());
      } catch {
        // ignore
      }
    }, 10000);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const connect = () => {
      if (!active) return;
      if (wsRef.current) wsRef.current.close();
      const ws = new WebSocket(`${WS_BASE}/ws/stream?timeframe=${timeframe}`);
      wsRef.current = ws;
      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        if (active) timer = setTimeout(connect, 1500);
      };
      ws.onerror = () => setWsConnected(false);
      ws.onmessage = (e) => {
        try {
          const p: MarketPayload = JSON.parse(e.data);
          if (prevPriceRef.current !== null && p.price !== prevPriceRef.current) {
            setTickUp(p.price >= prevPriceRef.current);
          }
          prevPriceRef.current = p.price;
          setData(p);
          setLoading(false);
        } catch {
          // ignore
        }
      };
    };
    connect();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
      if (wsRef.current) wsRef.current.close();
    };
  }, [timeframe]);

  const priceParts = splitPipette(data?.price ?? 0);
  const sig = data?.signal ?? null;
  const isBuy = sig?.direction === "BUY";
  const isSell = sig?.direction === "SELL";
  const isRunning = sig?.setup_type === "RUNNING_TRADE" && (isBuy || isSell);
  const aba = data?.aba_aba ?? null;
  const pnlUsd =
    isRunning && sig?.entry != null && data?.price != null
      ? isBuy
        ? data.price - sig.entry
        : sig.entry - data.price
      : null;
  const slDistUsd =
    isRunning && sig?.entry != null && sig?.sl != null ? Math.abs(sig.entry - sig.sl) : null;
  const slDistPips = slDistUsd !== null ? slDistUsd * 10 : null;
  const pnlR =
    pnlUsd !== null && slDistUsd !== null && slDistUsd > 0 ? pnlUsd / slDistUsd : null;
  const isBlocked = data?.session === "BLOCK";
  const m3ActiveNow = data?.session !== "LATE_NY";
  const isHighSpread =
    data?.spread != null && data?.max_spread != null && data.spread > data.max_spread;

  // Progress bar jarak harga di dalam Base M1 (Entry vs Batal)
  let baseProgressPct: number | null = null;
  let distToEntryUsd: number | null = null;
  let distToCancelUsd: number | null = null;
  if (aba && aba.setup === "M1" && data?.base_high != null && data?.base_low != null) {
    const bh = data.base_high;
    const bl = data.base_low;
    const span = Math.max(bh - bl, 0.01);
    const isBuyAba = aba.direction === "BUY";
    distToEntryUsd = Math.max(0, isBuyAba ? bh - data.price : data.price - bl);
    distToCancelUsd = Math.max(0, isBuyAba ? data.price - bl : bh - data.price);
    const rawPct = isBuyAba ? ((data.price - bl) / span) * 100 : ((bh - data.price) / span) * 100;
    baseProgressPct = Math.max(0, Math.min(100, rawPct));
  }

  const activeStats = activeTab === "live" ? liveStats : (report?.full ?? null);

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900 font-sans">
      {/* Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20 shadow-xs">
        <div className="max-w-[1440px] mx-auto px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div
              className={`px-3.5 py-1.5 rounded-lg border font-mono transition-colors ${
                tickUp
                  ? "bg-emerald-50 border-emerald-200 text-[#089981]"
                  : "bg-rose-50 border-rose-200 text-[#f23645]"
              }`}
            >
              <div className="text-[10px] font-sans font-semibold uppercase tracking-wider text-slate-500">
                Harga Live XAUUSDm
              </div>
              <div className="text-lg font-bold leading-tight">
                {data ? (
                  <>
                    {priceParts.main}
                    <sup className="text-[11px] ml-0.5">{priceParts.pip}</sup>
                  </>
                ) : (
                  "--"
                )}
              </div>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-bold text-sm text-slate-900">
                  XAUUSDm • {timeframe.toUpperCase()}
                </span>
                <span
                  className={`text-[10px] px-2 py-0.5 rounded-full font-semibold flex items-center gap-1 ${
                    wsConnected
                      ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
                      : "bg-slate-100 text-slate-500 border border-slate-200"
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      wsConnected ? "bg-emerald-500 animate-pulse" : "bg-slate-400"
                    }`}
                  />
                  {wsConnected ? "LIVE" : "CONNECTING"}
                </span>
              </div>
              <div className="text-xs text-slate-500 flex flex-wrap items-center gap-x-2 gap-y-0.5">
                <span>Triple-Edge: M1 Base • M3 FVG • M4 SNR (dalam pengembangan)</span>
                {data && (
                  <>
                    <span className="text-slate-400">
                      • <Clock className="w-3 h-3 inline mr-0.5" />
                      {data.session}
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">
                      M1: 24J
                    </span>
                    <span
                      className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                        m3ActiveNow
                          ? "bg-indigo-50 text-indigo-700 border-indigo-200"
                          : "bg-slate-100 text-slate-500 border-slate-200"
                      }`}
                    >
                      M3: {m3ActiveNow ? "ON" : "OFF"}
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-amber-50 text-amber-700 border border-amber-200">
                      M4: 24J
                    </span>
                    <span className="text-[10px] font-mono text-slate-500">
                      Spread: ${data.spread?.toFixed(2)}
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-4">
            {data && (
              <div className="hidden sm:block border-l border-slate-200 pl-4">
                <div className="text-[10px] text-slate-400 uppercase font-semibold">
                  Tutup Candle {timeframe.toUpperCase()}
                </div>
                <div className="text-sm font-mono font-bold text-[#089981]">
                  {formatCountdown(data.candle_seconds_left)}
                </div>
              </div>
            )}
            <div className="flex bg-slate-100 rounded-lg p-0.5 border border-slate-200">
              {TIMEFRAMES.map((tf) => (
                <button
                  key={tf}
                  onClick={() => setTimeframe(tf)}
                  className={`px-2.5 py-1 text-xs font-bold rounded-md transition cursor-pointer ${
                    timeframe === tf ? "bg-[#1d75d8] text-white" : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {tf.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-[1440px] mx-auto px-4 py-4 space-y-4">
        {(isBlocked || isHighSpread) && (
          <div className="flex flex-wrap items-center gap-2 px-3.5 py-2 rounded-lg bg-amber-50 border border-amber-300 text-amber-800 text-xs font-medium">
            <ShieldAlert className="w-4 h-4 shrink-0" />
            {isBlocked && (
              <span>
                <strong>Sesi BLOCK:</strong> Di luar jam aktif (07:00–20:00 UTC). Sinyal baru dikunci.
              </span>
            )}
            {isHighSpread && (
              <span>
                <strong>Spread Tinggi:</strong> ${data?.spread?.toFixed(2)} &gt; batas ${data?.max_spread?.toFixed(2)}.
              </span>
            )}
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Left: Chart + Live/Backtest Report (muncul kedua di HP agar ABA-ABA/RUNNING di atas) */}
          <div className="order-2 lg:order-1 lg:col-span-8 space-y-4">
            <div className="bg-white border border-slate-200 rounded-xl p-3 shadow-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2 px-1">
                <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-amber-500 inline-block" /> EMA 20
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-sky-600 inline-block" /> EMA 50
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-slate-500 inline-block" /> M1 Base (M15)
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-indigo-500 inline-block" /> M3 FVG (M15)
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-rose-500 inline-block" /> SNR R (M4)
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-emerald-600 inline-block" /> SNR S (M4)
                  </span>
                </div>
                {loading && (
                  <span className="text-xs text-slate-500 flex items-center gap-1">
                    <RefreshCw className="w-3 h-3 animate-spin" /> Memuat...
                  </span>
                )}
              </div>

              <TradingChart
                candles={data?.candles ?? []}
                ema20={data?.ema20 ?? []}
                ema50={data?.ema50 ?? []}
                signal={sig}
                tp1={data?.tp1 ?? null}
                tp2={data?.tp2 ?? null}
                baseHigh={data?.base_high ?? null}
                baseLow={data?.base_low ?? null}
                supplyZone={data?.supply_zone ?? null}
                demandZone={data?.demand_zone ?? null}
                fvgZone={data?.fvg_zone ?? null}
              />
            </div>

            {/* 7-Year Backtest Report */}
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
                <div className="flex gap-2">
                  <button
                    onClick={() => setActiveTab("live")}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer ${
                      activeTab === "live" ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-600"
                    }`}
                  >
                    Riwayat Trade
                  </button>
                  <button
                    onClick={() => setActiveTab("full")}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer ${
                      activeTab === "full" ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-600"
                    }`}
                  >
                    Referensi Backtest 7 Thn
                  </button>
                </div>
                {activeTab === "live" ? (
                  <span className="text-[11px] font-mono text-slate-500">
                    Riwayat live otomatis tercatat saat TP / SL kena
                  </span>
                ) : (
                  report?.bars && (
                    <span className="text-[11px] font-mono text-slate-500">
                      M5 {report.bars.m5.toLocaleString()} • M15 {report.bars.m15.toLocaleString()} bar
                    </span>
                  )
                )}
              </div>

              {activeStats && (
                <>
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                    <StatBox label="Total Trade" value={`${activeStats.total_trades} (${activeStats.trades_per_day}/hr)`} />
                    <StatBox
                      label="Win Rate"
                      value={`${activeStats.win_rate}%`}
                      accent={activeStats.win_rate >= 48 ? "emerald" : "amber"}
                    />
                    <StatBox
                      label="Profit Factor"
                      value={String(activeStats.profit_factor)}
                      accent={activeStats.profit_factor >= 1.05 ? "emerald" : "rose"}
                    />
                    <StatBox
                      label="Net Return (R)"
                      value={`${activeStats.net_r >= 0 ? "+" : ""}${activeStats.net_r}R`}
                      accent={activeStats.net_r >= 0 ? "emerald" : "rose"}
                    />
                    <StatBox
                      label="Expectancy"
                      value={`${activeStats.expectancy_r >= 0 ? "+" : ""}${activeStats.expectancy_r}R`}
                      accent={activeStats.expectancy_r >= 0 ? "emerald" : "rose"}
                    />
                  </div>

                  {/* Per-Setup Breakdown */}
                  {activeStats.by_setup.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs text-left">
                        <thead className="text-slate-500 border-b border-slate-200">
                          <tr>
                            <th className="py-1.5 pr-3">Metode</th>
                            <th className="py-1.5 pr-3">Trade</th>
                            <th className="py-1.5 pr-3">Win Rate</th>
                            <th className="py-1.5 pr-3">Net (R)</th>
                            <th className="py-1.5">Expectancy</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {activeStats.by_setup.map((s) => (
                            <tr key={s.setup}>
                              <td className="py-1.5 pr-3 font-semibold text-slate-800">{s.name}</td>
                              <td className="py-1.5 pr-3 font-mono">{s.trades}</td>
                              <td className="py-1.5 pr-3 font-mono">{s.wr}%</td>
                              <td className={`py-1.5 pr-3 font-mono font-bold ${s.net_r >= 0 ? "text-[#089981]" : "text-[#f23645]"}`}>
                                {s.net_r >= 0 ? "+" : ""}
                                {s.net_r}R
                              </td>
                              <td className={`py-1.5 font-mono ${s.exp_r >= 0 ? "text-[#089981]" : "text-[#f23645]"}`}>
                                {s.exp_r >= 0 ? "+" : ""}
                                {s.exp_r}R
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {/* Per-Year Consistency */}
                  {activeStats.by_year.length > 0 && (
                    <div className="flex flex-wrap gap-2 pt-2 border-t border-slate-100">
                      {activeStats.by_year.map((y) => (
                        <div
                          key={y.year}
                          className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-mono ${
                            y.net_r >= 0
                              ? "bg-emerald-50 border-emerald-200 text-emerald-800"
                              : "bg-rose-50 border-rose-200 text-rose-700"
                          }`}
                        >
                          <span className="font-bold">{y.year}:</span> {y.net_r >= 0 ? "+" : ""}
                          {y.net_r}R <span className="text-slate-500">({y.wr}%, n={y.trades})</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Trade History Table */}
                  {activeStats.trades.length > 0 ? (() => {
                    const filteredTrades =
                      methodFilter === "ALL"
                        ? activeStats.trades
                        : activeStats.trades.filter((t) => t.setup === methodFilter);
                    return (
                    <div className="pt-2 border-t border-slate-200 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="text-xs font-bold uppercase tracking-wider text-slate-500">
                          {activeTab === "live"
                            ? `Riwayat Trade Live (${filteredTrades.length} tampil • total semua ${activeStats.total_trades}, WR ${activeStats.win_rate}%)`
                            : `Riwayat Trade Referensi (${filteredTrades.length} tampil • WR semua ${activeStats.win_rate}%)`}
                        </div>
                        <div className="flex items-center gap-1">
                          {(["ALL", "M1", "M3", "M4"] as const).map((mf) => (
                            <button
                              key={mf}
                              onClick={() => setMethodFilter(mf)}
                              className={`px-2 py-0.5 rounded text-[11px] font-semibold cursor-pointer border ${
                                methodFilter === mf
                                  ? "bg-slate-900 text-white border-slate-900"
                                  : "bg-white text-slate-600 border-slate-200 hover:bg-slate-100"
                              }`}
                            >
                              {mf === "ALL" ? "Semua" : mf}
                            </button>
                          ))}
                        </div>
                      </div>
                      <div className="overflow-x-auto max-h-[260px] overflow-y-auto border border-slate-200 rounded-lg">
                        <table className="w-full text-[11px] text-left">
                          <thead className="bg-slate-50 text-slate-500 sticky top-0 border-b border-slate-200">
                            <tr>
                              <th className="py-1.5 px-2.5">Waktu (UTC)</th>
                              <th className="py-1.5 px-2">Metode</th>
                              <th className="py-1.5 px-2">Arah</th>
                              <th className="py-1.5 px-2">TF</th>
                              <th className="py-1.5 px-2">Entry</th>
                              <th className="py-1.5 px-2">SL</th>
                              <th className="py-1.5 px-2">TP2</th>
                              <th className="py-1.5 px-2">Hasil</th>
                              <th className="py-1.5 px-2">Alasan Entry</th>
                              <th className="py-1.5 px-2.5 text-right">PnL (R)</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 font-mono">
                            {filteredTrades.map((t, i) => (
                              <tr key={`${t.timestamp}-${i}`} className="hover:bg-slate-50/70">
                                <td className="py-1.5 px-2.5 text-slate-600 whitespace-nowrap">
                                  {t.time_iso.slice(0, 16).replace("T", " ")}
                                </td>
                                <td className="py-1.5 px-2 font-sans font-semibold text-slate-800">{t.setup}</td>
                                <td
                                  className={`py-1.5 px-2 font-bold ${
                                    t.direction === "BUY" ? "text-[#089981]" : "text-[#f23645]"
                                  }`}
                                >
                                  {t.direction}
                                </td>
                                <td className="py-1.5 px-2 text-slate-500">{t.timeframe}</td>
                                <td className="py-1.5 px-2">{t.entry.toFixed(2)}</td>
                                <td className="py-1.5 px-2 text-rose-600">{t.sl.toFixed(2)}</td>
                                <td className="py-1.5 px-2 text-emerald-600">{t.tp2.toFixed(2)}</td>
                                <td className="py-1.5 px-2 font-sans text-slate-700">{t.outcome}</td>
                                <td className="py-1.5 px-2 font-sans text-slate-600 max-w-[220px]">
                                  {t.entry_reason || "-"}
                                </td>
                                <td
                                  className={`py-1.5 px-2.5 text-right font-bold ${
                                    t.pnl_r >= 0 ? "text-[#089981]" : "text-[#f23645]"
                                  }`}
                                >
                                  {t.pnl_r >= 0 ? "+" : ""}
                                  {t.pnl_r.toFixed(2)}R
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                    );
                  })() : (
                    <div className="pt-2 border-t border-slate-200 text-xs text-slate-500 py-4 text-center">
                      Belum ada riwayat trade live. Setiap sinyal yang selesai (TP / SL) mulai sekarang akan otomatis tercatat di sini.
                    </div>
                  )}
                </>
              )}
            </div>
          </div>

          {/* Right: Regime, Signal / ABA-ABA & Method Status (muncul paling atas di HP) */}
          <div className="order-1 lg:order-2 lg:col-span-4 space-y-4">
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-500">
                <Activity className="w-4 h-4 text-[#1d75d8]" /> Konteks Pasar
              </div>
              <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="p-2 rounded bg-slate-50 border border-slate-200">
                  <div className="text-[10px] text-slate-400">Tren M15</div>
                  <div className="font-bold text-slate-900">{data?.regime ?? "--"}</div>
                </div>
                <div
                  className={`p-2 rounded border ${
                    isBlocked ? "bg-amber-50 border-amber-300" : "bg-slate-50 border-slate-200"
                  }`}
                >
                  <div className="text-[10px] text-slate-400">Sesi</div>
                  <div className={`font-bold ${isBlocked ? "text-amber-700" : "text-slate-900"}`}>
                    {data?.session ?? "--"}
                  </div>
                </div>
                <div className="p-2 rounded bg-slate-50 border border-slate-200">
                  <div className="text-[10px] text-slate-400">Bias H4</div>
                  <div className="font-bold text-slate-900">{data?.h4_bias ?? "--"}</div>
                </div>
              </div>
            </div>

            {/* Active Signal or ABA-ABA Card */}
            <div
              className={`rounded-xl border p-4 shadow-xs space-y-3 ${
                isBuy
                  ? "bg-emerald-50 border-emerald-300"
                  : isSell
                  ? "bg-rose-50 border-rose-300"
                  : aba
                  ? "bg-amber-50 border-amber-300"
                  : "bg-white border-slate-200"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-600 flex items-center gap-1.5">
                  <Target className="w-3.5 h-3.5" />
                  {isRunning ? "Posisi Aktif" : aba ? "ABA-ABA Sebelum Entry" : "Sinyal Triple-Edge"}
                </span>
                <div className="flex items-center gap-1.5">
                  <span
                    className={`px-2.5 py-1 rounded-full text-xs font-bold ${
                      isBuy
                        ? "bg-[#089981] text-white"
                        : isSell
                        ? "bg-[#f23645] text-white"
                        : aba
                        ? "bg-amber-500 text-white"
                        : "bg-slate-200 text-slate-700"
                    }`}
                  >
                    {isRunning ? `RUNNING ${sig?.direction}` : aba ? `SIAP ${aba.direction}` : "WAIT"}
                  </span>
                  {isRunning && (
                    <span className="px-2 py-1 rounded text-[10px] font-semibold bg-white border border-slate-200 text-slate-500">
                      Otomatis TP/SL
                    </span>
                  )}
                </div>
              </div>

              {isRunning && pnlUsd !== null && (
                <div className="px-3 py-2 rounded-lg bg-white border border-slate-200 text-xs space-y-1 font-mono">
                  <div className="flex justify-between">
                    <span className="font-sans text-slate-500">Floating P&amp;L</span>
                    <span className={`font-bold ${pnlUsd >= 0 ? "text-[#089981]" : "text-[#f23645]"}`}>
                      {pnlUsd >= 0 ? "+" : ""}
                      {pnlUsd.toFixed(2)}$
                      {pnlR !== null && ` (${pnlR >= 0 ? "+" : ""}${pnlR.toFixed(2)}R)`}
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-600">
                    Risiko SL:{" "}
                    {slDistUsd !== null ? `${slDistUsd.toFixed(2)}$ (${slDistPips?.toFixed(0)} pip)` : "--"}
                  </div>
                </div>
              )}

              {isRunning && sig ? (
                <div className="space-y-2">
                  <div className="grid grid-cols-2 gap-2 text-xs">
                    <div className="bg-white border border-slate-200 rounded-lg p-2">
                      <div className="text-[10px] text-sky-600 font-semibold">ENTRY</div>
                      <div className="font-bold font-mono">{sig.entry?.toFixed(2)}</div>
                    </div>
                    <div className="bg-white border border-rose-200 rounded-lg p-2">
                      <div className="text-[10px] text-rose-600 font-semibold">SL</div>
                      <div className="font-bold font-mono text-rose-700">{sig.sl?.toFixed(2)}</div>
                    </div>
                    <div className="bg-white border border-emerald-200 rounded-lg p-2">
                      <div className="text-[10px] text-emerald-600 font-semibold">
                        TP1 (1:1) {data?.tp1_hit ? "✓" : ""}
                      </div>
                      <div className="font-bold font-mono text-emerald-700">{data?.tp1?.toFixed(2)}</div>
                    </div>
                    <div className="bg-white border border-emerald-300 rounded-lg p-2">
                      <div className="text-[10px] text-emerald-700 font-semibold">
                        TP ({sig.risk_reward ? `1:${sig.risk_reward}` : "1:1.2"})
                      </div>
                      <div className="font-bold font-mono text-emerald-800">{data?.tp2?.toFixed(2)}</div>
                    </div>
                  </div>
                  {sig.reason && (
                    <div className="text-[11px] text-slate-700 bg-sky-50/70 border border-sky-200 rounded p-2">
                      <span className="font-semibold text-sky-900">Alasan Entry:</span> {sig.reason}
                    </div>
                  )}
                  {sig.aba_aba_condition && (
                    <div className="text-[11px] text-slate-600 bg-white/80 border border-slate-200 rounded p-2">
                      {sig.aba_aba_condition}
                    </div>
                  )}
                </div>
              ) : aba ? (
                <div className="space-y-2 text-xs">
                  <div className="bg-white border border-amber-200 rounded-lg p-2.5 space-y-1.5">
                    <div className="font-bold text-slate-900">{aba.name}</div>
                    {aba.reason && (
                      <div className="text-sky-900 bg-sky-50 border border-sky-200 rounded px-2 py-1.5">
                        <span className="font-semibold">Alasan Rencana Entry:</span> {aba.reason}
                      </div>
                    )}
                    <div className="text-slate-700">
                      <span className="font-semibold">Area / Zona:</span> {aba.zone}
                    </div>
                    <div className="text-slate-700">
                      <span className="font-semibold">Syarat Entry:</span> {aba.trigger}
                    </div>
                    {baseProgressPct !== null && distToEntryUsd !== null && distToCancelUsd !== null && (
                      <div className="pt-1.5 space-y-1">
                        <div className="flex justify-between text-[10px] font-mono">
                          <span className="text-rose-600 font-semibold">
                            Batal: {(distToCancelUsd * 10).toFixed(1)} pip
                          </span>
                          <span className="text-emerald-700 font-semibold">
                            Ke Entry: {(distToEntryUsd * 10).toFixed(1)} pip
                          </span>
                        </div>
                        <div className="h-2 w-full bg-slate-200 rounded-full overflow-hidden">
                          <div
                            className={`h-full transition-all duration-300 ${
                              aba.direction === "BUY" ? "bg-[#089981]" : "bg-[#f23645]"
                            }`}
                            style={{ width: `${baseProgressPct}%` }}
                          />
                        </div>
                      </div>
                    )}
                  </div>
                  <div className="bg-rose-50 border border-rose-200 rounded-lg p-2.5 flex items-start gap-2 text-rose-800">
                    <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" />
                    <span>
                      <strong>Syarat Batal:</strong> {aba.invalidation}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="flex items-start gap-2 text-xs text-slate-600">
                  <ShieldAlert className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                  <span>{sig?.reason ?? "Menunggu setup M1 / M3 / M4..."}</span>
                </div>
              )}
            </div>

            {/* 3-Method Status & Tailored Aba-Aba */}
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs space-y-2.5">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  Status &amp; Aba-Aba (3 Metode)
                </h2>
                <span className="text-[11px] font-mono text-slate-500">M1/M3 1:1.2 • M4 1:1</span>
              </div>
              {(sig?.checks ?? []).map((chk) => (
                <div
                  key={chk.name}
                  className={`px-2.5 py-2 rounded-lg border text-xs ${
                    chk.passed
                      ? "bg-emerald-50 border-emerald-200"
                      : chk.detail.startsWith("ABA-ABA")
                      ? "bg-amber-50/70 border-amber-200"
                      : "bg-slate-50 border-slate-200"
                  }`}
                >
                  <div className="flex items-center justify-between font-semibold">
                    <span className={chk.passed ? "text-emerald-800" : "text-slate-800"}>{chk.name}</span>
                    {chk.passed ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-[#089981]" />
                    ) : (
                      <XCircle className="w-3.5 h-3.5 text-slate-400" />
                    )}
                  </div>
                  <div className="text-[11px] text-slate-600 mt-0.5">{chk.detail}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

function StatBox({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: "emerald" | "amber" | "rose";
}) {
  const color =
    accent === "emerald"
      ? "text-[#089981]"
      : accent === "amber"
      ? "text-amber-600"
      : accent === "rose"
      ? "text-[#f23645]"
      : "text-slate-900";
  return (
    <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
      <div className="text-[11px] text-slate-500 mb-0.5">{label}</div>
      <div className={`text-sm font-bold font-mono ${color}`}>{value}</div>
    </div>
  );
}
