"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Layers,
  Lock,
  RefreshCw,
  ShieldAlert,
  Target,
  XCircle,
} from "lucide-react";
import TradingChart from "./components/TradingChart";
import { MarketPayload, SlotState, TradeSignal, TripleBacktestReport, TripleStats } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
const WS_BASE = API_BASE.replace(/^http/, "ws");
const TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h"] as const;
const METHOD_FILTERS = ["ALL", "M1", "M3", "M4", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"] as const;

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

function outcomeBadgeClass(outcome: string): string {
  if (outcome === "WIN_TP" || outcome === "MANUAL_WIN") return "bg-emerald-50 text-emerald-700 border-emerald-200";
  if (outcome === "WIN_LOCK") return "bg-sky-50 text-sky-700 border-sky-200";
  if (outcome === "LOSS" || outcome === "MANUAL_LOSS") return "bg-rose-50 text-rose-700 border-rose-200";
  return "bg-slate-100 text-slate-600 border-slate-200";
}

function outcomeLabel(outcome: string): string {
  if (outcome === "WIN_TP") return "WIN TP";
  if (outcome === "WIN_LOCK") return "LOCK +0.15R";
  if (outcome === "LOSS") return "SL";
  if (outcome === "MANUAL_WIN") return "TUTUP +";
  if (outcome === "MANUAL_LOSS") return "TUTUP -";
  if (outcome === "TIME_WIN") return "TIME +";
  if (outcome === "TIME_LOSS") return "TIME -";
  return outcome;
}

const PRICE_ZONE_RE = /(\d{3,5}\.\d{2}\s*[–—-]\s*\d{3,5}\.\d{2}|\d{3,5}\.\d{2}\/\d{3,5}\.\d{2}|\d{3,5}\.\d{2})/g;

function extractOrderZone(text: string): { low: string; high: string; pips: string } | null {
  const m = text.match(/(\d{3,5}\.\d{2})\s*[–—-]\s*(\d{3,5}\.\d{2})/);
  if (!m) return null;
  const a = parseFloat(m[1]);
  const b = parseFloat(m[2]);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  return {
    low: lo.toFixed(2),
    high: hi.toFixed(2),
    pips: ((hi - lo) * 10).toFixed(1),
  };
}

function renderReasonWithLargeZone(text: string, sizeClass = "text-[13px]") {
  const parts = text.split(PRICE_ZONE_RE);
  return parts.map((part, idx) =>
    idx % 2 === 1 ? (
      <span
        key={idx}
        className={`inline-block font-mono font-extrabold text-sky-950 bg-sky-100 border border-sky-300 rounded px-1.5 py-0.5 mx-0.5 ${sizeClass}`}
      >
        {part}
      </span>
    ) : (
      <span key={idx}>{part}</span>
    )
  );
}

export default function Home() {
  const [timeframe, setTimeframe] = useState<(typeof TIMEFRAMES)[number]>("15m");
  const [activeBrain, setActiveBrain] = useState<"M15" | "M5">("M15");
  const [selectedSlotId, setSelectedSlotId] = useState<string | null>(null);
  const [data, setData] = useState<MarketPayload | null>(null);
  const [report, setReport] = useState<TripleBacktestReport | null>(null);
  const [liveStats, setLiveStats] = useState<TripleStats | null>(null);
  const [activeTab, setActiveTab] = useState<"live" | "full">("live");
  const [methodFilter, setMethodFilter] = useState<(typeof METHOD_FILTERS)[number]>("ALL");
  const [loading, setLoading] = useState(true);
  const [wsConnected, setWsConnected] = useState(false);
  const [tickUp, setTickUp] = useState<boolean>(true);
  const [closingSlotId, setClosingSlotId] = useState<string | null>(null);
  const [closeErr, setCloseErr] = useState<string | null>(null);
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

  const handleCloseSlot = useCallback(
    async (slotId: string) => {
      setClosingSlotId(slotId);
      setCloseErr(null);
      try {
        const res = await fetch(`${API_BASE}/api/close-slot/${encodeURIComponent(slotId)}`, {
          method: "POST",
        });
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          setCloseErr(body.detail || `Gagal menutup ${slotId}`);
        } else {
          await fetchInitial(timeframe);
        }
      } catch {
        setCloseErr(`Koneksi gagal saat menutup ${slotId}`);
      } finally {
        setClosingSlotId(null);
      }
    },
    [fetchInitial, timeframe]
  );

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
  const slots = data?.slots ?? [];
  const m15Slots = slots.filter((s) => s.brain === "M15");
  const m5Slots = slots.filter((s) => s.brain === "M5");
  const activeBrainSlots = activeBrain === "M15" ? m15Slots : m5Slots;
  const otherBrain = activeBrain === "M15" ? "M5" : "M15";
  const otherBrainSlots = activeBrain === "M15" ? m5Slots : m15Slots;

  const runningInActive = activeBrainSlots.filter((s) => s.status === "RUNNING");
  const abaInActive = activeBrainSlots.filter((s) => s.status === "ABA_ABA");
  const waitInActive = activeBrainSlots.filter((s) => s.status === "WAIT");

  const m15RunCnt = m15Slots.filter((s) => s.status === "RUNNING").length;
  const m15AbaCnt = m15Slots.filter((s) => s.status === "ABA_ABA").length;
  const m5RunCnt = m5Slots.filter((s) => s.status === "RUNNING").length;
  const m5AbaCnt = m5Slots.filter((s) => s.status === "ABA_ABA").length;
  const otherRunCnt = otherBrainSlots.filter((s) => s.status === "RUNNING").length;
  const otherAbaCnt = otherBrainSlots.filter((s) => s.status === "ABA_ABA").length;

  // Slot focused on chart (user selection -> else first running in active brain -> else first running anywhere)
  const focusedSlot: SlotState | null =
    slots.find((s) => s.id === selectedSlotId && s.status === "RUNNING") ??
    runningInActive[0] ??
    slots.find((s) => s.status === "RUNNING") ??
    null;

  const chartSignal: TradeSignal | null = focusedSlot
    ? {
        timestamp: data?.signal?.timestamp ?? 0,
        time_iso: data?.signal?.time_iso ?? "",
        direction: focusedSlot.direction ?? "WAIT",
        entry: focusedSlot.entry,
        sl: focusedSlot.active_sl ?? focusedSlot.sl,
        tp: focusedSlot.tp,
        risk_reward: focusedSlot.risk_reward,
        ai_confidence: 0,
        method_score: 1,
        checks: [],
        reason: focusedSlot.entry_reason,
        setup_type: "RUNNING_TRADE",
        aba_aba_condition: focusedSlot.invalidation,
      }
    : null;

  const chartBaseHigh = activeBrain === "M5" ? (data?.base_m5_high ?? null) : (data?.base_high ?? null);
  const chartBaseLow = activeBrain === "M5" ? (data?.base_m5_low ?? null) : (data?.base_low ?? null);

  const isHighSpread =
    data?.spread != null && data?.max_spread != null && data.spread > (activeBrain === "M5" ? 0.3 : data.max_spread);
  const activeStats = activeTab === "live" ? liveStats : (report?.full ?? null);

  const handleSelectSlot = (slot: SlotState) => {
    setSelectedSlotId(slot.id);
    if (slot.brain !== activeBrain) setActiveBrain(slot.brain);
  };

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
                <span>Dual-Brain 12 Slot Independen • TP 1:3.0 &amp; Lock +0.60R→+0.15R</span>
                {data && (
                  <>
                    <span className="text-slate-400">
                      • <Clock className="w-3 h-3 inline mr-0.5" />
                      {data.session}
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">
                      Otak 1 M15: {m15RunCnt}R/{m15AbaCnt}A
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-50 text-sky-700 border border-sky-200">
                      Otak 2 M5: {m5RunCnt}R/{m5AbaCnt}A
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded border bg-indigo-50 text-indigo-700 border-indigo-200">
                      M3: 24J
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
        {data?.news_guard?.blocked && data.news_guard.active_event && (
          <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 rounded-lg bg-rose-50 border border-rose-300 text-rose-900 text-xs font-medium">
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600" />
              <span>
                <strong>NEWS PAUSE (USD High):</strong> {data.news_guard.active_event.title} ({data.news_guard.active_event.time_wib}) • Entry baru dihentikan ({data.news_guard.active_event.pause_start_wib}–{data.news_guard.active_event.resume_wib}) — posisi RUNNING tetap dipantau.
              </span>
            </div>
            <span className="font-mono font-bold text-rose-700">
              Sisa {data.news_guard.active_event.minutes_to_resume} mnt
            </span>
          </div>
        )}
        {!data?.news_guard?.blocked && data?.news_guard?.next_event && (
          <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-1.5 rounded-lg bg-sky-50 border border-sky-200 text-sky-900 text-[11px]">
            <span>
              <strong>Filter News Aktif (±30 mnt):</strong> Berita merah USD berikutnya:{" "}
              <strong>{data.news_guard.next_event.title}</strong> ({data.news_guard.next_event.time_wib} • jeda mulai {data.news_guard.next_event.pause_start_wib})
            </span>
            <span className="font-mono text-sky-700">
              ~{data.news_guard.next_event.minutes_until != null && data.news_guard.next_event.minutes_until >= 60
                ? `${Math.floor(data.news_guard.next_event.minutes_until / 60)}j ${data.news_guard.next_event.minutes_until % 60}m`
                : `${data.news_guard.next_event.minutes_until ?? 0} mnt`} lagi
            </span>
          </div>
        )}
        {data?.open_monday_blocked && (
          <div className="flex flex-wrap items-center gap-2 px-3.5 py-2 rounded-lg bg-amber-50 border border-amber-300 text-amber-800 text-xs font-medium">
            <Clock className="w-4 h-4 shrink-0" />
            <span>
              <strong>Pause Open Senin Pagi:</strong> Sesi pembukaan market (05:00–07:00 WIB / Minggu UTC). Entry baru ditahan otomatis karena likuiditas tipis &amp; spread awal lebar.
            </span>
          </div>
        )}
        {isHighSpread && (
          <div className="flex flex-wrap items-center gap-2 px-3.5 py-2 rounded-lg bg-amber-50 border border-amber-300 text-amber-800 text-xs font-medium">
            <ShieldAlert className="w-4 h-4 shrink-0" />
            <span>
              <strong>Spread Tinggi:</strong> ${data?.spread?.toFixed(2)} &gt; batas{" "}
              {activeBrain === "M5" ? "$0.30" : `$${data?.max_spread?.toFixed(2)}`}. Entry baru ditahan otomatis.
            </span>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Left: Chart + Live/Backtest Report */}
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
                    <span className="w-2.5 h-0.5 bg-slate-500 inline-block" />{" "}
                    {activeBrain === "M5" ? "Base N1 (M5)" : "Base M1 (M15)"}
                  </span>
                  {activeBrain === "M15" && (
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-0.5 bg-indigo-500 inline-block" /> M3 FVG (M15)
                    </span>
                  )}
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-rose-500 inline-block" /> SNR R (H1/H4)
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-emerald-600 inline-block" /> SNR S (H1/H4)
                  </span>
                  {focusedSlot && (
                    <span className="px-2 py-0.5 rounded bg-sky-50 border border-sky-200 text-sky-700 font-semibold text-[11px]">
                      Fokus Chart: {focusedSlot.id} {focusedSlot.direction}
                    </span>
                  )}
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
                signal={chartSignal}
                tp1={focusedSlot?.lock_trigger ?? null}
                tp2={focusedSlot?.tp ?? null}
                lockActive={focusedSlot?.lock_active ?? false}
                focusLabel={focusedSlot?.id ?? null}
                baseHigh={chartBaseHigh}
                baseLow={chartBaseLow}
                supplyZone={data?.supply_zone ?? null}
                demandZone={data?.demand_zone ?? null}
                fvgZone={activeBrain === "M15" ? (data?.fvg_zone ?? null) : null}
              />
            </div>

            {/* Riwayat Trade & Referensi Backtest 7 Thn */}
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
                    Permanen • otomatis tercatat saat TP / Lock +0.15R / SL kena
                  </span>
                ) : (
                  report?.bars && (
                    <span className="text-[11px] font-mono text-slate-500">
                      M5 {report.bars.m5.toLocaleString()} • M15 {report.bars.m15.toLocaleString()}
                      {report.bars.m30 ? ` • M30 ${report.bars.m30.toLocaleString()}` : ""} bar
                    </span>
                  )
                )}
              </div>

              {activeStats && (
                <>
                  {/* Summary Cards: ALWAYS combined ALL methods */}
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                    <StatBox label="Total Semua Trade" value={`${activeStats.total_trades} (${activeStats.trades_per_day}/hr)`} />
                    <StatBox
                      label="Win Rate (Semua)"
                      value={`${activeStats.win_rate}%`}
                      accent={activeStats.win_rate >= 55 ? "emerald" : "amber"}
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

                  {/* Per-Brain Summary */}
                  {activeStats.by_brain && activeStats.by_brain.length > 0 && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {activeStats.by_brain.map((b) => (
                        <div
                          key={b.brain}
                          className={`px-3 py-2 rounded-lg border text-xs flex flex-wrap items-center justify-between gap-2 ${
                            b.brain === "M15"
                              ? "bg-emerald-50/50 border-emerald-200"
                              : "bg-sky-50/50 border-sky-200"
                          }`}
                        >
                          <div>
                            <div className="font-bold text-slate-900">{b.name}</div>
                            <div className="text-[11px] font-mono text-slate-600">
                              n={b.trades} ({b.trades_per_day}/hr) • PF {b.pf}
                            </div>
                          </div>
                          <div className="text-right font-mono">
                            <div className="font-bold text-slate-900">WR {b.wr}%</div>
                            <div className={`text-[11px] font-bold ${b.net_r >= 0 ? "text-[#089981]" : "text-[#f23645]"}`}>
                              {b.net_r >= 0 ? "+" : ""}
                              {b.net_r}R
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Per-Setup Breakdown */}
                  {activeStats.by_setup.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs text-left">
                        <thead className="text-slate-500 border-b border-slate-200">
                          <tr>
                            <th className="py-1.5 pr-3">Otak</th>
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
                              <td className="py-1.5 pr-3">
                                <span
                                  className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded border ${
                                    s.brain === "M5"
                                      ? "bg-sky-50 text-sky-700 border-sky-200"
                                      : "bg-emerald-50 text-emerald-700 border-emerald-200"
                                  }`}
                                >
                                  {s.brain || (s.setup.startsWith("N") ? "M5" : "M15")}
                                </span>
                              </td>
                              <td className="py-1.5 pr-3 font-semibold text-slate-800">{s.name}</td>
                              <td className="py-1.5 pr-3 font-mono">{s.trades}</td>
                              <td className="py-1.5 pr-3 font-mono">{s.wr}%</td>
                              <td
                                className={`py-1.5 pr-3 font-mono font-bold ${
                                  s.net_r >= 0 ? "text-[#089981]" : "text-[#f23645]"
                                }`}
                              >
                                {s.net_r >= 0 ? "+" : ""}
                                {s.net_r}R
                              </td>
                              <td
                                className={`py-1.5 font-mono ${
                                  s.exp_r >= 0 ? "text-[#089981]" : "text-[#f23645]"
                                }`}
                              >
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
                          <div className="flex flex-wrap items-center gap-1">
                            {METHOD_FILTERS.map((mf) => (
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
                        <div className="overflow-x-auto max-h-[280px] overflow-y-auto border border-slate-200 rounded-lg">
                          <table className="w-full text-[11px] text-left">
                            <thead className="bg-slate-50 text-slate-500 sticky top-0 border-b border-slate-200">
                              <tr>
                                <th className="py-1.5 px-2.5">Waktu (UTC)</th>
                                <th className="py-1.5 px-2">Metode</th>
                                <th className="py-1.5 px-2">Arah</th>
                                <th className="py-1.5 px-2">TF</th>
                                <th className="py-1.5 px-2">Entry</th>
                                <th className="py-1.5 px-2">SL</th>
                                <th className="py-1.5 px-2">TP (1:3.0)</th>
                                <th className="py-1.5 px-2">Hasil</th>
                                <th className="py-1.5 px-2">Alasan Entry</th>
                                <th className="py-1.5 px-2.5 text-right">PnL (R)</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100 font-mono">
                              {filteredTrades.map((t, i) => (
                                <tr key={`${t.timestamp}-${t.setup}-${i}`} className="hover:bg-slate-50/70">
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
                                  <td className="py-1.5 px-2 font-sans">
                                    <span
                                      className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold whitespace-nowrap ${outcomeBadgeClass(
                                        t.outcome
                                      )}`}
                                    >
                                      {outcomeLabel(t.outcome)}
                                    </span>
                                  </td>
                                  <td className="py-1.5 px-2 font-sans text-slate-600 max-w-[260px]">
                                    {t.entry_reason ? renderReasonWithLargeZone(t.entry_reason, "text-[12px]") : "-"}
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
                      Belum ada riwayat trade live. Setiap sinyal dari 12 slot yang selesai (TP 1:3.0 / Lock +0.15R / SL) akan otomatis tercatat di sini.
                    </div>
                  )}
                </>
              )}
            </div>
          </div>

          {/* Right: Konteks Pasar + 2-Brain Tabs + Multi-Card RUNNING & ABA-ABA */}
          <div className="order-1 lg:order-2 lg:col-span-4 space-y-4">
            {/* Konteks Pasar */}
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-500">
                <Activity className="w-4 h-4 text-[#1d75d8]" /> Konteks Pasar
              </div>
              <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="p-2 rounded bg-slate-50 border border-slate-200">
                  <div className="text-[10px] text-slate-400">Tren M15</div>
                  <div className="font-bold text-slate-900">{data?.regime ?? "--"}</div>
                </div>
                <div className="p-2 rounded bg-slate-50 border border-slate-200">
                  <div className="text-[10px] text-slate-400">Sesi</div>
                  <div className="font-bold text-slate-900">{data?.session ?? "--"}</div>
                </div>
                <div className="p-2 rounded bg-slate-50 border border-slate-200">
                  <div className="text-[10px] text-slate-400">Bias H4</div>
                  <div className="font-bold text-slate-900 text-[11px]">{data?.h4_bias ?? "--"}</div>
                </div>
              </div>
              {data?.four_tf_label && (
                <div className="px-2.5 py-1.5 rounded bg-sky-50/70 border border-sky-200 text-[11px] font-mono text-sky-900 flex items-center justify-between gap-2">
                  <span className="font-sans font-semibold text-sky-700">4-TF (Otak 2):</span>
                  <span className="truncate">{data.four_tf_label}</span>
                </div>
              )}
            </div>

            {/* 2 Brain Switcher Tabs */}
            <div className="bg-white border border-slate-200 rounded-xl p-2 shadow-xs space-y-1.5">
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  onClick={() => setActiveBrain("M15")}
                  className={`px-2.5 py-2 rounded-lg border text-left transition cursor-pointer ${
                    activeBrain === "M15"
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  <div className="text-[11px] font-bold flex items-center gap-1">
                    <Layers className="w-3.5 h-3.5 shrink-0" /> Otak 1: M15
                  </div>
                  <div className="flex items-center justify-between mt-0.5 text-[10px] font-mono">
                    <span className={activeBrain === "M15" ? "text-slate-300" : "text-slate-500"}>
                      M1 / M3 / M4
                    </span>
                    <span className="flex items-center gap-1">
                      {m15RunCnt > 0 && (
                        <span className="px-1.5 rounded bg-emerald-500 text-white font-bold">{m15RunCnt}R</span>
                      )}
                      {m15AbaCnt > 0 && (
                        <span className="px-1.5 rounded bg-amber-500 text-white font-bold">{m15AbaCnt}A</span>
                      )}
                    </span>
                  </div>
                </button>
                <button
                  onClick={() => setActiveBrain("M5")}
                  className={`px-2.5 py-2 rounded-lg border text-left transition cursor-pointer ${
                    activeBrain === "M5"
                      ? "bg-slate-900 text-white border-slate-900"
                      : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  <div className="text-[11px] font-bold flex items-center gap-1">
                    <Layers className="w-3.5 h-3.5 shrink-0" /> Otak 2: M5
                  </div>
                  <div className="flex items-center justify-between mt-0.5 text-[10px] font-mono">
                    <span className={activeBrain === "M5" ? "text-slate-300" : "text-slate-500"}>
                      N1 – N9
                    </span>
                    <span className="flex items-center gap-1">
                      {m5RunCnt > 0 && (
                        <span className="px-1.5 rounded bg-emerald-500 text-white font-bold">{m5RunCnt}R</span>
                      )}
                      {m5AbaCnt > 0 && (
                        <span className="px-1.5 rounded bg-amber-500 text-white font-bold">{m5AbaCnt}A</span>
                      )}
                    </span>
                  </div>
                </button>
              </div>
              {(otherRunCnt > 0 || otherAbaCnt > 0) && (
                <button
                  onClick={() => setActiveBrain(otherBrain)}
                  className="w-full text-[11px] px-2.5 py-1 rounded bg-amber-50 border border-amber-200 text-amber-800 hover:bg-amber-100 transition cursor-pointer flex items-center justify-between"
                >
                  <span>
                    Di <strong>Otak {otherBrain === "M15" ? "1 (M15)" : "2 (M5)"}</strong> ada:{" "}
                    {otherRunCnt > 0 ? `${otherRunCnt} RUNNING` : ""}
                    {otherRunCnt > 0 && otherAbaCnt > 0 ? " • " : ""}
                    {otherAbaCnt > 0 ? `${otherAbaCnt} ABA-ABA` : ""}
                  </span>
                  <span className="font-bold">Lihat →</span>
                </button>
              )}
            </div>

            {closeErr && (
              <div className="text-[11px] text-rose-800 bg-rose-50 border border-rose-200 rounded-lg px-3 py-1.5 flex items-center justify-between">
                <span>{closeErr}</span>
                <button
                  onClick={() => setCloseErr(null)}
                  className="font-bold underline ml-2 cursor-pointer"
                >
                  OK
                </button>
              </div>
            )}

            {/* Multiple Simultaneous RUNNING Cards */}
            {runningInActive.map((slot) => (
              <RunningSlotCard
                key={slot.id}
                slot={slot}
                isFocused={focusedSlot?.id === slot.id}
                isClosing={closingSlotId === slot.id}
                onSelect={() => handleSelectSlot(slot)}
                onClose={() => handleCloseSlot(slot.id)}
              />
            ))}

            {/* Multiple Simultaneous ABA-ABA Cards */}
            {abaInActive.map((slot) => (
              <AbaSlotCard
                key={slot.id}
                slot={slot}
                price={data?.price ?? null}
                baseHigh={slot.id === "N1" ? (data?.base_m5_high ?? null) : slot.id === "M1" ? (data?.base_high ?? null) : null}
                baseLow={slot.id === "N1" ? (data?.base_m5_low ?? null) : slot.id === "M1" ? (data?.base_low ?? null) : null}
                onSelect={() => handleSelectSlot(slot)}
              />
            ))}

            {runningInActive.length === 0 && abaInActive.length === 0 && (
              <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs flex items-start gap-2 text-xs text-slate-600">
                <ShieldAlert className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                <span>
                  Belum ada sinyal aktif / ABA-ABA di{" "}
                  <strong>{activeBrain === "M15" ? "Otak 1 (M15)" : "Otak 2 (M5)"}</strong>. Semua slot tetap memantau 24/7 secara independen.
                </span>
              </div>
            )}

            {/* All Slots Status List for Active Brain */}
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  Status Slot {activeBrain === "M15" ? "Otak 1 (M15)" : "Otak 2 (M5)"}
                </h2>
                <span className="text-[10px] font-mono text-slate-500">
                  TP 1:3.0 • Lock +0.60R→+0.15R
                </span>
              </div>
              {(activeBrainSlots.length > 0 ? activeBrainSlots : waitInActive).map((slot) => (
                <div
                  key={slot.id}
                  onClick={() => slot.status === "RUNNING" && handleSelectSlot(slot)}
                  className={`px-2.5 py-2 rounded-lg border text-xs ${
                    slot.status === "RUNNING"
                      ? "bg-emerald-50 border-emerald-200 cursor-pointer hover:border-emerald-400"
                      : slot.status === "ABA_ABA"
                      ? "bg-amber-50/70 border-amber-200"
                      : "bg-slate-50 border-slate-200"
                  }`}
                >
                  <div className="flex items-center justify-between font-semibold gap-2">
                    <span className={slot.status === "RUNNING" ? "text-emerald-800" : "text-slate-800"}>
                      {slot.name}
                    </span>
                    {slot.status === "RUNNING" ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-[#089981] shrink-0" />
                    ) : slot.status === "ABA_ABA" ? (
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-500 shrink-0" />
                    ) : (
                      <XCircle className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                    )}
                  </div>
                  <div className="text-[11px] text-slate-600 mt-0.5">{slot.detail}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

function RunningSlotCard({
  slot,
  isFocused,
  isClosing,
  onSelect,
  onClose,
}: {
  slot: SlotState;
  isFocused: boolean;
  isClosing: boolean;
  onSelect: () => void;
  onClose: () => void;
}) {
  const [confirmClose, setConfirmClose] = useState(false);
  const isBuy = slot.direction === "BUY";
  const pnlUsd = slot.pnl_usd ?? 0;
  const pnlR = slot.pnl_r ?? 0;
  const slDistUsd = slot.sl_usd ?? (slot.entry != null && slot.sl != null ? Math.abs(slot.entry - slot.sl) : null);

  return (
    <div
      onClick={onSelect}
      className={`rounded-xl border p-4 shadow-xs space-y-3 cursor-pointer transition ${
        isBuy ? "bg-emerald-50 border-emerald-300" : "bg-rose-50 border-rose-300"
      } ${isFocused ? "ring-2 ring-sky-500" : "hover:opacity-95"}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-bold uppercase tracking-wider text-slate-700 flex items-center gap-1.5">
          <Target className="w-3.5 h-3.5" />
          {slot.id} • {isFocused ? "Di Chart" : "Klik fokus"}
        </span>
        <div className="flex items-center gap-1.5">
          <span
            className={`px-2.5 py-0.5 rounded-full text-[11px] font-bold ${
              isBuy ? "bg-[#089981] text-white" : "bg-[#f23645] text-white"
            }`}
          >
            RUNNING {slot.direction}
          </span>
          <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-white border border-slate-200 text-slate-600">
            Auto TP/Lock/SL
          </span>
        </div>
      </div>

      <div className="flex items-center justify-between gap-2">
        <div className="text-xs font-semibold text-slate-800">{slot.name}</div>
        {confirmClose ? (
          <div className="flex items-center gap-1 shrink-0" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              disabled={isClosing}
              onClick={() => {
                setConfirmClose(false);
                onClose();
              }}
              className="px-2 py-1 rounded text-[10px] font-bold bg-rose-600 text-white hover:bg-rose-700 disabled:opacity-50 cursor-pointer"
            >
              {isClosing ? "Menutup..." : "Yakin Tutup"}
            </button>
            <button
              type="button"
              onClick={() => setConfirmClose(false)}
              className="px-2 py-1 rounded text-[10px] font-semibold bg-white border border-slate-300 text-slate-700 hover:bg-slate-100 cursor-pointer"
            >
              Batal
            </button>
          </div>
        ) : (
          <button
            type="button"
            disabled={isClosing}
            onClick={(e) => {
              e.stopPropagation();
              setConfirmClose(true);
            }}
            className="shrink-0 px-2.5 py-1 rounded-md text-[11px] font-bold bg-white border border-rose-300 text-rose-700 hover:bg-rose-600 hover:text-white transition disabled:opacity-50 cursor-pointer"
          >
            {isClosing ? "Menutup..." : "Tutup Layer"}
          </button>
        )}
      </div>

      <div className="px-3 py-2 rounded-lg bg-white border border-slate-200 text-xs space-y-1 font-mono">
        <div className="flex justify-between">
          <span className="font-sans text-slate-500">Floating P&amp;L</span>
          <span className={`font-bold ${pnlUsd >= 0 ? "text-[#089981]" : "text-[#f23645]"}`}>
            {pnlUsd >= 0 ? "+" : ""}
            {pnlUsd.toFixed(2)}$ ({pnlR >= 0 ? "+" : ""}
            {pnlR.toFixed(2)}R)
          </span>
        </div>
        <div className="text-[11px] text-slate-600">
          Risiko SL Awal: {slDistUsd !== null ? `${slDistUsd.toFixed(2)}$ (${(slDistUsd * 10).toFixed(0)} pip)` : "--"}
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2 text-xs">
        <div className="bg-white border border-slate-200 rounded-lg p-2">
          <div className="text-[10px] text-sky-600 font-semibold">ENTRY</div>
          <div className="font-bold font-mono">{slot.entry?.toFixed(2) ?? "--"}</div>
        </div>
        <div className="bg-white border border-rose-200 rounded-lg p-2">
          <div className="text-[10px] text-rose-600 font-semibold">
            {slot.lock_active ? "SL AWAL (DIGANTI)" : "SL"}
          </div>
          <div
            className={`font-bold font-mono ${
              slot.lock_active ? "text-slate-400 line-through" : "text-rose-700"
            }`}
          >
            {slot.sl?.toFixed(2) ?? "--"}
          </div>
        </div>
        <div
          className={`rounded-lg p-2 border ${
            slot.lock_active ? "bg-emerald-100 border-emerald-400" : "bg-white border-amber-200"
          }`}
        >
          <div
            className={`text-[10px] font-semibold flex items-center gap-1 ${
              slot.lock_active ? "text-emerald-800" : "text-amber-700"
            }`}
          >
            <Lock className="w-3 h-3" />
            {slot.lock_active ? "LOCKED ✓ (+0.15R)" : "LOCK +0.15R"}
          </div>
          <div
            className={`font-bold font-mono ${
              slot.lock_active ? "text-emerald-900" : "text-amber-800"
            }`}
          >
            {slot.lock_active ? slot.lock_price?.toFixed(2) : `@${slot.lock_trigger?.toFixed(2)}`}
          </div>
          <div className="text-[10px] text-slate-600 font-sans">
            {slot.lock_active ? "Risiko bebas!" : "Aktif saat +0.60R"}
          </div>
        </div>
        <div className="bg-white border border-emerald-300 rounded-lg p-2">
          <div className="text-[10px] text-emerald-700 font-semibold">
            TP (1:{slot.risk_reward || 3.0})
          </div>
          <div className="font-bold font-mono text-emerald-800">{slot.tp?.toFixed(2) ?? "--"}</div>
        </div>
      </div>

      {slot.entry_reason && (() => {
        const orderZone = extractOrderZone(slot.entry_reason);
        return (
          <div className="text-[11px] text-slate-700 bg-sky-50/80 border border-sky-200 rounded-lg p-2.5 space-y-2">
            {orderZone && (
              <div className="bg-white border border-sky-300 rounded-md px-2.5 py-2 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="text-[10px] font-bold uppercase tracking-wider text-sky-700">
                    Zona Order
                  </div>
                  <div className="text-lg font-mono font-extrabold tracking-wide text-sky-950 leading-tight">
                    {orderZone.low} – {orderZone.high}
                  </div>
                </div>
                <span className="text-[11px] font-mono font-bold text-sky-800 bg-sky-100 border border-sky-300 rounded-full px-2 py-0.5 whitespace-nowrap">
                  lebar {orderZone.pips} pip
                </span>
              </div>
            )}
            <div className="leading-relaxed">
              <span className="font-semibold text-sky-900">Alasan Entry:</span>{" "}
              {renderReasonWithLargeZone(slot.entry_reason, "text-[13px]")}
            </div>
          </div>
        );
      })()}
      {slot.invalidation && (
        <div className="text-[11px] text-slate-600 bg-white/80 border border-slate-200 rounded p-2">
          {slot.invalidation}
        </div>
      )}
    </div>
  );
}

function AbaSlotCard({
  slot,
  price,
  baseHigh,
  baseLow,
  onSelect,
}: {
  slot: SlotState;
  price: number | null;
  baseHigh: number | null;
  baseLow: number | null;
  onSelect: () => void;
}) {
  const aba = slot.aba_aba;
  if (!aba) return null;
  const isBuyAba = aba.direction === "BUY";

  let baseProgressPct: number | null = null;
  let distToEntryUsd: number | null = null;
  let distToCancelUsd: number | null = null;
  if ((slot.id === "M1" || slot.id === "N1" || slot.id === "N5") && baseHigh !== null && baseLow !== null && price !== null) {
    const span = Math.max(baseHigh - baseLow, 0.01);
    distToEntryUsd = Math.max(0, isBuyAba ? baseHigh - price : price - baseLow);
    distToCancelUsd = Math.max(0, isBuyAba ? price - baseLow : baseHigh - price);
    const rawPct = isBuyAba ? ((price - baseLow) / span) * 100 : ((baseHigh - price) / span) * 100;
    baseProgressPct = Math.max(0, Math.min(100, rawPct));
  }

  return (
    <div
      onClick={onSelect}
      className="rounded-xl border border-amber-300 bg-amber-50 p-3.5 shadow-xs space-y-2 text-xs cursor-pointer"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-bold uppercase tracking-wider text-amber-900 text-[11px] flex items-center gap-1.5">
          <Target className="w-3.5 h-3.5" />
          ABA-ABA • {slot.id}
        </span>
        <span className="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-amber-500 text-white">
          SIAP {aba.direction}
        </span>
      </div>

      <div className="bg-white border border-amber-200 rounded-lg p-2.5 space-y-1.5">
        <div className="font-bold text-slate-900">{aba.name}</div>
        {aba.reason && (
          <div className="text-sky-900 bg-sky-50 border border-sky-200 rounded px-2 py-1.5 leading-relaxed">
            <span className="font-semibold">Alasan Rencana Entry:</span>{" "}
            {renderReasonWithLargeZone(aba.reason, "text-[13px]")}
          </div>
        )}
        <div className="bg-amber-100/80 border border-amber-300 rounded-md px-2.5 py-1.5">
          <div className="text-[10px] font-bold uppercase tracking-wider text-amber-800">
            Area / Zona Order
          </div>
          <div className="text-[15px] font-mono font-extrabold text-amber-950 tracking-wide">
            {aba.zone}
          </div>
        </div>
        <div className="text-slate-700">
          <span className="font-semibold">Syarat Entry:</span> {aba.trigger}
        </div>
        {baseProgressPct !== null && distToEntryUsd !== null && distToCancelUsd !== null && (
          <div className="pt-1.5 space-y-1">
            <div className="flex justify-between text-[10px] font-mono">
              <span className="text-rose-600 font-semibold">Batal: {(distToCancelUsd * 10).toFixed(1)} pip</span>
              <span className="text-emerald-700 font-semibold">Ke Entry: {(distToEntryUsd * 10).toFixed(1)} pip</span>
            </div>
            <div className="h-2 w-full bg-slate-200 rounded-full overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${isBuyAba ? "bg-[#089981]" : "bg-[#f23645]"}`}
                style={{ width: `${baseProgressPct}%` }}
              />
            </div>
          </div>
        )}
      </div>

      <div className="bg-rose-50 border border-rose-200 rounded-lg p-2 flex items-start gap-2 text-rose-800 text-[11px]">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-rose-600" />
        <span>
          <strong>Syarat Batal:</strong> {aba.invalidation}
        </span>
      </div>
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
