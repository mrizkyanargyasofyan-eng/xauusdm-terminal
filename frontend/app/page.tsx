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
  X,
  XCircle,
} from "lucide-react";
import TradingChart from "./components/TradingChart";
import {
  AlertEvent,
  MarketPayload,
  SlotState,
  TradeSignal,
  TripleBacktestReport,
  TripleStats,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
const WS_BASE = API_BASE.replace(/^http/, "ws");
const TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h"] as const;
const BRAIN_TABS = ["ALL", "B1", "B2", "B3", "B4", "B5"] as const;
const METHOD_FILTERS = ["ALL", "B1", "B2", "B3", "B4", "B5"] as const;

const BRAIN_SHORT: Record<string, string> = {
  B1: "Breakout",
  B2: "Pullback",
  B3: "SNR/OB",
  B4: "Sweep",
  B5: "Trendline",
};

const BRAIN_BADGE_STYLE: Record<string, string> = {
  B1: "bg-indigo-50 text-indigo-700 border-indigo-200",
  B2: "bg-sky-50 text-sky-700 border-sky-200",
  B3: "bg-emerald-50 text-emerald-700 border-emerald-200",
  B4: "bg-amber-50 text-amber-800 border-amber-200",
  B5: "bg-purple-50 text-purple-700 border-purple-200",
  M15: "bg-slate-100 text-slate-600 border-slate-200",
  M5: "bg-slate-100 text-slate-600 border-slate-200",
};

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

function confluenceBadge(conf?: number): { label: string; cls: string } {
  const c = conf ?? 1;
  if (c >= 3) {
    return { label: `${c}/5 • 1.5×`, cls: "bg-emerald-600 text-white border-emerald-700" };
  }
  if (c === 2) {
    return { label: "2/5 • 1.0×", cls: "bg-sky-600 text-white border-sky-700" };
  }
  return { label: "1/5 • 0.5×", cls: "bg-slate-100 text-slate-700 border-slate-300" };
}

function riskBadge(tier?: "LOW" | "MID" | "HIGH" | null): { label: string; short: string; cls: string; softCls: string } | null {
  if (tier === "LOW") {
    return {
      label: "LOW RISK",
      short: "LOW",
      cls: "bg-emerald-600 text-white border-emerald-700",
      softCls: "bg-emerald-50 text-emerald-800 border-emerald-200",
    };
  }
  if (tier === "MID") {
    return {
      label: "MID RISK",
      short: "MID",
      cls: "bg-amber-500 text-white border-amber-600",
      softCls: "bg-amber-50 text-amber-800 border-amber-200",
    };
  }
  if (tier === "HIGH") {
    return {
      label: "HIGH RISK",
      short: "HIGH",
      cls: "bg-rose-600 text-white border-rose-700",
      softCls: "bg-rose-50 text-rose-800 border-rose-200",
    };
  }
  return null;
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
  const [activeBrain, setActiveBrain] = useState<(typeof BRAIN_TABS)[number]>("ALL");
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
  const [toasts, setToasts] = useState<AlertEvent[]>([]);
  const prevPriceRef = useRef<number | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const activeTfRef = useRef<string>(timeframe);
  const seenAlertIdsRef = useRef<Set<string>>(new Set());
  const toastTimersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());

  useEffect(() => {
    activeTfRef.current = timeframe;
  }, [timeframe]);

  const dismissToast = useCallback((id: string) => {
    const t = toastTimersRef.current.get(id);
    if (t) {
      clearTimeout(t);
      toastTimersRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const ingestAlerts = useCallback((alerts?: AlertEvent[], currentSlots?: SlotState[]) => {
    const activeIds = new Set(
      (currentSlots ?? [])
        .filter((s) => s.status === "ABA_ABA" || s.status === "RUNNING")
        .map((s) => s.id)
    );
    if (activeIds.size > 0) {
      setToasts((prev) => {
        if (prev.length === 0) return prev;
        const next = prev.filter((t) => !(t.kind === "ABA_CANCEL" && activeIds.has(t.brain)));
        return next.length === prev.length ? prev : next;
      });
    }
    if (!alerts || alerts.length === 0) return;
    const fresh: AlertEvent[] = [];
    for (const a of alerts) {
      if (!a?.id || seenAlertIdsRef.current.has(a.id)) continue;
      if (a.kind === "ABA_CANCEL" && activeIds.has(a.brain)) continue;
      seenAlertIdsRef.current.add(a.id);
      fresh.push(a);
    }
    if (fresh.length === 0) return;
    // Cap seen set size softly
    if (seenAlertIdsRef.current.size > 300) {
      const arr = Array.from(seenAlertIdsRef.current);
      seenAlertIdsRef.current = new Set(arr.slice(-150));
    }
    setToasts((prev) => [...fresh, ...prev].slice(0, 4));
    for (const a of fresh) {
      const timer = setTimeout(() => {
        toastTimersRef.current.delete(a.id);
        setToasts((prev) => prev.filter((item) => item.id !== a.id));
      }, 10000);
      toastTimersRef.current.set(a.id, timer);
    }
  }, []);

  useEffect(() => {
    const timers = toastTimersRef.current;
    return () => {
      timers.forEach((t) => clearTimeout(t));
      timers.clear();
    };
  }, []);

  const fetchInitial = useCallback(async (tf: string, signal?: AbortSignal) => {
    setLoading(true);
    try {
      const [mRes, bRes, lRes] = await Promise.all([
        fetch(`${API_BASE}/api/market?timeframe=${tf}&limit=250`, { signal }),
        fetch(`${API_BASE}/api/backtest`, { signal }),
        fetch(`${API_BASE}/api/live-trades`, { signal }),
      ]);
      if (mRes.ok && activeTfRef.current === tf) {
        const mp: MarketPayload = await mRes.json();
        if (activeTfRef.current === tf && mp.timeframe === tf) {
          setData(mp);
          ingestAlerts(mp.alerts, mp.slots);
        }
      }
      if (bRes.ok) setReport(await bRes.json());
      if (lRes.ok) setLiveStats(await lRes.json());
    } catch {
      // ignore (including abort on rapid TF switch)
    } finally {
      if (activeTfRef.current === tf) setLoading(false);
    }
  }, [ingestAlerts]);

  useEffect(() => {
    const controller = new AbortController();
    fetchInitial(timeframe, controller.signal);
    return () => controller.abort();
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
          if (!active || p.timeframe !== activeTfRef.current) return;
          if (prevPriceRef.current !== null && p.price !== prevPriceRef.current) {
            setTickUp(p.price >= prevPriceRef.current);
          }
          prevPriceRef.current = p.price;
          setData(p);
          ingestAlerts(p.alerts, p.slots);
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
  }, [timeframe, ingestAlerts]);

  const priceParts = splitPipette(data?.price ?? 0);
  const slots = data?.slots ?? [];
  const totalRunCnt = slots.filter((s) => s.status === "RUNNING").length;
  const totalAbaCnt = slots.filter((s) => s.status === "ABA_ABA").length;
  const activeBrainSlots = activeBrain === "ALL" ? slots : slots.filter((s) => s.id === activeBrain || s.brain === activeBrain);

  const runningInActive = activeBrainSlots.filter((s) => s.status === "RUNNING");
  const abaInActive = activeBrainSlots.filter((s) => s.status === "ABA_ABA");
  const otherActiveRunCnt = slots.filter((s) => s.status === "RUNNING" && !activeBrainSlots.includes(s)).length;
  const otherActiveAbaCnt = slots.filter((s) => s.status === "ABA_ABA" && !activeBrainSlots.includes(s)).length;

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
        method_score: focusedSlot.confluence ?? 1,
        checks: [],
        reason: focusedSlot.entry_reason,
        setup_type: "RUNNING_TRADE",
        aba_aba_condition: focusedSlot.invalidation,
      }
    : null;

  const useM15Base = focusedSlot?.timeframe === "15m" || timeframe === "15m";
  const chartBaseHigh = useM15Base ? (data?.base_high ?? data?.base_m5_high ?? null) : (data?.base_m5_high ?? data?.base_high ?? null);
  const chartBaseLow = useM15Base ? (data?.base_low ?? data?.base_m5_low ?? null) : (data?.base_m5_low ?? data?.base_low ?? null);

  const isHighSpread =
    data?.spread != null && data?.max_spread != null && data.spread > data.max_spread;
  const activeStats = activeTab === "live" ? liveStats : (report?.full ?? null);

  const handleSelectSlot = (slot: SlotState) => {
    setSelectedSlotId(slot.id);
    if (activeBrain !== "ALL" && slot.id !== activeBrain) {
      setActiveBrain("ALL");
    }
  };

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900 font-sans">
      {/* 10-Second Auto-Dismiss Toast Notifications */}
      {toasts.length > 0 && (
        <div
          className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 w-[340px] max-w-[calc(100vw-2rem)] pointer-events-none"
          aria-live="polite"
        >
          {toasts.map((toast) => {
            const isCancel = toast.kind === "ABA_CANCEL";
            const isWarn = toast.kind === "RUNNING_WARN";
            const isLock = toast.kind === "LOCK";
            const cls = isCancel
              ? "bg-rose-50 border-rose-300 text-rose-950"
              : isWarn
              ? "bg-amber-50 border-amber-300 text-amber-950"
              : isLock
              ? "bg-emerald-50 border-emerald-300 text-emerald-950"
              : "bg-white border-slate-300 text-slate-900";
            const icon = isCancel ? (
              <XCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
            ) : isWarn ? (
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
            ) : isLock ? (
              <Lock className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
            ) : (
              <CheckCircle2 className="w-4 h-4 text-slate-600 shrink-0 mt-0.5" />
            );
            return (
              <div
                key={toast.id}
                className={`pointer-events-auto rounded-xl border shadow-lg p-3 text-xs flex items-start gap-2.5 ${cls}`}
              >
                {icon}
                <div className="flex-1 min-w-0 space-y-0.5">
                  <div className="font-bold leading-snug">{toast.title}</div>
                  <div className="text-[11px] leading-relaxed opacity-90">{toast.reason}</div>
                  <div className="text-[10px] font-mono opacity-60 pt-0.5">
                    Auto-tutup 10 detik
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => dismissToast(toast.id)}
                  aria-label="Tutup notifikasi"
                  className="p-0.5 rounded hover:bg-black/10 transition cursor-pointer shrink-0"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      )}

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
                <span>5 Metode Utama (C3) • SL Maks $10 • TP 1:3.0 &amp; Lock +0.60R→+0.15R</span>
                {data && (
                  <>
                    <span className="text-slate-400">
                      • <Clock className="w-3 h-3 inline mr-0.5" />
                      {data.session}
                    </span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">
                      Aktif: {totalRunCnt}R / {totalAbaCnt}A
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
              <strong>Spread Tinggi:</strong> ${data?.spread?.toFixed(2)} &gt; batas M15 ${data?.max_spread?.toFixed(2)} (M5: $0.30). Entry baru yang melewati batas ditahan otomatis.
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
                    {useM15Base ? "Base M1 (M15)" : "Base N1 (M5)"}
                  </span>
                  {(activeBrain === "ALL" || activeBrain === "B2") && (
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
                      Fokus Chart: {focusedSlot.id}
                      {focusedSlot.trigger_setup ? ` (${focusedSlot.trigger_setup})` : ""} {focusedSlot.direction}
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
                timeframe={data?.timeframe ?? timeframe}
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
                fvgZone={activeBrain === "ALL" || activeBrain === "B2" ? (data?.fvg_zone ?? null) : null}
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
                    Referensi Backtest 7 Thn (M1)
                  </button>
                </div>
                {activeTab === "live" ? (
                  <span className="text-[11px] font-mono text-slate-500">
                    Permanen • semua metode digabung (B1–B5 + riwayat lama)
                  </span>
                ) : (
                  report?.bars && (
                    <span className="text-[11px] font-mono text-slate-500">
                      {report.bars.m1 ? `M1 ${report.bars.m1.toLocaleString()} • ` : ""}
                      M5 {report.bars.m5.toLocaleString()} • M15 {report.bars.m15.toLocaleString()}
                      {report.hard_sl_cap_usd ? ` • SL≤$${report.hard_sl_cap_usd}` : ""}
                    </span>
                  )
                )}
              </div>

              {activeStats && (
                <>
                  {/* Summary Cards: ALWAYS combined ALL methods */}
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                    <StatBox
                      label="Total Semua Trade"
                      value={`${activeStats.total_trades} (${activeStats.trades_per_day}/hr)`}
                    />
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
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                      {activeStats.by_brain.map((b) => (
                        <div
                          key={b.brain}
                          className={`px-3 py-2 rounded-lg border text-xs flex items-center justify-between gap-2 ${
                            BRAIN_BADGE_STYLE[b.brain] ?? "bg-slate-50 border-slate-200 text-slate-800"
                          }`}
                        >
                          <div className="min-w-0">
                            <div className="font-bold text-slate-900 truncate">{b.name}</div>
                            {b.members && (
                              <div className="text-[10px] text-slate-600 truncate">{b.members}</div>
                            )}
                            <div className="text-[10px] font-mono text-slate-600">
                              n={b.trades} ({b.trades_per_day}/hr) • PF {b.pf}
                              {b.avg_sl_usd != null ? ` • SL ~$${b.avg_sl_usd.toFixed(2)}` : ""}
                            </div>
                          </div>
                          <div className="text-right font-mono shrink-0">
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

                  {/* Causal Confluence Breakdown (Backtest Report) */}
                  {activeStats.by_confluence && activeStats.by_confluence.length > 0 && (
                    <div className="space-y-1.5 pt-1">
                      <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                        Konfluensi Kausal Antar-Metode (-30..0 mnt) • Saran Ukuran Lot
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                        {activeStats.by_confluence.map((c) => {
                          const lotHint = c.tier.startsWith("3+") ? "1.5×" : c.tier.startsWith("2/") ? "1.0×" : "0.5×";
                          return (
                            <div
                              key={c.tier}
                              className="px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-xs flex items-center justify-between"
                            >
                              <div>
                                <div className="font-bold text-slate-900">
                                  {c.tier}{" "}
                                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-white border border-slate-300 text-slate-700 ml-1">
                                    Lot {lotHint}
                                  </span>
                                </div>
                                <div className="text-[11px] font-mono text-slate-600">
                                  n={c.trades} • WR {c.wr}% • PF {c.pf}
                                </div>
                              </div>
                              <div className={`font-mono font-bold ${c.net_r >= 0 ? "text-[#089981]" : "text-[#f23645]"}`}>
                                {c.net_r >= 0 ? "+" : ""}
                                {c.net_r}R
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Empirical Risk Tier Breakdown (Backtest Report) */}
                  {activeStats.by_risk_tier && activeStats.by_risk_tier.length > 0 && (
                    <div className="space-y-1.5 pt-1">
                      <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                        Indikator Risiko 3 Faktor (Konfluensi • Sesi WIB • Biaya Spread/SL)
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                        {activeStats.by_risk_tier.map((r) => {
                          const rb = riskBadge(r.tier);
                          return (
                            <div
                              key={r.tier}
                              className={`px-3 py-2 rounded-lg border text-xs flex items-center justify-between ${rb?.softCls ?? "bg-slate-50 border-slate-200"}`}
                            >
                              <div>
                                <div className="font-bold flex items-center gap-1.5">
                                  <span className={`px-1.5 py-0.5 rounded text-[9px] font-mono border ${rb?.cls ?? ""}`}>
                                    {rb?.short ?? r.tier}
                                  </span>
                                  <span className="text-[11px] text-slate-700">{r.label}</span>
                                </div>
                                <div className="text-[11px] font-mono text-slate-600 mt-0.5">
                                  n={r.trades} • WR {r.wr}% • PF {r.pf}
                                </div>
                              </div>
                              <div className={`font-mono font-bold ${r.net_r >= 0 ? "text-[#089981]" : "text-[#f23645]"}`}>
                                {r.net_r >= 0 ? "+" : ""}
                                {r.net_r}R
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Per-Setup Breakdown */}
                  {activeStats.by_setup.length > 0 && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs text-left">
                        <thead className="text-slate-500 border-b border-slate-200">
                          <tr>
                            <th className="py-1.5 pr-3">Kode</th>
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
                                    BRAIN_BADGE_STYLE[s.brain || s.setup] ?? "bg-slate-50 text-slate-600 border-slate-200"
                                  }`}
                                >
                                  {s.brain || s.setup}
                                </span>
                              </td>
                              <td className="py-1.5 pr-3 font-semibold text-slate-800">
                                {s.name}
                                {s.members && (
                                  <div className="text-[10px] font-normal text-slate-500">{s.members}</div>
                                )}
                              </td>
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
                        : activeStats.trades.filter((t) => t.setup === methodFilter || t.brain === methodFilter);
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
                                  <td className="py-1.5 px-2 font-sans whitespace-nowrap">
                                    <span className="font-semibold text-slate-800">
                                      {t.setup}
                                      {t.trigger_setup && t.trigger_setup !== t.setup ? ` (${t.trigger_setup})` : ""}
                                    </span>
                                    {t.confluence != null && t.confluence >= 2 && (
                                      <span className="ml-1 px-1 py-0.5 rounded bg-sky-100 text-sky-800 text-[9px] font-mono font-bold">
                                        {t.confluence}/5
                                      </span>
                                    )}
                                  </td>
                                  <td
                                    className={`py-1.5 px-2 font-bold ${
                                      t.direction === "BUY" ? "text-[#089981]" : "text-[#f23645]"
                                    }`}
                                  >
                                    {t.direction}
                                  </td>
                                  <td className="py-1.5 px-2 text-slate-500">{t.timeframe}</td>
                                  <td className="py-1.5 px-2">{t.entry.toFixed(2)}</td>
                                  <td className="py-1.5 px-2 text-rose-600 whitespace-nowrap">
                                    {t.sl.toFixed(2)}
                                    {t.sl_usd != null && (
                                      <span className="text-[9px] text-slate-400 ml-1">(${t.sl_usd.toFixed(1)})</span>
                                    )}
                                  </td>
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
                      Belum ada riwayat trade live. Setiap sinyal dari 5 Metode yang selesai (TP 1:3.0 / Lock +0.15R / SL) akan otomatis tercatat di sini.
                    </div>
                  )}
                </>
              )}
            </div>
          </div>

          {/* Right: Konteks Pasar + 5 Metode Filter + Multi-Card RUNNING & ABA-ABA */}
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
                  <span className="font-sans font-semibold text-sky-700">Bias 4-TF:</span>
                  <span className="truncate">{data.four_tf_label}</span>
                </div>
              )}
            </div>

            {/* 5 Metode Switcher Strip */}
            <div className="bg-white border border-slate-200 rounded-xl p-2 shadow-xs space-y-1.5">
              <div className="grid grid-cols-3 gap-1.5">
                {BRAIN_TABS.map((bt) => {
                  const subSlots = bt === "ALL" ? slots : slots.filter((s) => s.id === bt);
                  const rCnt = subSlots.filter((s) => s.status === "RUNNING").length;
                  const aCnt = subSlots.filter((s) => s.status === "ABA_ABA").length;
                  const isActive = activeBrain === bt;
                  return (
                    <button
                      key={bt}
                      onClick={() => setActiveBrain(bt)}
                      className={`px-2 py-1.5 rounded-lg border text-left transition cursor-pointer ${
                        isActive
                          ? "bg-slate-900 text-white border-slate-900"
                          : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                      }`}
                    >
                      <div className="text-[11px] font-bold flex items-center justify-between gap-1">
                        <span className="flex items-center gap-1">
                          {bt === "ALL" && <Layers className="w-3 h-3 shrink-0" />}
                          {bt === "ALL" ? "Semua" : bt}
                        </span>
                        <span className="flex items-center gap-0.5 text-[9px] font-mono">
                          {rCnt > 0 && (
                            <span className="px-1 rounded bg-emerald-500 text-white font-bold">{rCnt}R</span>
                          )}
                          {aCnt > 0 && (
                            <span className="px-1 rounded bg-amber-500 text-white font-bold">{aCnt}A</span>
                          )}
                        </span>
                      </div>
                      <div className={`text-[10px] truncate ${isActive ? "text-slate-300" : "text-slate-500"}`}>
                        {bt === "ALL" ? "5 Metode" : BRAIN_SHORT[bt]}
                      </div>
                    </button>
                  );
                })}
              </div>
              {activeBrain !== "ALL" && (otherActiveRunCnt > 0 || otherActiveAbaCnt > 0) && (
                <button
                  onClick={() => setActiveBrain("ALL")}
                  className="w-full text-[11px] px-2.5 py-1 rounded bg-amber-50 border border-amber-200 text-amber-800 hover:bg-amber-100 transition cursor-pointer flex items-center justify-between"
                >
                  <span>
                    Di metode lain ada:{" "}
                    {otherActiveRunCnt > 0 ? `${otherActiveRunCnt} RUNNING` : ""}
                    {otherActiveRunCnt > 0 && otherActiveAbaCnt > 0 ? " • " : ""}
                    {otherActiveAbaCnt > 0 ? `${otherActiveAbaCnt} ABA-ABA` : ""}
                  </span>
                  <span className="font-bold">Lihat Semua →</span>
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
            {abaInActive.map((slot) => {
              const abaTrig = slot.aba_aba?.setup;
              return (
                <AbaSlotCard
                  key={slot.id}
                  slot={slot}
                  price={data?.price ?? null}
                  baseHigh={
                    abaTrig === "N1" || abaTrig === "N5"
                      ? (data?.base_m5_high ?? null)
                      : abaTrig === "M1"
                      ? (data?.base_high ?? null)
                      : null
                  }
                  baseLow={
                    abaTrig === "N1" || abaTrig === "N5"
                      ? (data?.base_m5_low ?? null)
                      : abaTrig === "M1"
                      ? (data?.base_low ?? null)
                      : null
                  }
                  onSelect={() => handleSelectSlot(slot)}
                />
              );
            })}

            {runningInActive.length === 0 && abaInActive.length === 0 && (
              <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs flex items-start gap-2 text-xs text-slate-600">
                {loading && !data ? (
                  <>
                    <RefreshCw className="w-4 h-4 text-sky-500 shrink-0 mt-0.5 animate-spin" />
                    <span>Memuat data pasar &amp; status sinyal 5 Metode...</span>
                  </>
                ) : (
                  <>
                    <ShieldAlert className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                    <span>
                      Belum ada sinyal aktif / ABA-ABA{" "}
                      <strong>{activeBrain === "ALL" ? "di 5 Metode" : `di ${activeBrain}`}</strong>. Semua metode memantau 24/7 secara independen dengan SL maks $10.
                    </span>
                  </>
                )}
              </div>
            )}

            {/* Compact Status List for 5 Metode */}
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  Status 5 Metode
                </h2>
                <span className="text-[10px] font-mono text-slate-500">
                  SL≤$10 • TP 1:3.0 • Lock +0.15R
                </span>
              </div>
              {activeBrainSlots.map((slot) => (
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
                      {slot.trigger_setup && (
                        <span className="ml-1.5 px-1.5 py-0.5 rounded bg-white border border-slate-200 text-[10px] font-mono text-slate-700">
                          {slot.trigger_setup}
                        </span>
                      )}
                    </span>
                    <div className="flex items-center gap-1 shrink-0">
                      {slot.risk_tier && (() => {
                        const rb = riskBadge(slot.risk_tier);
                        return rb ? (
                          <span
                            title={slot.risk_reason}
                            className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-bold border ${rb.cls}`}
                          >
                            {rb.short}
                          </span>
                        ) : null;
                      })()}
                      {slot.warning && <AlertTriangle className="w-3.5 h-3.5 text-amber-600" />}
                      {slot.status === "RUNNING" ? (
                        <CheckCircle2 className="w-3.5 h-3.5 text-[#089981]" />
                      ) : slot.status === "ABA_ABA" ? (
                        <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
                      ) : (
                        <XCircle className="w-3.5 h-3.5 text-slate-400" />
                      )}
                    </div>
                  </div>
                  {slot.members && (
                    <div className="text-[10px] text-slate-500 mt-0.5">{slot.members}</div>
                  )}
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
  const conf = confluenceBadge(slot.confluence);
  const rb = riskBadge(slot.risk_tier);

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
        <div className="flex items-center gap-1.5 flex-wrap">
          {rb && (
            <span
              title={slot.risk_reason}
              className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold border ${rb.cls}`}
            >
              {rb.label}
            </span>
          )}
          <span className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold border ${conf.cls}`}>
            Konfluensi {conf.label}
          </span>
          <span
            className={`px-2.5 py-0.5 rounded-full text-[11px] font-bold ${
              isBuy ? "bg-[#089981] text-white" : "bg-[#f23645] text-white"
            }`}
          >
            RUNNING {slot.direction}
          </span>
        </div>
      </div>
      {slot.risk_reason && rb && (
        <div className={`px-2.5 py-1 rounded-md border text-[10px] font-medium ${rb.softCls}`}>
          {slot.risk_reason}
        </div>
      )}

      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-xs font-semibold text-slate-900 flex flex-wrap items-center gap-1.5">
            <span>{slot.name}</span>
            {slot.trigger_setup && (
              <span className="px-1.5 py-0.5 rounded bg-white border border-slate-300 text-[10px] font-mono font-bold text-slate-700">
                Dipicu: {slot.trigger_setup}
              </span>
            )}
          </div>
          {slot.members && (
            <div className="text-[10px] text-slate-600 mt-0.5">{slot.members}</div>
          )}
        </div>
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

      {/* Non-auto-cut Weakening Warning Strip */}
      {slot.warning && (
        <div className="bg-amber-100 border border-amber-400 rounded-lg p-2.5 flex items-start gap-2 text-amber-950 text-[11px]">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-700" />
          <div className="leading-snug">
            <strong>Melemah (Tidak auto-cut):</strong> {slot.warning} Pertimbangkan{" "}
            <strong>Tutup Layer</strong> manual jika zona sudah tidak meyakinkan.
          </div>
        </div>
      )}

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
          Risiko SL Awal (maks $10):{" "}
          {slDistUsd !== null ? `${slDistUsd.toFixed(2)}$ (${(slDistUsd * 10).toFixed(0)} pip)` : "--"}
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
  const conf = confluenceBadge(slot.confluence);
  const rb = riskBadge(slot.risk_tier);

  let baseProgressPct: number | null = null;
  let distToEntryUsd: number | null = null;
  let distToCancelUsd: number | null = null;
  if (
    (aba.setup === "M1" || aba.setup === "N1" || aba.setup === "N5") &&
    baseHigh !== null &&
    baseLow !== null &&
    price !== null
  ) {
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
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-bold uppercase tracking-wider text-amber-900 text-[11px] flex items-center gap-1.5">
          <Target className="w-3.5 h-3.5" />
          ABA-ABA • {slot.id}
        </span>
        <div className="flex items-center gap-1.5 flex-wrap">
          {rb && (
            <span
              title={slot.risk_reason}
              className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold border ${rb.cls}`}
            >
              {rb.label}
            </span>
          )}
          <span className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold border ${conf.cls}`}>
            {conf.label}
          </span>
          <span className="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-amber-500 text-white">
            SIAP {aba.direction}
          </span>
        </div>
      </div>
      {slot.risk_reason && rb && (
        <div className={`px-2.5 py-1 rounded-md border text-[10px] font-medium ${rb.softCls}`}>
          {slot.risk_reason}
        </div>
      )}

      <div className="bg-white border border-amber-200 rounded-lg p-2.5 space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-1">
          <div className="font-bold text-slate-900">{slot.name}</div>
          <span className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-300 text-[10px] font-mono font-bold text-amber-900">
            Dipicu: {aba.setup}
          </span>
        </div>
        {slot.members && (
          <div className="text-[10px] text-slate-500">{slot.members}</div>
        )}
        <div className="text-[11px] font-medium text-slate-700">{aba.name}</div>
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
