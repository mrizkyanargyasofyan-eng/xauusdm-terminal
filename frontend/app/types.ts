export interface CandlePoint {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
}

export interface LinePoint {
  time: number;
  value: number;
}

export interface MethodCheck {
  name: string;
  passed: boolean;
  detail: string;
}

export interface TradeSignal {
  timestamp: number;
  time_iso: string;
  direction: "BUY" | "SELL" | "STANDBY_BUY" | "STANDBY_SELL" | "WAIT";
  entry: number | null;
  sl: number | null;
  tp: number | null;
  risk_reward: number | null;
  ai_confidence: number;
  method_score: number;
  checks: MethodCheck[];
  reason: string;
  setup_type: string;
  aba_aba_condition?: string;
}

export interface ZoneLevel {
  proximal: number;
  distal: number;
  score: number;
}

export interface FvgLevel {
  direction: "BUY" | "SELL";
  top: number;
  bot: number;
  age: number;
}

export interface AbaAbaInfo {
  setup: string;
  name: string;
  direction: "BUY" | "SELL";
  zone: string;
  reason?: string;
  trigger: string;
  invalidation: string;
}

export interface AlertEvent {
  id: string;
  kind: "ABA_CANCEL" | "RUNNING_WARN" | "LOCK" | "CLOSE";
  brain: string;
  title: string;
  reason: string;
  ts: number;
}

export interface SlotState {
  id: string;
  name: string;
  brain: string;
  members?: string;
  trigger_setup?: string | null;
  timeframe: string;
  status: "RUNNING" | "ABA_ABA" | "WAIT";
  direction: "BUY" | "SELL" | null;
  entry: number | null;
  sl: number | null;
  active_sl: number | null;
  lock_trigger: number | null;
  lock_price: number | null;
  lock_active: boolean;
  tp: number | null;
  risk_reward: number;
  pnl_usd: number | null;
  pnl_r: number | null;
  sl_usd: number | null;
  confluence?: number;
  risk_tier?: "LOW" | "MID" | "HIGH" | null;
  risk_reason?: string;
  risk_score?: number | null;
  warning?: string | null;
  entry_reason: string;
  invalidation: string;
  aba_aba: AbaAbaInfo | null;
  detail: string;
}

export interface NewsEventInfo {
  title: string;
  event_ts: number;
  time_wib: string;
  pause_start_wib?: string;
  resume_wib?: string;
  minutes_to_event?: number;
  minutes_to_resume?: number;
  minutes_until?: number;
}

export interface NewsGuard {
  blocked: boolean;
  before_min: number;
  after_min: number;
  active_event: NewsEventInfo | null;
  next_event: NewsEventInfo | null;
  source_ok: boolean;
  event_count: number;
}

export interface MarketPayload {
  symbol: string;
  timeframe: string;
  source: string;
  session_label: string;
  price: number;
  spread: number;
  max_spread: number;
  change: number;
  change_pct: number;
  candle_seconds_left: number;
  base_high: number | null;
  base_low: number | null;
  base_m5_high?: number | null;
  base_m5_low?: number | null;
  supply_zone: ZoneLevel | null;
  demand_zone: ZoneLevel | null;
  fvg_zone: FvgLevel | null;
  candles: CandlePoint[];
  ema20: LinePoint[];
  ema50: LinePoint[];
  regime: string;
  session: string;
  h4_bias: string;
  four_tf_label?: string;
  signal: TradeSignal;
  tp1: number | null;
  tp2: number | null;
  tp1_hit: boolean;
  aba_aba: AbaAbaInfo | null;
  slots?: SlotState[];
  alerts?: AlertEvent[];
  news_guard?: NewsGuard | null;
  open_monday_blocked?: boolean;
}

export interface SetupStat {
  setup: string;
  name: string;
  brain?: string;
  members?: string;
  trades: number;
  wr: number;
  net_r: number;
  exp_r: number;
}

export interface BrainStat {
  brain: string;
  name: string;
  members?: string;
  trades: number;
  trades_per_day: number;
  wr: number;
  pf: number;
  net_r: number;
  exp_r: number;
  avg_sl_usd?: number;
}

export interface ConfluenceStat {
  tier: string;
  trades: number;
  wr: number;
  pf: number;
  net_r: number;
  exp_r: number;
}

export interface RiskTierStat {
  tier: "LOW" | "MID" | "HIGH";
  label: string;
  trades: number;
  wr: number;
  pf: number;
  net_r: number;
  exp_r: number;
}

export interface MonthStat {
  month: number;
  trades: number;
  wr: number;
  net_r: number;
}

export interface YearStat {
  year: number;
  trades: number;
  wr: number;
  net_r: number;
}

export interface TripleTrade {
  timestamp: number;
  time_iso: string;
  year: number;
  setup: string;
  trigger_setup?: string;
  setup_type: string;
  brain?: string;
  direction: "BUY" | "SELL";
  timeframe: string;
  entry: number;
  sl: number;
  tp1: number;
  tp2: number;
  outcome: string;
  win: number;
  pnl_r: number;
  confluence?: number;
  risk_tier?: "LOW" | "MID" | "HIGH";
  risk_score?: number;
  sl_usd?: number;
  entry_reason?: string;
}

export interface TripleStats {
  total_trades: number;
  wins: number;
  losses: number;
  win_rate: number;
  profit_factor: number;
  net_r: number;
  expectancy_r: number;
  max_drawdown_r: number;
  trades_per_day: number;
  avg_sl_usd?: number;
  by_setup: SetupStat[];
  by_brain?: BrainStat[];
  by_year: YearStat[];
  by_confluence?: ConfluenceStat[];
  by_risk_tier?: RiskTierStat[];
  trades: TripleTrade[];
}

export interface TripleBacktestReport {
  engine: string;
  date_range: string;
  bars: { m1?: number; m5: number; m15: number; m30?: number; h1: number; h4: number };
  hard_sl_cap_usd?: number;
  full: TripleStats;
  test_20: TripleStats;
  year_2026?: TripleStats & { by_month?: MonthStat[] };
}
