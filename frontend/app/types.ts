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
  supply_zone: ZoneLevel | null;
  demand_zone: ZoneLevel | null;
  fvg_zone: FvgLevel | null;
  candles: CandlePoint[];
  ema20: LinePoint[];
  ema50: LinePoint[];
  regime: string;
  session: string;
  h4_bias: string;
  signal: TradeSignal;
  tp1: number | null;
  tp2: number | null;
  tp1_hit: boolean;
  aba_aba: AbaAbaInfo | null;
}

export interface SetupStat {
  setup: string;
  name: string;
  trades: number;
  wr: number;
  net_r: number;
  exp_r: number;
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
  setup_type: string;
  direction: "BUY" | "SELL";
  timeframe: string;
  entry: number;
  sl: number;
  tp1: number;
  tp2: number;
  outcome: string;
  win: number;
  pnl_r: number;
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
  by_setup: SetupStat[];
  by_year: YearStat[];
  trades: TripleTrade[];
}

export interface TripleBacktestReport {
  engine: string;
  date_range: string;
  bars: { m5: number; m15: number; h1: number; h4: number };
  full: TripleStats;
  test_20: TripleStats;
}
