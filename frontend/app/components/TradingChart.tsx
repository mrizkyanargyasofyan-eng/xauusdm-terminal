"use client";

import { useEffect, useRef } from "react";
import {
  CandlestickSeries,
  ColorType,
  createChart,
  IChartApi,
  IPriceLine,
  ISeriesApi,
  LineSeries,
  LineStyle,
  UTCTimestamp,
} from "lightweight-charts";
import { CandlePoint, FvgLevel, LinePoint, TradeSignal, ZoneLevel } from "../types";

interface TradingChartProps {
  timeframe: string;
  candles: CandlePoint[];
  ema20: LinePoint[];
  ema50: LinePoint[];
  signal: TradeSignal | null;
  tp1: number | null;
  tp2: number | null;
  lockActive?: boolean;
  focusLabel?: string | null;
  baseHigh: number | null;
  baseLow: number | null;
  supplyZone: ZoneLevel | null;
  demandZone: ZoneLevel | null;
  fvgZone: FvgLevel | null;
}

export default function TradingChart({
  timeframe,
  candles,
  ema20,
  ema50,
  signal,
  tp1,
  tp2,
  lockActive = false,
  focusLabel = null,
  baseHigh,
  baseLow,
  supplyZone,
  demandZone,
  fvgZone,
}: TradingChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const ema20SeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const ema50SeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);
  const hasFittedRef = useRef(false);
  const prevFirstTimeRef = useRef<number | null>(null);
  const prevLastTimeRef = useRef<number | null>(null);
  const prevTimeframeRef = useRef<string | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const chart = createChart(container, {
      layout: { background: { type: ColorType.Solid, color: "#ffffff" }, textColor: "#475569" },
      grid: { vertLines: { color: "#f1f5f9" }, horzLines: { color: "#f1f5f9" } },
      crosshair: { mode: 1 },
      rightPriceScale: { borderColor: "#e2e8f0" },
      timeScale: { borderColor: "#e2e8f0", timeVisible: true, secondsVisible: false },
      width: container.clientWidth,
      height: container.clientHeight || 420,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#089981",
      downColor: "#f23645",
      borderVisible: false,
      wickUpColor: "#089981",
      wickDownColor: "#f23645",
      priceFormat: { type: "price", precision: 3, minMove: 0.001 },
    });

    const ema20Series = chart.addSeries(LineSeries, {
      color: "#f59e0b",
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const ema50Series = chart.addSeries(LineSeries, {
      color: "#0284c7",
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    ema20SeriesRef.current = ema20Series;
    ema50SeriesRef.current = ema50Series;

    const observer = new ResizeObserver((entries) => {
      if (entries[0] && chartRef.current) {
        const { width, height } = entries[0].contentRect;
        chartRef.current.applyOptions({ width, ...(height > 0 ? { height } : {}) });
      }
    });
    observer.observe(container);

    return () => {
      observer.disconnect();
      chart.remove();
      chartRef.current = null;
      candleSeriesRef.current = null;
      ema20SeriesRef.current = null;
      ema50SeriesRef.current = null;
      hasFittedRef.current = false;
    };
  }, []);

  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const ema20Series = ema20SeriesRef.current;
    const ema50Series = ema50SeriesRef.current;
    if (!candleSeries || !ema20Series || !ema50Series || candles.length === 0) return;

    const tfChanged = prevTimeframeRef.current !== timeframe;
    if (tfChanged) {
      hasFittedRef.current = false;
      prevFirstTimeRef.current = null;
      prevLastTimeRef.current = null;
      prevTimeframeRef.current = timeframe;
    }

    const firstTime = candles[0].time;
    const lastCandle = candles[candles.length - 1];
    const isIncremental =
      !tfChanged &&
      prevFirstTimeRef.current === firstTime &&
      prevLastTimeRef.current !== null &&
      lastCandle.time >= prevLastTimeRef.current;

    if (isIncremental) {
      candleSeries.update({
        time: lastCandle.time as UTCTimestamp,
        open: lastCandle.open,
        high: lastCandle.high,
        low: lastCandle.low,
        close: lastCandle.close,
      });
      if (ema20.length > 0) {
        const l20 = ema20[ema20.length - 1];
        ema20Series.update({ time: l20.time as UTCTimestamp, value: l20.value });
      }
      if (ema50.length > 0) {
        const l50 = ema50[ema50.length - 1];
        ema50Series.update({ time: l50.time as UTCTimestamp, value: l50.value });
      }
    } else {
      candleSeries.setData(
        candles.map((c) => ({
          time: c.time as UTCTimestamp,
          open: c.open,
          high: c.high,
          low: c.low,
          close: c.close,
        }))
      );
      ema20Series.setData(ema20.map((p) => ({ time: p.time as UTCTimestamp, value: p.value })));
      ema50Series.setData(ema50.map((p) => ({ time: p.time as UTCTimestamp, value: p.value })));
    }
    prevFirstTimeRef.current = firstTime;
    prevLastTimeRef.current = lastCandle.time;

    for (const line of priceLinesRef.current) {
      candleSeries.removePriceLine(line);
    }
    priceLinesRef.current = [];

    if (baseHigh !== null) {
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: baseHigh,
          color: "rgba(100, 116, 139, 0.75)",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "Base H",
        })
      );
    }
    if (baseLow !== null) {
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: baseLow,
          color: "rgba(100, 116, 139, 0.75)",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: "Base L",
        })
      );
    }
    if (fvgZone !== null) {
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: fvgZone.top,
          color: "rgba(99, 102, 241, 0.7)",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: `FVG T`,
        })
      );
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: fvgZone.bot,
          color: "rgba(99, 102, 241, 0.7)",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: `FVG B`,
        })
      );
    }
    if (supplyZone !== null) {
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: supplyZone.proximal,
          color: "rgba(242, 54, 69, 0.7)",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: `SNR R`,
        })
      );
    }
    if (demandZone !== null) {
      priceLinesRef.current.push(
        candleSeries.createPriceLine({
          price: demandZone.proximal,
          color: "rgba(8, 153, 129, 0.7)",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: `SNR S`,
        })
      );
    }

    if (signal && (signal.direction === "BUY" || signal.direction === "SELL")) {
      const prefix = focusLabel ? `${focusLabel} ` : "";
      if (signal.entry !== null) {
        priceLinesRef.current.push(
          candleSeries.createPriceLine({
            price: signal.entry,
            color: "#1d75d8",
            lineWidth: 2,
            lineStyle: LineStyle.Solid,
            axisLabelVisible: true,
            title: `${prefix}ENTRY ${signal.direction}`,
          })
        );
      }
      if (signal.sl !== null) {
        priceLinesRef.current.push(
          candleSeries.createPriceLine({
            price: signal.sl,
            color: lockActive ? "#059669" : "#f23645",
            lineWidth: 2,
            lineStyle: lockActive ? LineStyle.Dashed : LineStyle.Solid,
            axisLabelVisible: true,
            title: lockActive ? `${prefix}LOCK +0.15R` : `${prefix}SL`,
          })
        );
      }
      if (tp1 !== null && !lockActive) {
        priceLinesRef.current.push(
          candleSeries.createPriceLine({
            price: tp1,
            color: "#d97706",
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: `${prefix}Lock @ +0.60R`,
          })
        );
      }
      if (tp2 !== null) {
        priceLinesRef.current.push(
          candleSeries.createPriceLine({
            price: tp2,
            color: "#047857",
            lineWidth: 2,
            lineStyle: LineStyle.Solid,
            axisLabelVisible: true,
            title: `${prefix}TP (1:${signal.risk_reward ?? 3.0})`,
          })
        );
      }
    }

    if (!hasFittedRef.current && chartRef.current) {
      chartRef.current.timeScale().fitContent();
      hasFittedRef.current = true;
    }
  }, [timeframe, candles, ema20, ema50, signal, tp1, tp2, lockActive, focusLabel, baseHigh, baseLow, supplyZone, demandZone, fvgZone]);

  return (
    <div className="w-full rounded-xl overflow-hidden border border-slate-200 bg-white">
      <div ref={containerRef} className="w-full h-[340px] sm:h-[440px] lg:h-[500px]" />
    </div>
  );
}
