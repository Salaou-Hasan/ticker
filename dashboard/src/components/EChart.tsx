"use client";
import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { EChartsOption } from "echarts";

export type EChartInstance = echarts.ECharts;

export default function EChart({
  option,
  ariaLabel,
  className,
  onClick,
  onReady,
}: {
  option: EChartsOption;
  ariaLabel?: string;
  className?: string;
  onClick?: (params: unknown) => void;
  onReady?: (chart: EChartInstance | null) => void;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const clickRef = useRef<((params: unknown) => void) | undefined>(onClick);
  const onReadyRef = useRef(onReady);
  clickRef.current = onClick;
  onReadyRef.current = onReady;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    onReadyRef.current?.(chart);
    chart.on("click", (params) => clickRef.current?.(params));
    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      if (chartRef.current === chart) chartRef.current = null;
      onReadyRef.current?.(null);
      chart.dispose();
    };
  }, []);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const prepared: EChartsOption = reduced
      ? {
          ...option,
          animation: false,
          animationDuration: 0,
          animationDurationUpdate: 0,
        }
      : option;
    chart.setOption(prepared, { notMerge: false, replaceMerge: ["series"] });
  }, [option]);

  return (
    <div
      ref={ref}
      className={className}
      role="img"
      aria-label={ariaLabel}
      style={{ width: "100%", height: "100%", minWidth: 0 }}
    />
  );
}
