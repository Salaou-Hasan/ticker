"use client";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  type PointerEvent as ReactPointerEvent,
} from "react";
import type { EChartsOption } from "echarts";
import EChart, { type EChartInstance } from "@/components/EChart";
import { fmtTick, smoothData } from "@/lib/format";

export type ChartSeries = {
  label: string;
  data: (number | null)[];
  color: string;
  points?: boolean;
  fmt?: (v: number) => string;
};

const MONO =
  'ui-monospace, "JetBrains Mono", "SF Mono", "Cascadia Code", Menlo, Consolas, monospace';

const GRID = { left: 46, right: 12, top: 12, bottom: 26 } as const;

type PlottedPoint = { x: number; y: number };

type HoverSeries = {
  label: string;
  color: string;
  fmt: (v: number) => string;
  kind: "dense" | "sparse";
  points: PlottedPoint[];
};

type ChartModel = {
  option: EChartsOption;
  hoverSeries: HoverSeries[];
  snapXs: number[];
};

function nearestSortedIndex(sorted: number[], target: number): number {
  if (!sorted.length) return -1;
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  if (lo === 0) return 0;
  const prev = lo - 1;
  return Math.abs(sorted[lo] - target) <= Math.abs(sorted[prev] - target) ? lo : prev;
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Dense per-step series (thousands of noisy points) collapse into a solid band
// when drawn 1:1 inside a chart card. Average points into pixel-friendly buckets
// so the plotted line reads as a trend; hover values are interpolated from the
// plotted curve while sparse eval series keep their exact recorded points.
const MAX_DENSE_POINTS = 200;

function pointsFromValues(
  labels: number[],
  values: (number | null)[]
): PlottedPoint[] {
  const points: PlottedPoint[] = [];
  for (let i = 0; i < labels.length; i++) {
    const v = values[i];
    if (v != null && !Number.isNaN(v)) {
      points.push({ x: labels[i], y: v });
    }
  }
  return points;
}

function bucketAveragePoints(
  labels: number[],
  values: (number | null)[],
  maxPoints: number
): PlottedPoint[] {
  const n = labels.length;
  if (n <= maxPoints) return pointsFromValues(labels, values);
  const bucketSize = Math.ceil(n / maxPoints);
  const points: PlottedPoint[] = [];
  for (let start = 0; start < n; start += bucketSize) {
    const end = Math.min(n, start + bucketSize);
    let sum = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      const v = values[i];
      if (v != null && !Number.isNaN(v)) {
        sum += v;
        count++;
      }
    }
    if (count > 0) {
      const midIndex = Math.min(n - 1, Math.floor((start + end - 1) / 2));
      points.push({ x: labels[midIndex], y: sum / count });
    }
  }
  return points;
}

function valueAtX(s: HoverSeries, x: number): number | null {
  const pts = s.points;
  if (!pts.length) return null;
  if (s.kind === "sparse") {
    let lo = 0;
    let hi = pts.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (pts[mid].x === x) return pts[mid].y;
      if (pts[mid].x < x) lo = mid + 1;
      else hi = mid - 1;
    }
    return null;
  }
  if (x <= pts[0].x) return pts[0].y;
  if (x >= pts[pts.length - 1].x) return pts[pts.length - 1].y;
  let lo = 0;
  let hi = pts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (pts[mid].x < x) lo = mid + 1;
    else hi = mid;
  }
  const right = pts[lo];
  if (right.x === x) return right.y;
  const left = pts[lo - 1];
  const span = right.x - left.x;
  if (!(span > 0)) return right.y;
  return left.y + ((right.y - left.y) * (x - left.x)) / span;
}

export default function TimeSeriesChart({
  labels,
  series,
  smoothing = 0,
  yLog = false,
}: {
  labels: number[];
  series: ChartSeries[];
  smoothing?: number;
  yLog?: boolean;
}) {
  const hasPositive = series.some((s) =>
    s.data.some((v) => v != null && v > 0)
  );
  const useLog = yLog && hasPositive;

  const model = useMemo<ChartModel>(() => {
    const smoothed = series.map((s) => smoothData(s.data, smoothing));
    const cleanValue = (v: number | null | undefined) =>
      v == null || Number.isNaN(v) || (useLog && v <= 0) ? null : v;
    const cleaned = smoothed.map((arr) => arr.map(cleanValue));

    const hoverSeries: HoverSeries[] = series.map((s, si) => {
      const sparse = Boolean(s.points);
      const points =
        sparse || labels.length <= MAX_DENSE_POINTS
          ? pointsFromValues(labels, cleaned[si])
          : bucketAveragePoints(labels, cleaned[si], MAX_DENSE_POINTS);
      return {
        label: s.label,
        color: s.color,
        fmt: s.fmt ?? fmtTick,
        kind: sparse ? "sparse" : "dense",
        points,
      };
    });

    const snapSet = new Set<number>();
    for (const s of hoverSeries) {
      for (const p of s.points) snapSet.add(p.x);
    }
    const snapXs = Array.from(snapSet).sort((a, b) => a - b);

    const chartSeries = hoverSeries.map((s, si) => {
      const data: [number, number][] = s.points.map((p) => [p.x, p.y]);
      return {
        id: `series-${si}-${s.label}`,
        name: s.label,
        type: "line" as const,
        data,
        smooth: 0.22,
        connectNulls: true,
        showSymbol: s.kind === "sparse",
        symbol: "circle",
        symbolSize: 5,
        lineStyle: {
          width: s.kind === "sparse" ? 1.7 : 1.8,
          color: s.color,
          cap: "round" as const,
          join: "round" as const,
        },
        itemStyle: {
          color: s.color,
          borderColor: "#0a0a0b",
          borderWidth: s.kind === "sparse" ? 1 : 0,
        },
        emphasis: { focus: "series" as const, scale: false },
        progressive: 0,
        z: s.kind === "sparse" ? 3 : 2,
      };
    });

    const option: EChartsOption = {
      animation: true,
      animationDuration: 650,
      animationDurationUpdate: 280,
      animationEasing: "cubicOut",
      animationEasingUpdate: "cubicOut",
      grid: GRID,
      legend: { show: false },
      xAxis: {
        type: "value",
        scale: true,
        axisLine: { lineStyle: { color: "#1e1e22" } },
        axisTick: { show: true, lineStyle: { color: "#1e1e22" }, length: 4 },
        axisLabel: {
          color: "#5a5a62",
          fontFamily: MONO,
          fontSize: 10,
          formatter: (v: number) => String(Math.round(v)),
          hideOverlap: true,
        },
        splitLine: { show: false },
      },
      yAxis: {
        type: useLog ? "log" : "value",
        logBase: 10,
        scale: true,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: "#5a5a62",
          fontFamily: MONO,
          fontSize: 10,
          formatter: (v: number) => fmtTick(v),
        },
        splitLine: { show: true, lineStyle: { color: "#17171a", width: 1 } },
        minorSplitLine: { show: false },
      },
      series: chartSeries,
    };

    return { option, hoverSeries, snapXs };
  }, [labels, series, smoothing, useLog]);

  const wrapRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<EChartInstance | null>(null);
  const crossRef = useRef<HTMLDivElement | null>(null);
  const tipRef = useRef<HTMLDivElement | null>(null);
  const markerRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const modelRef = useRef(model);
  modelRef.current = model;
  const lastHoverRef = useRef<{ idx: number; model: ChartModel } | null>(null);
  const pointerRef = useRef<{ clientX: number; clientY: number } | null>(null);

  const hideHover = useCallback(() => {
    lastHoverRef.current = null;
    if (crossRef.current) crossRef.current.style.display = "none";
    if (tipRef.current) tipRef.current.style.display = "none";
    for (const el of markerRefs.current) {
      if (el) el.style.display = "none";
    }
  }, []);

  const handleChartReady = useCallback(
    (chart: EChartInstance | null) => {
      chartRef.current = chart;
      if (!chart) hideHover();
    },
    [hideHover]
  );

  const positionTip = useCallback((clientX: number, clientY: number) => {
    const tip = tipRef.current;
    if (!tip) return;
    const margin = 8;
    const gap = 14;
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    let x = clientX + gap;
    if (x + w + margin > window.innerWidth) x = clientX - w - gap;
    x = Math.max(margin, Math.min(x, window.innerWidth - w - margin));
    let y = clientY - h / 2;
    y = Math.max(margin, Math.min(y, window.innerHeight - h - margin));
    tip.style.transform = `translate3d(${x}px, ${y}px, 0)`;
  }, []);

  const showHover = useCallback(
    (clientX: number, clientY: number) => {
      pointerRef.current = { clientX, clientY };
      const chart = chartRef.current;
      const wrap = wrapRef.current;
      const cross = crossRef.current;
      const tip = tipRef.current;
      if (!chart || !wrap || !cross || !tip) return;
      const rect = wrap.getBoundingClientRect();
      const localX = clientX - rect.left;
      const localY = clientY - rect.top;
      if (
        localX < GRID.left ||
        localX > rect.width - GRID.right ||
        localY < GRID.top ||
        localY > rect.height - GRID.bottom
      ) {
        hideHover();
        return;
      }
      const m = modelRef.current;
      if (!m.snapXs.length) {
        hideHover();
        return;
      }
      const rawX = chart.convertFromPixel({ xAxisIndex: 0 }, localX);
      const dataX = Number(Array.isArray(rawX) ? rawX[0] : rawX);
      if (!Number.isFinite(dataX)) {
        hideHover();
        return;
      }
      const si = nearestSortedIndex(m.snapXs, dataX);
      if (si < 0) {
        hideHover();
        return;
      }
      const snapX = m.snapXs[si];
      const rawPx = chart.convertToPixel({ xAxisIndex: 0 }, snapX);
      const px = Number(Array.isArray(rawPx) ? rawPx[0] : rawPx);
      if (!Number.isFinite(px)) {
        hideHover();
        return;
      }

      cross.style.display = "block";
      cross.style.transform = `translate3d(${px}px, 0, 0)`;

      const last = lastHoverRef.current;
      if (!last || last.idx !== si || last.model !== m) {
        const rows: string[] = [];
        m.hoverSeries.forEach((s, i) => {
          const el = markerRefs.current[i];
          const v = valueAtX(s, snapX);
          if (el) {
            if (v == null) {
              el.style.display = "none";
            } else {
              const rawY = chart.convertToPixel({ yAxisIndex: 0 }, v);
              const py = Number(Array.isArray(rawY) ? rawY[0] : rawY);
              if (Number.isFinite(py)) {
                el.style.display = "block";
                el.style.background = s.color;
                el.style.transform = `translate3d(${px}px, ${py}px, 0)`;
              } else {
                el.style.display = "none";
              }
            }
          }
          const value =
            v == null
              ? "-"
              : escapeHtml(s.fmt(v).replace(/—/g, "-"));
          rows.push(
            `<div class="chart-tip-row"><span class="chart-tip-sw" style="background:${escapeHtml(s.color)}"></span><span class="chart-tip-name">${escapeHtml(s.label)}</span><span class="chart-tip-val">${value}</span></div>`
          );
        });
        tip.innerHTML = `<div class="chart-tip-title">step ${escapeHtml(String(snapX))}</div>${rows.join("")}`;
        lastHoverRef.current = { idx: si, model: m };
      }
      tip.style.display = "block";
      positionTip(clientX, clientY);
    },
    [hideHover, positionTip]
  );

  // Keep the snapped overlay in sync as live metric updates rebuild the model.
  useEffect(() => {
    const p = pointerRef.current;
    if (p && lastHoverRef.current) showHover(p.clientX, p.clientY);
  }, [model, showHover]);

  useEffect(() => {
    const onDocPointerDown = (e: PointerEvent) => {
      if (wrapRef.current?.contains(e.target as Node)) return;
      hideHover();
    };
    const onScroll = () => hideHover();
    document.addEventListener("pointerdown", onDocPointerDown);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      document.removeEventListener("pointerdown", onDocPointerDown);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [hideHover]);

  const handlePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "touch" && e.buttons === 0) return;
    showHover(e.clientX, e.clientY);
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    showHover(e.clientX, e.clientY);
  };

  const handlePointerLeave = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== "touch") hideHover();
  };

  return (
    <div
      ref={wrapRef}
      className="chart-wrap"
      onPointerMove={handlePointerMove}
      onPointerDown={handlePointerDown}
      onPointerLeave={handlePointerLeave}
      onPointerCancel={hideHover}
    >
      <EChart
        option={model.option}
        ariaLabel="Training metric line chart"
        className="chart-plot"
        onReady={handleChartReady}
      />
      <div
        ref={crossRef}
        className="chart-crosshair"
        aria-hidden="true"
        style={{ top: GRID.top, bottom: GRID.bottom, display: "none" }}
      />
      <div className="chart-marker-layer" aria-hidden="true">
        {series.map((s, i) => (
          <span
            key={`${i}-${s.label}`}
            ref={(el) => {
              markerRefs.current[i] = el;
            }}
            className="chart-marker"
          />
        ))}
      </div>
      <div
        ref={tipRef}
        className="chart-tip"
        role="tooltip"
        style={{ display: "none" }}
      />
    </div>
  );
}
