"use client";
import { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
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

function chartHeight(): number {
  return typeof window !== "undefined" && window.innerWidth <= 700 ? 150 : 168;
}

function buildData(
  labels: number[],
  series: ChartSeries[],
  smoothing: number,
  yLog: boolean
): uPlot.AlignedData {
  const n = labels.length;
  const smoothed = series.map((s) => smoothData(s.data, smoothing));
  const clean = (v: number | null) =>
    v == null || Number.isNaN(v) || (yLog && v <= 0) ? null : v;

  if (n <= (typeof window !== "undefined" && window.innerWidth <= 700 ? 160 : 700)) {
    return [
      labels.slice(),
      ...smoothed.map((arr) => arr.map(clean)),
    ] as unknown as uPlot.AlignedData;
  }

  // Keep the chart fast on phones: sample evenly, always keep the last step
  // and every marked point (val loss, eval repetition).
  const maxPts = typeof window !== "undefined" && window.innerWidth <= 700 ? 160 : 700;
  const keep = new Set<number>();
  const step = Math.ceil(n / maxPts);
  for (let i = 0; i < n; i += step) keep.add(i);
  keep.add(n - 1);
  series.forEach((s, si) => {
    if (!s.points) return;
    const arr = smoothed[si];
    for (let i = 0; i < n; i++) {
      if (arr[i] != null) keep.add(i);
    }
  });
  const idx = Array.from(keep).sort((a, b) => a - b);
  return [
    idx.map((i) => labels[i]),
    ...smoothed.map((arr) => idx.map((i) => clean(arr[i]))),
  ] as unknown as uPlot.AlignedData;
}

export default function UPlotChart({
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
  const wrapRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<uPlot | null>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);
  const mouseRef = useRef({ x: 0, y: 0 });

  const hasPositive = series.some((s) =>
    s.data.some((v) => v != null && v > 0)
  );
  const useLog = yLog && hasPositive;
  const seriesKey = series.map((s) => `${s.label}:${s.points ? 1 : 0}`).join("|");
  const metaRef = useRef({ labels, series, smoothing, yLog: useLog });

  useEffect(() => {
    metaRef.current = { labels, series, smoothing, yLog: useLog };
  });

  useEffect(() => {
    const el = wrapRef.current;
    const tooltip = tooltipRef.current;
    if (!el) return;

    const meta = metaRef.current;
    const height = chartHeight();

    const positionTooltip = () => {
      if (!tooltip) return;
      const maxLeft = Math.max(8, window.innerWidth - (tooltip.offsetWidth || 170) - 10);
      tooltip.style.left = `${Math.min(Math.max(8, mouseRef.current.x + 14), maxLeft)}px`;
      tooltip.style.top = `${Math.max(8, mouseRef.current.y + 14)}px`;
    };

    const opts: uPlot.Options = {
      width: el.clientWidth || 400,
      height,
      legend: { show: false },
      cursor: {
        drag: { x: false, y: false },
        points: { show: false },
      },
      scales: {
        x: { time: false },
        y: { distr: meta.yLog ? 3 : 1 },
      },
      axes: [
        {
          stroke: "#5a5a62",
          font: `10px ${MONO}`,
          size: 26,
          gap: 4,
          grid: { show: false },
          ticks: { stroke: "#1e1e22", width: 1, size: 4, show: true },
          border: { stroke: "#1e1e22", width: 1 },
          values: (_u, vals) =>
            vals.map((v) => (v == null ? "" : String(Math.round(v)))),
        },
        {
          stroke: "#5a5a62",
          font: `10px ${MONO}`,
          size: 46,
          gap: 4,
          grid: { stroke: "#17171a", width: 1, show: true },
          ticks: { show: false },
          border: { show: false },
          values: (_u, vals) =>
            vals.map((v) => (v == null ? "" : fmtTick(v))),
        },
      ],
      series: [
        { label: "step" },
        ...meta.series.map((s) => ({
          label: s.label,
          stroke: s.color,
          width: 1.5,
          points: {
            show: Boolean(s.points),
            size: 5,
            width: 0,
            fill: s.color,
            stroke: s.color,
          },
          spanGaps: Boolean(s.points),
        })),
      ],
      hooks: {
        setCursor: [
          (u) => {
            if (!tooltip) return;
            const current = metaRef.current;
            let idx = u.cursor.idx;
            if (idx == null || idx < 0) {
              tooltip.style.display = "none";
              return;
            }
            // Snap the hovered index to the nearest plotted step so the
            // tooltip always shows the exact step, even when the plotted
            // data has been subsampled (n > maxPts).
            if (typeof u.cursor.x === "number") {
              const plotted = u.data[0] || [];
              let best = -1;
              let bestD = Infinity;
              for (let i = 0; i < plotted.length; i++) {
                const d = Math.abs(plotted[i] - u.cursor.x);
                if (d < bestD) {
                  bestD = d;
                  best = i;
                }
              }
              if (best >= 0) idx = best;
            }
            if (u.data[0][idx] == null) {
              tooltip.style.display = "none";
              return;
            }
            tooltip.replaceChildren();

            const title = document.createElement("div");
            title.className = "chart-tip-title";
            title.textContent = `step ${u.data[0][idx]}`;
            tooltip.appendChild(title);

            current.series.forEach((s, si) => {
              const raw = u.data[si + 1]?.[idx];
              const v = raw == null ? null : Number(raw);
              const row = document.createElement("div");
              row.className = "chart-tip-row";

              const sw = document.createElement("span");
              sw.className = "chart-tip-sw";
              sw.style.background = s.color;

              const name = document.createElement("span");
              name.className = "chart-tip-name";
              name.textContent = s.label;

              const val = document.createElement("span");
              val.className = "chart-tip-val";
              val.textContent =
                v == null || Number.isNaN(v)
                  ? "—"
                  : (s.fmt ? s.fmt(v) : fmtTick(v));

              row.append(sw, name, val);
              tooltip.appendChild(row);
            });

            tooltip.style.display = "block";
            positionTooltip();
          },
        ],
      },
    };

    const plot = new uPlot(
      opts,
      buildData(meta.labels, meta.series, meta.smoothing, meta.yLog),
      el
    );
    plotRef.current = plot;

    const ro = new ResizeObserver(() => {
      const current = metaRef.current;
      const target = wrapRef.current;
      if (plotRef.current && target) {
        const h = chartHeight();
        plotRef.current.setSize({
          width: target.clientWidth || 400,
          height: h,
        });
        plotRef.current.setData(
          buildData(current.labels, current.series, current.smoothing, current.yLog)
        );
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      if (plotRef.current === plot) plotRef.current = null;
      plot.destroy();
      if (tooltip) tooltip.style.display = "none";
    };
    // Rebuild only when the series layout or log scale changes; data updates use setData below.
  }, [seriesKey, useLog]);

  useEffect(() => {
    const plot = plotRef.current;
    if (!plot) return;
    plot.setData(buildData(labels, series, smoothing, useLog));
  }, [labels, series, smoothing, useLog]);

  return (
    <div
      className="chart-wrap"
      onMouseMove={(e) => {
        mouseRef.current = { x: e.clientX, y: e.clientY };
        const tip = tooltipRef.current;
        if (tip && tip.style.display !== "none") {
          const maxLeft = Math.max(8, window.innerWidth - (tip.offsetWidth || 170) - 10);
          tip.style.left = `${Math.min(Math.max(8, e.clientX + 14), maxLeft)}px`;
          tip.style.top = `${Math.max(8, e.clientY + 14)}px`;
        }
      }}
      onMouseLeave={() => {
        if (tooltipRef.current) tooltipRef.current.style.display = "none";
      }}
    >
      <div ref={wrapRef} className="chart-plot" />
      <div ref={tooltipRef} className="chart-tip" style={{ display: "none" }} />
    </div>
  );
}
