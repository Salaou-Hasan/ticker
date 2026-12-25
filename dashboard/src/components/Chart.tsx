import { onMount, onCleanup, createEffect } from "solid-js";
import {
  Chart as ChartJS,
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  LogarithmicScale,
  CategoryScale,
  Tooltip,
} from "chart.js";

ChartJS.register(
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  LogarithmicScale,
  CategoryScale,
  Tooltip
);

export type Series = {
  label: string;
  data: (number | null)[];
  color: string;
  points?: boolean;
};

const MONO = 'ui-monospace, "JetBrains Mono", "SF Mono", Menlo, Consolas, monospace';

function smoothData(data: (number | null)[], s: number): (number | null)[] {
  if (!s || s <= 0) return data;
  const beta = Math.min(0.95, s * 0.9);
  const out: (number | null)[] = [];
  let ema: number | null = null;
  for (const v of data) {
    if (v == null || Number.isNaN(v)) {
      out.push(null);
      continue;
    }
    ema = ema == null ? v : beta * ema + (1 - beta) * v;
    out.push(ema);
  }
  return out;
}

function fmtTick(v: number): string {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toExponential(1);
}

function buildData(labels: number[], series: Series[], smoothing: number, maxPts: number, yLog: boolean) {
  const n = labels.length;
  const smoothed = series.map((s) => smoothData(s.data, smoothing));
  const clean = (arr: (number | null)[]) =>
    arr.map((v) => (v == null || Number.isNaN(v) || (yLog && v <= 0) ? null : v));

  if (n <= maxPts) {
    return { labels: labels.map(String), data: smoothed.map(clean) };
  }

  // Keep the chart fast on phones: sample evenly, always keep the last step
  // and every marked point (val loss).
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
  return {
    labels: idx.map((i) => String(labels[i])),
    data: smoothed.map((arr) =>
      idx.map((i) => {
        const v = arr[i];
        return v == null || Number.isNaN(v) || (yLog && v <= 0) ? null : v;
      })
    ),
  };
}

export default function Chart(props: {
  labels: number[];
  series: Series[];
  smoothing?: number;
  yLog?: boolean;
}) {
  let canvas: HTMLCanvasElement | undefined;
  let chart: ChartJS | undefined;
  let lastLog = false;
  let hovering = false;
  let pendingUpdate = false;

  function applyData() {
    if (!chart) return;
    if (hovering) {
      pendingUpdate = true;
      return;
    }
    const maxPts = window.innerWidth <= 700 ? 160 : 700;
    const { labels, data } = buildData(props.labels, props.series, props.smoothing ?? 0, maxPts, !!props.yLog);
    chart.data.labels = labels;
    chart.data.datasets = props.series.map((s, i) => ({
      label: s.label,
      data: data[i],
      borderColor: s.color,
      backgroundColor: s.color,
      fill: false,
      tension: 0.2,
      borderWidth: 1.5,
      pointRadius: s.points ? 2.5 : 0,
      pointHoverRadius: 4,
      pointBackgroundColor: s.color,
      pointBorderColor: s.color,
      spanGaps: !!s.points,
    })) as any;
    chart.update("none");
  }

  function build() {
    if (!canvas) return;
    chart?.destroy();
    chart = new ChartJS(canvas, {
      type: "line",
      data: { labels: [], datasets: [] },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        onHover: () => {
          hovering = true;
        },
        onLeave: () => {
          hovering = false;
          if (pendingUpdate) {
            pendingUpdate = false;
            applyData();
          }
        },
        resizeDelay: 80,
        devicePixelRatio: Math.min(window.devicePixelRatio || 1, 2),
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "#151517",
            titleColor: "#ededef",
            bodyColor: "#a1a1aa",
            borderColor: "#2a2a2f",
            borderWidth: 1,
            padding: 10,
            cornerRadius: 8,
            usePointStyle: true,
            boxWidth: 8,
            boxHeight: 8,
            titleFont: { size: 11, family: MONO },
            bodyFont: { size: 11, family: MONO },
            callbacks: {
              title: (items: any) => `step ${items[0]?.label ?? ""}`,
              label: (ctx: any) => {
                const v = ctx.parsed?.y;
                return ` ${ctx.dataset.label}  ${v == null ? "—" : fmtTick(Number(v))}`;
              },
            },
          },
        },
        scales: {
          x: {
            grid: { display: false },
            border: { color: "#1e1e22" },
            ticks: {
              color: "#5a5a62",
              maxTicksLimit: 4,
              font: { size: 10, family: MONO },
              maxRotation: 0,
              autoSkip: true,
            },
          },
          y: {
            type: props.yLog ? "logarithmic" : "linear",
            grid: { color: "#17171a", drawTicks: false },
            border: { display: false },
            ticks: {
              color: "#5a5a62",
              maxTicksLimit: 4,
              font: { size: 10, family: MONO },
              padding: 6,
              callback: (value: any) => fmtTick(Number(value)),
            },
          },
        },
      },
    });
    lastLog = !!props.yLog;
    applyData();
  }

  onMount(() => {
    build();
    const onResize = () => applyData();
    const onMove = () => {
      hovering = true;
    };
    const onLeave = () => {
      hovering = false;
      if (pendingUpdate) {
        pendingUpdate = false;
        applyData();
      }
    };
    window.addEventListener("resize", onResize);
    canvas?.addEventListener("mousemove", onMove);
    canvas?.addEventListener("mouseleave", onLeave);
    onCleanup(() => {
      window.removeEventListener("resize", onResize);
      canvas?.removeEventListener("mousemove", onMove);
      canvas?.removeEventListener("mouseleave", onLeave);
    });
  });

  createEffect(() => {
    const log = !!props.yLog;
    // touch data deps so the effect re-runs on updates
    void props.labels;
    void props.series;
    void props.smoothing;
    if (!chart) return;
    if (log !== lastLog) {
      build();
      return;
    }
    applyData();
  });

  onCleanup(() => chart?.destroy());

  return <canvas ref={canvas} />;
}
