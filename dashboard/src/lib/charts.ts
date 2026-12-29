import { compact, nf, sci } from "@/lib/format";
import type { Metric } from "@/lib/metrics";

export type SeriesDef = {
  label: string;
  color: string;
  get: (m: Metric) => number | null | undefined;
  fmt: (v: number) => string;
  points?: boolean;
};

export type ChartDef = {
  id: string;
  title: string;
  series: SeriesDef[];
};

export const CHART_DEFS: ChartDef[] = [
  {
    id: "loss",
    title: "loss · train / val",
    series: [
      {
        label: "train",
        color: "#22c55e",
        get: (m) => m.train_loss,
        fmt: (v) => v.toFixed(3),
      },
      {
        label: "val",
        color: "#3b9eff",
        get: (m) => m.val_loss,
        fmt: (v) => v.toFixed(3),
        points: true,
      },
      {
        label: "chat",
        color: "#a78bfa",
        get: (m) => m.val_loss_chat,
        fmt: (v) => v.toFixed(3),
        points: true,
      },
      {
        label: "prose",
        color: "#f59e0b",
        get: (m) => m.val_loss_prose,
        fmt: (v) => v.toFixed(3),
        points: true,
      },
    ],
  },
  {
    id: "lr",
    title: "learning_rate",
    series: [{ label: "lr", color: "#22c55e", get: (m) => m.lr, fmt: sci }],
  },
  {
    id: "grad_norm",
    title: "grad_norm",
    series: [
      {
        label: "grad_norm",
        color: "#22c55e",
        get: (m) => m.grad_norm,
        fmt: (v) => v.toFixed(3),
      },
    ],
  },
  {
    id: "tokens_per_sec",
    title: "tokens_per_sec",
    series: [
      {
        label: "tok/s",
        color: "#22c55e",
        get: (m) => m.tokens_per_sec,
        fmt: (v) => compact(v),
      },
    ],
  },
  {
    id: "gpu_mem_gb",
    title: "gpu_mem_gb",
    series: [
      {
        label: "gpu_mem",
        color: "#22c55e",
        get: (m) => m.gpu_mem_gb,
        fmt: (v) => v.toFixed(2),
      },
    ],
  },
  {
    id: "step_time",
    title: "step_time_s",
    series: [
      {
        label: "step_time",
        color: "#22c55e",
        get: (m) => m.step_time,
        fmt: (v) => v.toFixed(2),
      },
    ],
  },
  {
    id: "avg_repetition",
    title: "avg_repetition",
    series: [
      {
        label: "avg_repetition",
        color: "#d4d4d8",
        get: (m) => m.avg_repetition,
        fmt: (v) => v.toFixed(3),
        points: true,
      },
    ],
  },
];

const GPU_COLORS = ["#22c55e", "#f4f4f5", "#86efac", "#a1a1aa"];

export function hasAnyValue(
  hist: Metric[],
  get: (m: Metric) => number | null | undefined
): boolean {
  for (let i = hist.length - 1; i >= 0; i--) {
    const v = get(hist[i]);
    if (v != null && !Number.isNaN(v)) return true;
  }
  return false;
}

export function chartDefsFor(hist: Metric[]): ChartDef[] {
  let maxGpus = 1;
  for (let i = hist.length - 1; i >= Math.max(0, hist.length - 50); i--) {
    const all = hist[i]?.gpu_mem_gb_all;
    if (Array.isArray(all) && all.length > maxGpus) maxGpus = all.length;
  }
  return CHART_DEFS.map((def) => {
    if (def.id === "gpu_mem_gb" && maxGpus > 1) {
      return {
        ...def,
        title: `gpu_mem_gb (${maxGpus}x)`,
        series: Array.from({ length: maxGpus }, (_, gi) => ({
          label: `gpu${gi}`,
          color: GPU_COLORS[gi % GPU_COLORS.length],
          get: (m: Metric) => {
            const all = m.gpu_mem_gb_all;
            if (Array.isArray(all) && gi < all.length) return Number(all[gi]);
            return gi === 0 ? m.gpu_mem_gb : null;
          },
          fmt: (v: number) => v.toFixed(2),
        })),
      };
    }
    if (def.id === "loss") {
      const visible = def.series.filter(
        (s) =>
          s.label === "train" ||
          s.label === "val" ||
          hasAnyValue(hist, s.get)
      );
      return { ...def, series: visible };
    }
    return def;
  }).filter(
    (def) =>
      def.id !== "avg_repetition" || hasAnyValue(hist, def.series[0].get)
  );
}

export function formatGpuMemCell(m: Metric): string {
  const all = m.gpu_mem_gb_all;
  if (Array.isArray(all) && all.length > 1) {
    return all.map((v) => Number(v).toFixed(2)).join(" / ");
  }
  return nf(m.gpu_mem_gb, 2);
}

export function statusClassOf(
  status: string,
  hasData: boolean,
  error: string | null
): string {
  if (status === "training" || status === "data_ready" || status === "preparing") return "running";
  if (status === "done") return "done";
  if (status === "error" || (error && !hasData)) return "error";
  return "idle";
}
