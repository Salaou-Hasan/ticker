import type { EChartsOption } from "echarts";
import type { BenchmarkDomain, BenchmarkQuestion, BenchmarkSummary } from "@/lib/metrics";

const MONO =
  'ui-monospace, "JetBrains Mono", "SF Mono", "Cascadia Code", Menlo, Consolas, monospace';
const SANS = 'Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';

export const BENCH_COLORS = {
  green: "#22c55e",
  greenDark: "#15803d",
  mint: "#86efac",
  white: "#f4f4f5",
  gray: "#a1a1aa",
  mid: "#71717a",
  dim: "#52525b",
  panel: "#101012",
  bg: "#0a0a0b",
  border: "#1e1e22",
  grid: "#17171a",
  muted: "#8b8b93",
};

const CLASS_COLORS: Record<string, string> = {
  correct: BENCH_COLORS.green,
  partial: BENCH_COLORS.white,
  incorrect: BENCH_COLORS.dim,
};

export const SHORT_DOMAIN: Record<string, string> = {
  general_knowledge: "General",
  mathematics: "Math",
  logical_reasoning: "Logic",
  reading_comprehension: "Reading",
  instruction_following: "Instruction",
  conversational_ability: "Conversation",
  coding_programming: "Coding",
  scientific_reasoning: "Science",
  summarization: "Summarization",
  uncertainty_hallucination: "Uncertainty",
};

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pct(v: number | null | undefined): string {
  return v == null ? "—" : `${(v * 100).toFixed(1)}%`;
}

function tipRows(rows: [string, string][]): string {
  return rows
    .map(
      ([k, v]) =>
        `<div class="chart-tip-row"><span class="chart-tip-name">${escapeHtml(k)}</span><span class="chart-tip-val">${escapeHtml(v)}</span></div>`
    )
    .join("");
}

const tooltipBase = {
  confine: true,
  transitionDuration: 0,
  backgroundColor: BENCH_COLORS.panel,
  borderColor: "#2a2a2f",
  borderWidth: 1,
  padding: [9, 11] as [number, number],
  textStyle: {
    color: "#ededef",
    fontFamily: MONO,
    fontSize: 11,
  },
  extraCssText: "border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,0.45);",
};

export function domainBarOption(summary: BenchmarkSummary): EChartsOption {
  const sorted = summary.domains
    .slice()
    .sort((a, b) => (a.accuracy ?? 0) - (b.accuracy ?? 0));
  return {
    animation: true,
    animationDuration: 750,
    animationEasing: "cubicOut",
    grid: { left: 104, right: 46, top: 8, bottom: 24 },
    tooltip: {
      ...tooltipBase,
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as { dataIndex?: number };
        const d = sorted[p.dataIndex ?? 0];
        if (!d) return "";
        return `<div class="chart-tip-title">${escapeHtml(d.name)}</div>${tipRows([
          ["accuracy", pct(d.accuracy)],
          ["mean score", pct(d.mean_score)],
          ["correct / partial / incorrect", `${d.correct} / ${d.partial} / ${d.incorrect}`],
          ["avg latency", `${d.avg_latency_s?.toFixed(2) ?? "—"} s`],
        ])}`;
      },
    },
    xAxis: {
      type: "value",
      min: 0,
      max: 100,
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: {
        color: BENCH_COLORS.dim,
        fontFamily: MONO,
        fontSize: 10,
        formatter: "{value}%",
      },
      splitLine: { lineStyle: { color: BENCH_COLORS.grid, width: 1 } },
    },
    yAxis: {
      type: "category",
      data: sorted.map((d) => SHORT_DOMAIN[d.id] ?? d.id),
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: BENCH_COLORS.muted, fontFamily: SANS, fontSize: 11 },
    },
    series: [
      {
        name: "accuracy",
        type: "bar",
        barWidth: 16,
        data: sorted.map((d) => Math.round((d.accuracy ?? 0) * 1000) / 10),
        showBackground: true,
        backgroundStyle: { color: "#151517", borderRadius: 6 },
        itemStyle: {
          borderRadius: [0, 6, 6, 0],
          color: {
            type: "linear",
            x: 0,
            y: 0,
            x2: 1,
            y2: 0,
            colorStops: [
              { offset: 0, color: "#15803d" },
              { offset: 1, color: "#34d399" },
            ],
          },
        },
        label: {
          show: true,
          position: "right",
          color: BENCH_COLORS.white,
          fontFamily: MONO,
          fontSize: 10,
          formatter: "{c}%",
        },
        emphasis: {
          itemStyle: { color: "#4ade80" },
        },
      },
    ],
  };
}

export function outcomeDonutOption(summary: BenchmarkSummary): EChartsOption {
  const o = summary.overall;
  const data = [
    { name: "correct", value: o.correct, itemStyle: { color: BENCH_COLORS.green } },
    { name: "partial", value: o.partial, itemStyle: { color: BENCH_COLORS.white } },
    { name: "incorrect", value: o.incorrect, itemStyle: { color: BENCH_COLORS.dim } },
  ];
  const counts: Record<string, number> = {
    correct: o.correct,
    partial: o.partial,
    incorrect: o.incorrect,
  };
  return {
    animation: true,
    animationDuration: 800,
    animationEasing: "cubicOut",
    title: {
      text: o.mean_score == null ? "—" : `${Math.round(o.mean_score * 100)}%`,
      subtext: "mean score",
      left: "center",
      top: "35%",
      textStyle: {
        color: "#ededef",
        fontSize: 26,
        fontWeight: 500,
        fontFamily: MONO,
      },
      subtextStyle: {
        color: BENCH_COLORS.muted,
        fontSize: 11,
        fontFamily: SANS,
      },
    },
    tooltip: {
      ...tooltipBase,
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as { name?: string; value?: number; percent?: number; color?: string };
        return `<div class="chart-tip-row"><span class="chart-tip-sw" style="background:${escapeHtml(p.color ?? BENCH_COLORS.green)}"></span><span class="chart-tip-name">${escapeHtml(p.name ?? "")}</span><span class="chart-tip-val">${p.value ?? 0} (${Number(p.percent ?? 0).toFixed(1)}%)</span></div>`;
      },
    },
    legend: {
      bottom: 2,
      icon: "circle",
      itemWidth: 8,
      itemHeight: 8,
      itemGap: 14,
      textStyle: { color: BENCH_COLORS.muted, fontFamily: MONO, fontSize: 10.5 },
      formatter: (name: string) => `${name} ${counts[name] ?? 0}`,
    },
    series: [
      {
        name: "outcomes",
        type: "pie",
        radius: ["58%", "78%"],
        center: ["50%", "45%"],
        avoidLabelOverlap: true,
        data,
        itemStyle: {
          borderColor: BENCH_COLORS.panel,
          borderWidth: 3,
          borderRadius: 4,
        },
        label: { show: false },
        labelLine: { show: false },
        emphasis: {
          scale: true,
          scaleSize: 5,
        },
      },
    ],
  };
}

export function difficultyOption(summary: BenchmarkSummary): EChartsOption {
  const rows = summary.difficulty;
  const categories = rows.map((r) => r.difficulty);
  return {
    animation: true,
    animationDuration: 700,
    animationEasing: "cubicOut",
    grid: { left: 32, right: 12, top: 28, bottom: 24 },
    legend: {
      top: 0,
      right: 0,
      icon: "roundRect",
      itemWidth: 9,
      itemHeight: 9,
      itemGap: 12,
      textStyle: { color: BENCH_COLORS.muted, fontFamily: MONO, fontSize: 10 },
    },
    tooltip: {
      ...tooltipBase,
      trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: "rgba(255,255,255,0.04)" } },
      formatter: (params: unknown) => {
        const list = Array.isArray(params) ? params : [params];
        const idx = (list[0] as { dataIndex?: number })?.dataIndex ?? 0;
        const d = rows[idx];
        if (!d) return "";
        const rowsHtml = list
          .map((raw) => {
            const p = raw as { seriesName?: string; value?: number; color?: string };
            return `<div class="chart-tip-row"><span class="chart-tip-sw" style="background:${escapeHtml(p.color ?? BENCH_COLORS.green)}"></span><span class="chart-tip-name">${escapeHtml(p.seriesName ?? "")}</span><span class="chart-tip-val">${p.value ?? 0}</span></div>`;
          })
          .join("");
        return `<div class="chart-tip-title">${escapeHtml(d.difficulty)} · accuracy ${pct(d.accuracy)}</div>${rowsHtml}<div class="chart-tip-row"><span class="chart-tip-name">mean score</span><span class="chart-tip-val">${pct(d.mean_score)}</span></div>`;
      },
    },
    xAxis: {
      type: "category",
      data: categories,
      axisLine: { lineStyle: { color: BENCH_COLORS.border } },
      axisTick: { show: false },
      axisLabel: { color: BENCH_COLORS.muted, fontFamily: SANS, fontSize: 11 },
    },
    yAxis: {
      type: "value",
      minInterval: 1,
      axisLabel: { color: BENCH_COLORS.dim, fontFamily: MONO, fontSize: 10 },
      splitLine: { lineStyle: { color: BENCH_COLORS.grid } },
    },
    series: [
      {
        name: "correct",
        type: "bar",
        stack: "outcomes",
        barWidth: 30,
        data: rows.map((r) => r.correct),
        itemStyle: { color: BENCH_COLORS.green, borderRadius: [4, 4, 0, 0] },
      },
      {
        name: "partial",
        type: "bar",
        stack: "outcomes",
        barWidth: 30,
        data: rows.map((r) => r.partial),
        itemStyle: { color: BENCH_COLORS.white },
      },
      {
        name: "incorrect",
        type: "bar",
        stack: "outcomes",
        barWidth: 30,
        data: rows.map((r) => r.incorrect),
        itemStyle: { color: BENCH_COLORS.dim, borderRadius: [0, 0, 4, 4] },
      },
    ],
  };
}

export function latencyOption(summary: BenchmarkSummary): EChartsOption {
  const questions: BenchmarkQuestion[] = summary.questions;
  const classes = ["correct", "partial", "incorrect"] as const;
  const series = classes.map((cls) => ({
    name: cls,
    type: "scatter" as const,
    symbolSize: 8,
    data: questions
      .filter((q) => q.classification === cls)
      .map((q) => ({
        value: [q.generated_tokens, q.latency_s],
        id: q.id,
        domainName: q.domain_name,
        difficulty: q.difficulty,
        score: q.score,
        tokS: q.tokens_per_sec,
        excerpt: q.question_excerpt,
      })),
    itemStyle: {
      color: CLASS_COLORS[cls],
      opacity: cls === "incorrect" ? 0.85 : 0.95,
      borderColor: cls === "incorrect" ? "#27272a" : BENCH_COLORS.bg,
      borderWidth: 1,
    },
    emphasis: {
      scale: 1.7,
      itemStyle: { borderColor: BENCH_COLORS.white, borderWidth: 1.5 },
    },
  }));
  return {
    animation: true,
    animationDuration: 750,
    animationEasing: "cubicOut",
    grid: { left: 42, right: 16, top: 30, bottom: 30 },
    legend: {
      top: 0,
      right: 0,
      icon: "circle",
      itemWidth: 8,
      itemHeight: 8,
      itemGap: 12,
      textStyle: { color: BENCH_COLORS.muted, fontFamily: MONO, fontSize: 10 },
    },
    tooltip: {
      ...tooltipBase,
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as {
          data?: {
            id?: string;
            domainName?: string;
            difficulty?: string;
            score?: number;
            tokS?: number;
            excerpt?: string;
          };
          value?: number[];
          seriesName?: string;
        };
        const d = p.data ?? {};
        const v = p.value ?? [0, 0];
        return `<div class="chart-tip-title">${escapeHtml(d.id ?? "")} · ${escapeHtml(p.seriesName ?? "")}</div>${tipRows([
          ["domain", d.domainName ?? "—"],
          ["difficulty", d.difficulty ?? "—"],
          ["tokens / latency", `${v[0] ?? 0} / ${Number(v[1] ?? 0).toFixed(2)} s`],
          ["tokens/s", `${Number(d.tokS ?? 0).toFixed(1)}`],
          ["score", `${Math.round((d.score ?? 0) * 100)}%`],
        ])}<div class="chart-tip-excerpt">${escapeHtml(d.excerpt ?? "")}</div>`;
      },
    },
    xAxis: {
      type: "value",
      name: "tokens",
      nameLocation: "middle",
      nameGap: 20,
      nameTextStyle: { color: BENCH_COLORS.dim, fontFamily: MONO, fontSize: 10 },
      axisLine: { lineStyle: { color: BENCH_COLORS.border } },
      axisTick: { show: false },
      axisLabel: { color: BENCH_COLORS.dim, fontFamily: MONO, fontSize: 10 },
      splitLine: { lineStyle: { color: BENCH_COLORS.grid } },
    },
    yAxis: {
      type: "value",
      name: "latency s",
      nameLocation: "middle",
      nameGap: 30,
      nameTextStyle: { color: BENCH_COLORS.dim, fontFamily: MONO, fontSize: 10 },
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: BENCH_COLORS.dim, fontFamily: MONO, fontSize: 10 },
      splitLine: { lineStyle: { color: BENCH_COLORS.grid } },
    },
    series,
  };
}

export function heatmapOption(summary: BenchmarkSummary): EChartsOption {
  const domains = summary.domains;
  const byDomain = new Map<string, BenchmarkQuestion[]>();
  for (const d of domains) byDomain.set(d.id, []);
  for (const q of summary.questions) {
    const list = byDomain.get(q.domain);
    if (list) list.push(q);
  }
  const data: { value: [number, number, number]; q?: BenchmarkQuestion }[] = [];
  domains.forEach((d, row) => {
    const list = (byDomain.get(d.id) ?? []).slice(0, 10);
    list.forEach((q, col) => {
      data.push({ value: [col, row, q.score], q });
    });
  });
  return {
    animation: true,
    animationDuration: 700,
    animationDelay: (idx: number) => Math.min(idx * 5, 320),
    animationEasing: "cubicOut",
    grid: { left: 108, right: 14, top: 8, bottom: 22 },
    tooltip: {
      ...tooltipBase,
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as { data?: { value?: number[]; q?: BenchmarkQuestion } };
        const q = p.data?.q;
        if (!q) return "";
        const reasons = (q.failure_reasons ?? []).slice(0, 3);
        return `<div class="chart-tip-title">${escapeHtml(q.id)} · ${escapeHtml(q.domain_name)} · ${escapeHtml(q.difficulty)}</div>${tipRows([
          ["classification", q.classification],
          ["score", `${Math.round(q.score * 100)}%`],
          ["latency / tokens", `${q.latency_s.toFixed(2)} s / ${q.generated_tokens}`],
        ])}<div class="chart-tip-excerpt"><b>Q:</b> ${escapeHtml(q.question_excerpt)}</div><div class="chart-tip-excerpt"><b>A:</b> ${escapeHtml(q.response_excerpt || "(empty)")}</div>${reasons.length ? `<div class="chart-tip-excerpt dim">${escapeHtml(reasons.join("; "))}</div>` : ""}`;
      },
    },
    xAxis: {
      type: "category",
      data: Array.from({ length: 10 }, (_, i) => `Q${i + 1}`),
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: BENCH_COLORS.dim, fontFamily: MONO, fontSize: 10 },
      splitArea: { show: false },
    },
    yAxis: {
      type: "category",
      inverse: true,
      data: domains.map((d) => SHORT_DOMAIN[d.id] ?? d.id),
      axisLine: { show: false },
      axisTick: { show: false },
      axisLabel: { color: BENCH_COLORS.muted, fontFamily: SANS, fontSize: 11 },
    },
    visualMap: {
      show: false,
      min: 0,
      max: 1,
      inRange: {
        color: ["#141416", "#3f3f46", "#d4d4d8", "#22c55e"],
      },
    },
    series: [
      {
        name: "question scores",
        type: "heatmap",
        data,
        label: { show: false },
        itemStyle: {
          borderColor: BENCH_COLORS.bg,
          borderWidth: 2,
          borderRadius: 4,
        },
        emphasis: {
          itemStyle: {
            borderColor: BENCH_COLORS.white,
            borderWidth: 1,
            shadowBlur: 14,
            shadowColor: "rgba(34,197,94,0.45)",
          },
        },
      },
    ],
  };
}

export { SHORT_DOMAIN as BENCH_SHORT_DOMAIN, CLASS_COLORS as BENCH_CLASS_COLORS };

export function domainColor(domain: BenchmarkDomain): string {
  if (domain.accuracy == null) return BENCH_COLORS.dim;
  if (domain.accuracy >= 0.75) return BENCH_COLORS.green;
  if (domain.accuracy >= 0.4) return BENCH_COLORS.white;
  return BENCH_COLORS.gray;
}
