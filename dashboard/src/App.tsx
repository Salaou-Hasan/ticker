import { createSignal, createEffect, onCleanup, onMount, For, Show, Index } from "solid-js";
import { fetchMetrics, type MetricsResponse, type Metric } from "./lib/api";
import Chart from "./components/Chart";

const DEFAULT_ENDPOINT: string =
  (import.meta.env.VITE_API_URL as string | undefined) || "http://localhost:8000/metrics";

type SeriesDef = {
  label: string;
  color: string;
  get: (m: Metric) => number | null;
  fmt: (v: number) => string;
  points?: boolean;
};

type ChartDef = {
  id: string;
  title: string;
  series: SeriesDef[];
};

const nf = (v: number | null | undefined, d = 3) =>
  v == null || Number.isNaN(v) ? "—" : v.toFixed(d);

const compact = (v: number | null | undefined) => {
  if (v == null || Number.isNaN(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
  return v.toFixed(0);
};

const sci = (v: number | null | undefined) =>
  v == null || Number.isNaN(v) ? "—" : v.toExponential(2);

const fmtEta = (seconds: number | null) => {
  if (seconds == null || !Number.isFinite(seconds)) return "—";
  if (seconds <= 0) return "0m";
  const total = Math.round(seconds / 60);
  const h = Math.floor(total / 60);
  const m = total % 60;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
};

const ppl = (loss: number | null | undefined) => {
  if (loss == null || Number.isNaN(loss) || loss > 20) return "—";
  const v = Math.exp(loss);
  return v >= 1000 ? compact(v) : v.toFixed(1);
};

const CHART_DEFS: ChartDef[] = [
  {
    id: "loss",
    title: "Loss",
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
        get: (m) => m.val_loss_chat ?? null,
        fmt: (v) => v.toFixed(3),
        points: true,
      },
      {
        label: "prose",
        color: "#f59e0b",
        get: (m) => m.val_loss_prose ?? null,
        fmt: (v) => v.toFixed(3),
        points: true,
      },
    ],
  },
  {
    id: "lr",
    title: "Learning rate",
    series: [
      { label: "lr", color: "#22c55e", get: (m) => m.lr, fmt: sci },
    ],
  },
  {
    id: "grad_norm",
    title: "Gradient norm",
    series: [
      {
        label: "norm",
        color: "#22c55e",
        get: (m) => m.grad_norm,
        fmt: (v) => v.toFixed(3),
      },
    ],
  },
  {
    id: "tokens_per_sec",
    title: "Throughput (tok/s)",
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
    title: "GPU memory (GB)",
    series: [
      {
        label: "mem",
        color: "#22c55e",
        get: (m) => m.gpu_mem_gb,
        fmt: (v) => v.toFixed(2),
      },
    ],
  },
  {
    id: "step_time",
    title: "Step time (s)",
    series: [
      {
        label: "time",
        color: "#22c55e",
        get: (m) => m.step_time,
        fmt: (v) => v.toFixed(2),
      },
    ],
  },
  {
    id: "avg_repetition",
    title: "Eval repetition",
    series: [
      {
        label: "rep",
        color: "#f59e0b",
        get: (m) => m.avg_repetition ?? null,
        fmt: (v) => v.toFixed(3),
        points: true,
      },
    ],
  },
];

const GPU_COLORS = ["#22c55e", "#3b9eff", "#a78bfa", "#f59e0b"];

function formatGpuMemCell(m: Metric): string {
  const all = m.gpu_mem_gb_all;
  if (Array.isArray(all) && all.length > 1) {
    return all.map((v) => Number(v).toFixed(2)).join(" / ");
  }
  return nf(m.gpu_mem_gb, 2);
}

function hasAnyValue(hist: Metric[], get: (m: Metric) => number | null): boolean {
  for (let i = hist.length - 1; i >= 0; i--) {
    const v = get(hist[i]);
    if (v != null && !Number.isNaN(v)) return true;
  }
  return false;
}

function chartDefsFor(hist: Metric[]): ChartDef[] {
  let maxGpus = 1;
  for (let i = hist.length - 1; i >= Math.max(0, hist.length - 50); i--) {
    const all = hist[i]?.gpu_mem_gb_all;
    if (Array.isArray(all) && all.length > maxGpus) maxGpus = all.length;
  }
  return CHART_DEFS.map((def) => {
    if (def.id === "gpu_mem_gb" && maxGpus > 1) {
      return {
        ...def,
        title: `GPU memory (${maxGpus}×, GB)`,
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
      // Hide optional domain val series when they have no data in this run.
      const visible = def.series.filter(
        (s) => s.label === "train" || s.label === "val" || hasAnyValue(hist, s.get)
      );
      return { ...def, series: visible };
    }
    return def;
  }).filter((def) => def.id !== "avg_repetition" || hasAnyValue(hist, def.series[0].get));
}

function lastAndDelta(arr: (number | null)[]) {
  let last: number | null = null;
  let prev: number | null = null;
  for (let i = arr.length - 1; i >= 0; i--) {
    const v = arr[i];
    if (v == null || Number.isNaN(v)) continue;
    if (last == null) last = v;
    else {
      prev = v;
      break;
    }
  }
  return { last, prev };
}

const savedDefault = localStorage.getItem("defaultEndpoint");
const initialEndpoint =
  savedDefault && savedDefault !== DEFAULT_ENDPOINT
    ? DEFAULT_ENDPOINT
    : localStorage.getItem("endpoint") || DEFAULT_ENDPOINT;
if (savedDefault !== DEFAULT_ENDPOINT) {
  localStorage.setItem("defaultEndpoint", DEFAULT_ENDPOINT);
  localStorage.setItem("endpoint", initialEndpoint);
}

export default function App() {
  const [endpoint, setEndpoint] = createSignal(initialEndpoint);
  const [input, setInput] = createSignal(endpoint());
  const [data, setData] = createSignal<MetricsResponse | null>(null);
  const [error, setError] = createSignal<string | null>(null);
  const [polling, setPolling] = createSignal(true);
  const [smoothing, setSmoothing] = createSignal(0);
  const [logScale, setLogScale] = createSignal(false);
  const [now, setNow] = createSignal(new Date());
  const [tab, setTab] = createSignal("overview");
  let fileInput: HTMLInputElement | undefined;

  let clockTimer: number | undefined;
  let inFlight: AbortController | undefined;
  let lastStep = 0;
  let activeEndpoint = "";

  async function load() {
    const base = endpoint().trim();
    if (!base) return;
    if (inFlight) return;
    if (base !== activeEndpoint) {
      activeEndpoint = base;
      lastStep = 0;
    }
    let url = base;
    if (lastStep > 0) {
      url += (url.includes("?") ? "&" : "?") + "since=" + lastStep;
    }
    const ctrl = new AbortController();
    inFlight = ctrl;
    const timeout = window.setTimeout(() => ctrl.abort(), 8000);
    const prev = data();
    try {
      const d = await fetchMetrics(url, ctrl.signal);
      if (inFlight === ctrl) {
        if (d.partial) {
          if (lastStep > 0 && (d.latest?.step ?? 0) < lastStep) {
            // Run changed or metrics went backwards: reload the full history.
            lastStep = 0;
            inFlight = undefined;
            window.setTimeout(load, 30);
            return;
          }
          const merged = prev ? prev.history.slice() : [];
          for (const m of d.history ?? []) {
            const tail = merged[merged.length - 1];
            if (tail && tail.step === m.step) merged[merged.length - 1] = m;
            else if (!tail || m.step > tail.step) merged.push(m);
          }
          setData({ ...d, history: merged, partial: undefined });
        } else {
          setData(d);
        }
        const latestStep = d.latest?.step ?? d.step;
        if (typeof latestStep === "number") lastStep = latestStep;
        setError(null);
      }
    } catch (e: any) {
      if (inFlight === ctrl) {
        const msg = e?.name === "AbortError" ? "timeout" : (e?.message ?? "fetch failed");
        setError(msg);
      }
    } finally {
      window.clearTimeout(timeout);
      if (inFlight === ctrl) inFlight = undefined;
    }
  }

  function connect() {
    const v = input().trim();
    const ctrl = inFlight;
    inFlight = undefined;
    ctrl?.abort();
    lastStep = 0;
    activeEndpoint = "";
    setEndpoint(v);
    localStorage.setItem("endpoint", v);
    localStorage.setItem("defaultEndpoint", DEFAULT_ENDPOINT);
    setPolling(true);
    load();
  }

  async function loadFile(e: Event) {
    const target = e.currentTarget as HTMLInputElement;
    const file = target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const d = JSON.parse(text) as MetricsResponse;
      lastStep = d.latest?.step ?? d.step ?? 0;
      setData(d);
      setError(null);
    } catch (err: any) {
      setError(err?.message ?? "invalid file");
    }
  }

  createEffect(() => {
    if (!polling()) return;
    endpoint();
    let timer: number | undefined;

    const arm = () => {
      if (timer) window.clearInterval(timer);
      timer = undefined;
      if (!document.hidden) {
        timer = window.setInterval(() => {
          if (!document.hidden) load();
        }, 1000);
      }
    };

    const onVisibility = () => {
      arm();
      if (!document.hidden) load();
    };

    load();
    arm();
    document.addEventListener("visibilitychange", onVisibility);
    onCleanup(() => {
      if (timer) window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
      const ctrl = inFlight;
      inFlight = undefined;
      ctrl?.abort();
    });
  });

  onMount(() => {
    clockTimer = window.setInterval(() => setNow(new Date()), 1000);
    onCleanup(() => {
      if (clockTimer) window.clearInterval(clockTimer);
    });
  });

  const history = () => data()?.history ?? [];
  const latest = () => data()?.latest ?? null;
  const chartDefs = () => chartDefsFor(history());
  const gpuAll = () => {
    const all = latest()?.gpu_mem_gb_all;
    return Array.isArray(all) && all.length ? all.map((v) => Number(v)) : null;
  };
  const gpuMemValue = () => {
    const all = gpuAll();
    if (all && all.length > 1) {
      return all.map((v) => v.toFixed(2)).join(" / ");
    }
    return nf(latest()?.gpu_mem_gb, 2);
  };
  const gpuMemLabel = () => {
    const all = gpuAll();
    if (all && all.length > 1) return `gpu mem (${all.length}x)`;
    return "gpu mem";
  };
  const gpuMemSub = () => {
    const all = gpuAll();
    if (all && all.length > 1) {
      return "total " + all.reduce((acc, v) => acc + v, 0).toFixed(2) + " GB";
    }
    const gpuLabel = data()?.gpu ?? "";
    if (/x\s*[2-9]/i.test(gpuLabel)) {
      return "1 GPU reported";
    }
    return "GB allocated";
  };
  const gpuMemTooltip = () => {
    const all = gpuAll();
    if (all && all.length) {
      const total = all.reduce((acc, v) => acc + v, 0);
      return [
        ...all.map((v, i) => `GPU ${i}: ${v.toFixed(2)} GB`),
        all.length > 1 ? `Total: ${total.toFixed(2)} GB` : "",
      ]
        .filter(Boolean)
        .join("\n");
    }
    return "GPU memory allocated";
  };

  const modelName = () => data()?.model || "Ticker";
  const tokensSeen = () => latest()?.tokens_seen ?? data()?.tokens_seen ?? null;
  const tokensTotal = () => data()?.tokens_total ?? null;
  const tokensRemaining = () => {
    const r = latest()?.tokens_remaining ?? data()?.tokens_remaining;
    if (r != null) return r;
    const s = tokensSeen();
    const t = tokensTotal();
    return s != null && t != null ? Math.max(0, t - s) : null;
  };
  const tokensPctNum = () => {
    const s = tokensSeen();
    const t = tokensTotal();
    if (s == null || !t) return null;
    return Math.max(0, Math.min(100, (s / t) * 100));
  };
  const tokensPct = () => {
    const p = tokensPctNum();
    return p == null ? null : p.toFixed(1) + "%";
  };
  const eta = () => {
    const r = tokensRemaining();
    if (r == null) return null;
    const recent = history().slice(-50).map((m) => m.tokens_per_sec).filter((v) => v != null && v > 0);
    const avg = recent.length
      ? recent.reduce((acc, v) => acc + v, 0) / recent.length
      : latest()?.tokens_per_sec;
    if (!avg || avg <= 0) return null;
    return r / avg;
  };
  const steps = () => history().map((m) => m.step);
  const status = () => data()?.status ?? (error() ? "error" : "idle");

  const statusClass = () => {
    const s = status();
    if (s === "training" || s === "data_ready") return "running";
    if (s === "done") return "done";
    if (s === "error" || (error() && !data())) return "error";
    return "idle";
  };

  const utc = () => now().toISOString().slice(11, 19) + " UTC";

  function go(id: string) {
    setTab(id);
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  return (
    <div class="app">
      <header class="topbar">
        <div class="topbar-inner">
          <div class="brand" onClick={() => go("overview")}>
            <span class={`status-dot ${statusClass()}`} />
            <span>{modelName()}</span>
          </div>

          <nav class="nav">
            <a classList={{ active: tab() === "overview" }} onClick={() => go("overview")}>Overview</a>
            <a classList={{ active: tab() === "charts" }} onClick={() => go("charts")}>Metrics</a>
            <Show when={data()?.samples && data()!.samples!.length > 0}>
              <a classList={{ active: tab() === "samples" }} onClick={() => go("samples")}>Samples</a>
            </Show>
            <a classList={{ active: tab() === "steps" }} onClick={() => go("steps")}>Steps</a>
            <a classList={{ active: tab() === "data" }} onClick={() => go("data")}>Data</a>
          </nav>

          <div class="topmeta">
            <div class="meta">
              <span class="k">status</span>
              <span class="v">
                <span class={`inline-dot ${statusClass()}`} />
                {status()}
              </span>
            </div>
            <div class="meta">
              <span class="k">step</span>
              <span class="v">
                {latest()?.step ?? data()?.step ?? "—"} / {data()?.total_steps ?? "—"}
              </span>
            </div>
            <div class="meta">
              <span class="k">best val</span>
              <span class="v">{nf(data()?.best_val, 3)}</span>
            </div>
            <div class="meta">
              <span class="k">utc</span>
              <span class="v">{utc()}</span>
            </div>
          </div>
        </div>
      </header>

      <main class="main">
        <div id="overview" class="anchor" />

        <Show when={error() && data()}>
          <div class="warn-bar">
            <span class="warn-dot" />
            Can't reach the metrics endpoint ({error()}). Showing the last data. Retrying every second.
          </div>
        </Show>

        <Show when={data()} fallback={
          <div class="empty-card">
            <div class="empty-title">waiting for metrics</div>
            <div class="empty-sub">
              Connect to the metrics endpoint or load a metrics.json file below.
              <br />
              Local: python serve_api.py → http://localhost:8000/metrics
            </div>
          </div>
        }>
          <div class="run-card">
            <div class="run-top">
              <span class={`status-dot ${statusClass()}`} />
              <div class="run-id">
                <div class="run-name">
                  {modelName()}
                  <Show when={data()?.stage}>
                    <span class="stage-badge">{data()!.stage}</span>
                  </Show>
                </div>
                <div class="run-chips">
                  <span class="chip">{status()}</span>
                  <Show when={data()?.gpu}>
                    <span class="chip">{data()!.gpu}</span>
                  </Show>
                  <Show when={data()?.n_tokens}>
                    <span class="chip">{compact(data()!.n_tokens!)} dataset tokens</span>
                  </Show>
                  <Show when={data()?.git_sha}>
                    <span class="chip chip-mono">{data()!.git_sha}</span>
                  </Show>
                  <Show when={data()?.dataset_fingerprint}>
                    <span class="chip chip-mono">cache {data()!.dataset_fingerprint!.slice(0, 8)}</span>
                  </Show>
                </div>
              </div>
              <div class="run-step">
                <span class="lbl">step</span>
                <span class="n">{latest()?.step ?? data()?.step ?? 0}</span>
                <span class="of">/ {data()?.total_steps ?? "—"}</span>
              </div>
            </div>

            <Show when={tokensPctNum() != null}>
              <div class="run-progress" title={`${tokensPct()} of run tokens learned`}>
                <div class="run-progress-fill" style={{ width: `${tokensPctNum() ?? 0}%` }} />
              </div>
            </Show>

            <div class="run-stats">
              <div class="cell">
                <div class="k">train loss</div>
                <div class="v">{nf(latest()?.train_loss, 3)}</div>
                <div class="s">latest</div>
              </div>
              <div class="cell">
                <div class="k">val loss</div>
                <div class="v">{nf(latest()?.val_loss, 3)}</div>
                <div class="s">latest</div>
              </div>
              <div class="cell">
                <div class="k">best val</div>
                <div class="v">{nf(data()?.best_val, 3)}</div>
                <div class="s">best checkpoint</div>
              </div>
              <div class="cell">
                <div class="k">best ppl</div>
                <div class="v">{ppl(data()?.best_val)}</div>
                <div class="s">perplexity</div>
              </div>
              <div class="cell">
                <div class="k">learning rate</div>
                <div class="v">{sci(latest()?.lr)}</div>
                <div class="s">current</div>
              </div>
              <div class="cell">
                <div class="k">grad norm</div>
                <div class="v">{nf(latest()?.grad_norm, 3)}</div>
                <div class="s">{data()?.grad_clip != null ? `clipped @ ${data()!.grad_clip}` : "global L2 norm"}</div>
              </div>
              <div class="cell">
                <div class="k">throughput</div>
                <div class="v">{compact(latest()?.tokens_per_sec)}</div>
                <div class="s">tokens / sec</div>
              </div>
              <div class="cell">
                <div class="k">tokens learned</div>
                <div class="v">{compact(tokensSeen())}</div>
                <div class="s">{tokensPct() ? tokensPct() + " of run" : "seen so far"}</div>
              </div>
              <div class="cell">
                <div class="k">tokens remaining</div>
                <div class="v">{compact(tokensRemaining())}</div>
                <div class="s">{tokensTotal() != null ? "of " + compact(tokensTotal()) + " planned" : "to end of run"}</div>
              </div>
              <div class="cell">
                <div class="k">time left</div>
                <div class="v">{status() === "done" ? "done" : fmtEta(eta())}</div>
                <div class="s">at current speed</div>
              </div>
              <div class="cell" title={gpuMemTooltip()}>
                <div class="k">{gpuMemLabel()}</div>
                <div class="v">{gpuMemValue()}</div>
                <div class="s">{gpuMemSub()}</div>
              </div>
              <div class="cell">
                <div class="k">params</div>
                <div class="v">
                  {data()?.n_params ? (data()!.n_params! / 1e6).toFixed(1) + "M" : "—"}
                </div>
                <div class="s">model size</div>
              </div>
            </div>
          </div>

          <div id="charts" class="anchor" />
          <div class="section-head">
            <h2>Metrics</h2>
            <span class="sub">Hover or tap any chart for exact step values</span>
          </div>

          <div class="controls">
            <div class="seg">
              <button classList={{ active: !logScale() }} onClick={() => setLogScale(false)}>linear</button>
              <button classList={{ active: logScale() }} onClick={() => setLogScale(true)}>log</button>
            </div>
            <label class="slider">
              <span class="sl-label">smoothing</span>
              <input
                type="range"
                min="0"
                max="0.95"
                step="0.05"
                value={smoothing()}
                onInput={(e) => setSmoothing(Number(e.currentTarget.value))}
              />
              <span class="sl-val">
                {smoothing() > 0 ? Math.round((smoothing() / 0.95) * 100) + "%" : "off"}
              </span>
            </label>
            <span class="steps-note">showing {history().length} steps</span>
          </div>

          <div class="charts-grid">
            <For each={chartDefs()}>
              {(def, idx) => (
                <div
                  class="chart-card"
                  classList={{
                    "chart-card--wide": chartDefs().length % 3 === 1 && idx() === chartDefs().length - 1,
                  }}
                >
                  <div class="chart-head">
                    <div class="chart-title">{def.title}</div>
                    <div class="chart-legend">
                      <For each={def.series}>
                        {(s) => {
                          const vals = () => history().map((m) => s.get(m));
                          const ld = () => lastAndDelta(vals());
                          const diff = () => {
                            const { last, prev } = ld();
                            return last != null && prev != null ? last - prev : null;
                          };
                          return (
                            <div class="lg">
                              <span class="sw" style={{ background: s.color }} />
                              <span class="name">{s.label}</span>
                              <span class="val">{ld().last != null ? s.fmt(ld().last!) : "—"}</span>
                              <Show when={diff() != null}>
                                <span class="delta">
                                  {diff()! >= 0 ? "▲" : "▼"}
                                  {s.fmt(Math.abs(diff()!))}
                                </span>
                              </Show>
                            </div>
                          );
                        }}
                      </For>
                    </div>
                  </div>
                  <div class="chart-wrap">
                    <Chart
                      labels={steps()}
                      series={def.series.map((s) => ({
                        label: s.label,
                        data: history().map((m) => s.get(m)),
                        color: s.color,
                        points: s.points,
                      }))}
                      smoothing={smoothing()}
                      yLog={logScale()}
                    />
                  </div>
                </div>
              )}
            </For>
          </div>

          <Show when={data()?.samples && data()!.samples!.length > 0}>
            <div id="samples" class="anchor" />
            <div class="section-head">
              <h2>Eval samples</h2>
              <span class="sub">Latest fixed prompts · repetition ratio shown per reply</span>
            </div>
            <div class="samples-grid">
              <For each={data()!.samples!}>
                {(s) => (
                  <div class="sample-card">
                    <div class="sample-head">
                      <span class="sample-prompt">{s.prompt}</span>
                      <span class="sample-rep">rep {s.repetition.toFixed(2)}</span>
                    </div>
                    <div class="sample-reply">{s.response || "—"}</div>
                  </div>
                )}
              </For>
            </div>
          </Show>

          <div id="steps" class="anchor" />
          <div class="section-head">
            <h2>Recent steps</h2>
            <span class="sub">Last {Math.min(50, history().length)} of {history().length} recorded steps</span>
          </div>

          <div class="log-card">
            <div class="table-scroll">
              <table class="log-table">
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Train loss</th>
                    <th>Val loss</th>
                    <th>LR</th>
                    <th>Grad norm</th>
                    <th>Step time</th>
                    <th>Tokens / s</th>
                    <th>GPU mem (GB)</th>
                  </tr>
                </thead>
                <tbody>
                  <Index each={history().slice(-50).reverse()}>
                    {(m) => (
                      <tr>
                        <td>{m().step}</td>
                        <td>{nf(m().train_loss, 3)}</td>
                        <td>{nf(m().val_loss, 3)}</td>
                        <td>{sci(m().lr)}</td>
                        <td>{nf(m().grad_norm, 3)}</td>
                        <td>{nf(m().step_time, 2)}</td>
                        <td>{compact(m().tokens_per_sec)}</td>
                        <td>{formatGpuMemCell(m())}</td>
                      </tr>
                    )}
                  </Index>
                </tbody>
              </table>
            </div>
          </div>
        </Show>

        <div id="data" class="anchor" />
        <div class="section-head">
          <h2>Data source</h2>
          <span class="sub">Connect to a metrics endpoint or load a local metrics.json file</span>
        </div>
        <div class="source-card">
          <div class="source-row">
            <input
              type="text"
              placeholder="Metrics endpoint URL"
              value={input()}
              onInput={(e) => setInput(e.currentTarget.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") connect();
              }}
            />
            <div class="source-actions">
              <button onClick={connect}>{polling() ? "Reconnect" : "Connect"}</button>
              <input
                ref={fileInput}
                type="file"
                accept="application/json,.json"
                style={{ display: "none" }}
                onChange={loadFile}
              />
              <button onClick={() => fileInput?.click()}>Load file</button>
            </div>
          </div>
          <Show when={error()}>
            <div class="err">{error()}</div>
          </Show>
        </div>
      </main>

      <div class="footer-note">
        polling every 1s · new steps only · live from the training loop
      </div>
    </div>
  );
}
