"use client";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { API_URL, fetchMetrics, type Metric, type MetricsResponse } from "@/lib/metrics";
import { compact, formatDuration, lastAndDelta, nf, sci } from "@/lib/format";
import UPlotChart, { type ChartSeries } from "@/components/UPlotChart";

type SeriesDef = {
  label: string;
  color: string;
  get: (m: Metric) => number | null | undefined;
  fmt: (v: number) => string;
  points?: boolean;
};

type ChartDef = {
  id: string;
  title: string;
  series: SeriesDef[];
};

const CHART_DEFS: ChartDef[] = [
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
        color: "#f59e0b",
        get: (m) => m.avg_repetition,
        fmt: (v) => v.toFixed(3),
        points: true,
      },
    ],
  },
];

const GPU_COLORS = ["#22c55e", "#3b9eff", "#a78bfa", "#f59e0b"];

function hasAnyValue(hist: Metric[], get: (m: Metric) => number | null | undefined): boolean {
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

function formatGpuMemCell(m: Metric): string {
  const all = m.gpu_mem_gb_all;
  if (Array.isArray(all) && all.length > 1) {
    return all.map((v) => Number(v).toFixed(2)).join(" / ");
  }
  return nf(m.gpu_mem_gb, 2);
}

function statusClassOf(status: string, hasData: boolean, error: string | null): string {
  if (status === "training" || status === "data_ready") return "running";
  if (status === "done") return "done";
  if (status === "error" || (error && !hasData)) return "error";
  return "idle";
}

function errText(e: unknown, fallback: string): string {
  if (e instanceof Error) {
    return e.name === "AbortError" ? "timeout" : e.message || fallback;
  }
  return fallback;
}

export default function Dashboard() {
  const [data, setData] = useState<MetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [smoothing, setSmoothing] = useState(0);
  const [logScale, setLogScale] = useState(false);
  const [tab, setTab] = useState("overview");
  const [utc, setUtc] = useState("");
  const [installPrompt, setInstallPrompt] = useState<any>(null);
  const [isStandalone, setIsStandalone] = useState(false);
  const [isMobile, setIsMobile] = useState(false);

  const inFlightRef = useRef<AbortController | null>(null);
  const lastStepRef = useRef(0);
  const loadRef = useRef<() => Promise<void>>(async () => {});

  const load = useCallback(async () => {
    if (inFlightRef.current) return;
    let url = API_URL;
    if (lastStepRef.current > 0) {
      url += "?since=" + lastStepRef.current;
    }
    const ctrl = new AbortController();
    inFlightRef.current = ctrl;
    const timeout = window.setTimeout(() => ctrl.abort(), 8000);
    try {
      const d = await fetchMetrics(url, ctrl.signal);
      if (inFlightRef.current !== ctrl) return;
      if (d.partial) {
        if (lastStepRef.current > 0 && (d.latest?.step ?? 0) < lastStepRef.current) {
          // Run changed or metrics went backwards: reload the full history.
          lastStepRef.current = 0;
          inFlightRef.current = null;
          window.setTimeout(() => {
            void loadRef.current();
          }, 30);
          return;
        }
        setData((prev) => {
          const merged = prev ? prev.history.slice() : [];
          for (const m of d.history ?? []) {
            const tail = merged[merged.length - 1];
            if (tail && tail.step === m.step) merged[merged.length - 1] = m;
            else if (!tail || m.step > tail.step) merged.push(m);
          }
          return { ...d, history: merged, partial: undefined };
        });
      } else {
        setData({ ...d, history: d.history ?? [] });
      }
      const latestStep = d.latest?.step ?? d.step;
      if (typeof latestStep === "number") lastStepRef.current = latestStep;
      setError(null);
    } catch (e: unknown) {
      if (inFlightRef.current === ctrl) {
        setError(errText(e, "fetch failed"));
      }
    } finally {
      window.clearTimeout(timeout);
      if (inFlightRef.current === ctrl) inFlightRef.current = null;
    }
  }, []);

  useEffect(() => {
    loadRef.current = load;
  }, [load]);

  // Poll once per second, pausing while the tab is hidden.
  useEffect(() => {
    let timer: number | undefined;

    const arm = () => {
      if (timer) window.clearInterval(timer);
      timer = undefined;
      if (!document.hidden) {
        timer = window.setInterval(() => {
          if (!document.hidden) void load();
        }, 1000);
      }
    };

    const onVisibility = () => {
      arm();
      if (!document.hidden) void load();
    };

    void load();
    arm();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      if (timer) window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
      const ctrl = inFlightRef.current;
      inFlightRef.current = null;
      ctrl?.abort();
    };
  }, [load]);

  useEffect(() => {
    const tick = () => setUtc(new Date().toISOString().slice(11, 19) + " UTC");
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const mobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || window.matchMedia("(max-width: 700px)").matches;
    setIsMobile(mobile);
    const standalone = window.matchMedia("(display-mode: standalone)").matches || (navigator as any).standalone === true;
    setIsStandalone(standalone);

    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }

    const onBeforeInstall = (e: Event) => {
      e.preventDefault();
      setInstallPrompt(e as any);
    };
    const onInstalled = () => {
      setInstallPrompt(null);
      setIsStandalone(true);
    };
    window.addEventListener("beforeinstallprompt", onBeforeInstall);
    window.addEventListener("appinstalled", onInstalled);
    return () => {
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
      window.removeEventListener("appinstalled", onInstalled);
    };
  }, []);

  const history = useMemo(() => data?.history ?? [], [data]);
  const latest = data?.latest ?? null;
  const chartDefs = useMemo(() => chartDefsFor(history), [history]);
  const steps = useMemo(() => history.map((m) => m.step), [history]);

  const samples = data?.samples ?? [];
  const modelName = data?.model || "Ticker";
  const status = data?.status ?? (error ? "error" : "idle");
  const statusClass = statusClassOf(status, Boolean(data), error);
  const latestStep = latest?.step ?? data?.step ?? null;

  const tokensSeen = latest?.tokens_seen ?? data?.tokens_seen ?? null;
  const tokensTotal = data?.tokens_total ?? null;
  const tokensRemaining =
    latest?.tokens_remaining ??
    data?.tokens_remaining ??
    (tokensSeen != null && tokensTotal != null
      ? Math.max(0, tokensTotal - tokensSeen)
      : null);
  const tokensPctNum =
    tokensSeen != null && tokensTotal
      ? Math.max(0, Math.min(100, (tokensSeen / tokensTotal) * 100))
      : null;
  const tokensPct = tokensPctNum != null ? tokensPctNum.toFixed(1) + "%" : null;

  // ETA: remaining steps x average observed step time.
  const totalSteps = data?.total_steps ?? null;
  const currentStep = latestStep ?? data?.step ?? null;
  const remainingSteps =
    totalSteps != null && currentStep != null
      ? Math.max(0, totalSteps - currentStep)
      : null;
  const recentStepTimes = history
    .slice(-5)
    .map((m) => m.step_time)
    .filter((v) => typeof v === "number" && v > 0);
  const avgStepTime =
    recentStepTimes.length > 0
      ? recentStepTimes.reduce((a, b) => a + b, 0) / recentStepTimes.length
      : null;
  const etaSeconds =
    remainingSteps != null && avgStepTime != null
      ? remainingSteps * avgStepTime
      : null;
  const etaLabel =
    etaSeconds != null ? `≈ ${formatDuration(etaSeconds)}` : null;

  const gpuAll = Array.isArray(latest?.gpu_mem_gb_all) && latest!.gpu_mem_gb_all!.length
    ? latest!.gpu_mem_gb_all!.map((v) => Number(v))
    : null;
  const gpuMemValue = gpuAll && gpuAll.length > 1
    ? gpuAll.map((v) => v.toFixed(2)).join(" / ")
    : nf(latest?.gpu_mem_gb, 2);
  const gpuMemLabel = gpuAll && gpuAll.length > 1 ? `gpu mem (${gpuAll.length}x)` : "gpu mem";
  const gpuMemSub = gpuAll && gpuAll.length > 1
    ? "total " + gpuAll.reduce((acc, v) => acc + v, 0).toFixed(2) + " GB"
    : data?.gpu && /x\s*[2-9]/i.test(data.gpu)
      ? "1 GPU reported"
      : "GB allocated";
  const gpuMemTooltip = gpuAll && gpuAll.length
    ? [
        ...gpuAll.map((v, i) => `GPU ${i}: ${v.toFixed(2)} GB`),
        gpuAll.length > 1
          ? `Total: ${gpuAll.reduce((acc, v) => acc + v, 0).toFixed(2)} GB`
          : "",
      ]
        .filter(Boolean)
        .join("\n")
    : "GPU memory allocated";

  function go(id: string) {
    setTab(id);
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  const tabs = [
    { id: "overview", label: "overview" },
    { id: "metrics", label: "metrics" },
    { id: "steps", label: "steps" },
  ];

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand" onClick={() => go("overview")}>
            <span className={`status-dot ${statusClass}`} />
            <span>{modelName}</span>
          </div>

          <nav className="nav">
            {tabs.map((t) => (
              <a
                key={t.id}
                href={`#${t.id}`}
                className={tab === t.id ? "active" : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  go(t.id);
                }}
              >
                {t.label}
              </a>
            ))}
            {samples.length > 0 && (
              <a
                href="#samples"
                className={tab === "samples" ? "active" : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  go("samples");
                }}
              >
                samples
              </a>
            )}
          </nav>

          <div className="topmeta">
            <div className="meta">
              <span className="k">status</span>
              <span className="v">
                <span className={`inline-dot ${statusClass}`} />
                {status}
              </span>
            </div>
            <div className="meta">
              <span className="k">step</span>
              <span className="v">
                {latestStep ?? "—"} / {data?.total_steps ?? "—"}
              </span>
            </div>
            {etaLabel && (
              <div className="meta">
                <span className="k">eta</span>
                <span className="v">{etaLabel}</span>
              </div>
            )}
            <div className="meta">
              <span className="k">best val</span>
              <span className="v">{nf(data?.best_val, 3)}</span>
            </div>
            <div className="meta">
              <span className="k">utc</span>
              <span className="v">{utc}</span>
            </div>
          </div>
        </div>
      </header>

      <main className="main">
        <div id="overview" className="anchor" />

        {isMobile && !isStandalone && installPrompt && (
          <div className="install-bar">
            <div className="install-copy">
              <span className="install-title">Install Ticker</span>
              <span className="install-sub">Add to your home screen for a full app experience.</span>
            </div>
            <button
              type="button"
              className="install-btn"
              onClick={async () => {
                try {
                  installPrompt.prompt();
                  await installPrompt.userChoice;
                } catch {
                  // ignore
                } finally {
                  setInstallPrompt(null);
                }
              }}
            >
              Install
            </button>
          </div>
        )}

        {error && data && (
          <div className="warn-bar">
            <span className="warn-dot" />
            Can&apos;t reach the metrics endpoint ({error}). Showing the last data.
            Retrying every second.
          </div>
        )}

        {!data ? (
          <div className="empty-card">
            <div className="empty-title">waiting for metrics</div>
            <div className="empty-sub">
              The dashboard updates automatically once training is live.
              {error && <div className="err">{error}</div>}
            </div>
          </div>
        ) : (
          <>
            <div className="run-card">
              <div className="run-top">
                <span className={`status-dot ${statusClass}`} />
                <div className="run-id">
                  <div className="run-name">
                    {modelName}
                    {data.stage && <span className="stage-badge">{data.stage}</span>}
                  </div>
                  <div className="run-chips">
                    <span className="chip">{status}</span>
                    {data.gpu && <span className="chip">{data.gpu}</span>}
                    {data.git_sha && <span className="chip chip-mono">{data.git_sha}</span>}
                    {data.dataset_fingerprint && (
                      <span className="chip chip-mono">
                        cache {data.dataset_fingerprint.slice(0, 8)}
                      </span>
                    )}
                  </div>
                </div>
                <div className="run-step">
                  <span className="lbl">step</span>
                  <span className="n">{latestStep ?? 0}</span>
                  <span className="of">/ {data.total_steps ?? "—"}</span>
                </div>
              </div>

              {tokensPctNum != null && (
                <div
                  className="run-progress"
                  title={`${tokensPct} of run tokens learned`}
                >
                  <div
                    className="run-progress-fill"
                    style={{ width: `${tokensPctNum}%` }}
                  />
                </div>
              )}

              <div className="run-stats">
                <div className="cell">
                  <div className="k">train loss</div>
                  <div className="v">{nf(latest?.train_loss, 3)}</div>
                  <div className="s">latest</div>
                </div>
                <div className="cell">
                  <div className="k">val loss</div>
                  <div className="v">{nf(latest?.val_loss, 3)}</div>
                  <div className="s">latest</div>
                </div>
                <div className="cell">
                  <div className="k">best val</div>
                  <div className="v">{nf(data.best_val, 3)}</div>
                  <div className="s">best checkpoint</div>
                </div>
                <div className="cell">
                  <div className="k">learning rate</div>
                  <div className="v">{sci(latest?.lr)}</div>
                  <div className="s">current</div>
                </div>
                <div className="cell">
                  <div className="k">grad norm</div>
                  <div className="v">{nf(latest?.grad_norm, 3)}</div>
                  <div className="s">
                    {data.grad_clip != null
                      ? `clipped @ ${data.grad_clip}`
                      : "global L2 norm"}
                  </div>
                </div>
                <div className="cell">
                  <div className="k">throughput</div>
                  <div className="v">{compact(latest?.tokens_per_sec)}</div>
                  <div className="s">tokens / sec</div>
                </div>
                <div className="cell">
                  <div className="k">tokens learned</div>
                  <div className="v">{compact(tokensSeen)}</div>
                  <div className="s">
                    {tokensPct ? `${tokensPct} of run` : "seen so far"}
                  </div>
                </div>
                <div className="cell">
                  <div className="k">tokens remaining</div>
                  <div className="v">{compact(tokensRemaining)}</div>
                  <div className="s">
                    {tokensTotal != null
                      ? `of ${compact(tokensTotal)} planned`
                      : "to end of run"}
                  </div>
                </div>
                <div className="cell" title={gpuMemTooltip}>
                  <div className="k">{gpuMemLabel}</div>
                  <div className="v">{gpuMemValue}</div>
                  <div className="s">{gpuMemSub}</div>
                </div>
                <div className="cell">
                  <div className="k">params</div>
                  <div className="v">
                    {data.n_params ? (data.n_params / 1e6).toFixed(1) + "M" : "—"}
                  </div>
                  <div className="s">model size</div>
                </div>
              </div>
            </div>

            <div id="metrics" className="anchor" />
            <div className="section-head">
              <h2>Metrics</h2>
              <span className="sub">
                live values · hover a chart for the exact step
              </span>
            </div>

            <div className="controls">
              <div className="seg">
                <button
                  type="button"
                  className={!logScale ? "active" : undefined}
                  onClick={() => setLogScale(false)}
                >
                  linear
                </button>
                <button
                  type="button"
                  className={logScale ? "active" : undefined}
                  onClick={() => setLogScale(true)}
                >
                  log
                </button>
              </div>
              <label className="slider">
                <span className="sl-label">smoothing</span>
                <input
                  type="range"
                  min="0"
                  max="0.95"
                  step="0.05"
                  value={smoothing}
                  onChange={(e) => setSmoothing(Number(e.target.value))}
                />
                <span className="sl-val">
                  {smoothing > 0
                    ? Math.round((smoothing / 0.95) * 100) + "%"
                    : "off"}
                </span>
              </label>
              <span className="steps-note">showing {history.length} steps</span>
            </div>

            <div className="charts-grid">
              {chartDefs.map((def, idx) => (
                <div
                  key={def.id}
                  className={
                    "chart-card" +
                    (chartDefs.length % 3 === 1 && idx === chartDefs.length - 1
                      ? " chart-card--wide"
                      : "")
                  }
                >
                  <div className="chart-head">
                    <div className="chart-title">{def.title}</div>
                    <div className="chart-legend">
                      {def.series.map((s) => {
                        const ld = lastAndDelta(history.map((m) => s.get(m)));
                        const diff =
                          ld.last != null && ld.prev != null
                            ? ld.last - ld.prev
                            : null;
                        return (
                          <div className="lg" key={s.label}>
                            <span className="sw" style={{ background: s.color }} />
                            <span className="name">{s.label}</span>
                            <span className="val">
                              {ld.last != null ? s.fmt(ld.last) : "—"}
                            </span>
                            {diff != null && (
                              <span className="delta">
                                {diff >= 0 ? "▴" : "▾"}
                                {s.fmt(Math.abs(diff))}
                              </span>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                  <div className="chart-wrap">
                    <UPlotChart
                      labels={steps}
                      series={def.series.map(
                        (s): ChartSeries => ({
                          label: s.label,
                          data: history.map((m) => {
                            const v = s.get(m);
                            return v == null || Number.isNaN(v) ? null : v;
                          }),
                          color: s.color,
                          points: s.points,
                          fmt: s.fmt,
                        })
                      )}
                      smoothing={smoothing}
                      yLog={logScale && def.id !== "lr"}
                    />
                  </div>
                </div>
              ))}
            </div>

            {samples.length > 0 && (
              <>
                <div id="samples" className="anchor" />
                <div className="section-head">
                  <h2>Eval samples</h2>
                  <span className="sub">
                    Latest fixed prompts · repetition ratio shown per reply
                  </span>
                </div>
                <div className="samples-grid">
                  {samples.map((s, i) => (
                    <div className="sample-card" key={i}>
                      <div className="sample-head">
                        <span className="sample-prompt">{s.prompt}</span>
                        <span className="sample-rep">
                          rep {(s.repetition ?? 0).toFixed(2)}
                        </span>
                      </div>
                      <div className="sample-reply">{s.response || "—"}</div>
                    </div>
                  ))}
                </div>
              </>
            )}

            <div id="steps" className="anchor" />
            <div className="section-head">
              <h2>Recent steps</h2>
              <span className="sub">
                Last {Math.min(50, history.length)} of {history.length} recorded
                steps
              </span>
            </div>

            <div className="log-card">
              <div className="table-scroll">
                <table className="log-table">
                  <thead>
                    <tr>
                      <th>step</th>
                      <th>train_loss</th>
                      <th>val_loss</th>
                      <th>lr</th>
                      <th>grad_norm</th>
                      <th>step_time</th>
                      <th>tokens/s</th>
                      <th>gpu_mem</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history
                      .slice(-50)
                      .reverse()
                      .map((m) => (
                        <tr key={m.step}>
                          <td>{m.step}</td>
                          <td>{nf(m.train_loss, 3)}</td>
                          <td>{nf(m.val_loss, 3)}</td>
                          <td>{sci(m.lr)}</td>
                          <td>{nf(m.grad_norm, 3)}</td>
                          <td>{nf(m.step_time, 2)}</td>
                          <td>{compact(m.tokens_per_sec)}</td>
                          <td>{formatGpuMemCell(m)}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </main>

      <div className="footer-note">
        polling every 1s · new steps only · live from the training loop
      </div>
    </div>
  );
}
