"use client";
import { useEffect, useMemo, useState } from "react";
import {
  fetchHistory,
  type HistoryArchive,
  type Metric,
} from "@/lib/metrics";
import { chartDefsFor, formatGpuMemCell, statusClassOf } from "@/lib/charts";
import { compact, lastAndDelta, nf, sci } from "@/lib/format";
import UPlotChart, { type ChartSeries } from "@/components/UPlotChart";

function errText(e: unknown, fallback: string): string {
  if (e instanceof Error) {
    return e.name === "AbortError" ? "timeout" : e.message || fallback;
  }
  return fallback;
}

function lastValue(
  hist: Metric[],
  get: (m: Metric) => number | null | undefined
): number | null {
  for (let i = hist.length - 1; i >= 0; i--) {
    const v = get(hist[i]);
    if (v != null && !Number.isNaN(v)) return v;
  }
  return null;
}

export default function HistoryDashboard() {
  const [archive, setArchive] = useState<HistoryArchive | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [smoothing, setSmoothing] = useState(0);
  const [logScale, setLogScale] = useState(false);

  useEffect(() => {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    const timeout = window.setTimeout(() => ctrl.abort(), 10000);
    setError(null);
    fetchHistory(ctrl.signal)
      .then((next) => {
        setArchive(next);
        setSelectedId((prev) => {
          if (prev && next.runs.some((r) => r.id === prev)) return prev;
          return next.runs.length ? next.runs[next.runs.length - 1].id : null;
        });
      })
      .catch((e: unknown) => {
        setError(errText(e, "history fetch failed"));
      })
      .finally(() => {
        window.clearTimeout(timeout);
      });
    return () => {
      window.clearTimeout(timeout);
      ctrl.abort();
    };
  }, [reloadKey]);

  const runs = useMemo(() => archive?.runs ?? [], [archive]);
  const run = useMemo(() => {
    if (!runs.length) return null;
    return runs.find((r) => r.id === selectedId) ?? runs[runs.length - 1];
  }, [runs, selectedId]);

  const history = useMemo(() => run?.history ?? [], [run]);
  const chartDefs = useMemo(() => chartDefsFor(history), [history]);
  const steps = useMemo(() => history.map((m) => m.step), [history]);

  const latest = run?.latest ?? null;
  const modelName = run?.model || archive?.runs?.[0]?.model || "Ticker";
  const status = run?.status ?? "done";
  const statusClass = statusClassOf(status, Boolean(run), error);
  const latestStep = latest?.step ?? run?.step ?? null;
  const totalSteps = run?.total_steps ?? null;
  const progressPct =
    totalSteps && latestStep != null
      ? Math.max(0, Math.min(100, (latestStep / totalSteps) * 100))
      : 100;

  const finalVal =
    latest?.val_loss ?? lastValue(history, (m) => m.val_loss);
  const finalProse =
    latest?.val_loss_prose ?? lastValue(history, (m) => m.val_loss_prose);
  const tokensSeen = latest?.tokens_seen ?? run?.tokens_seen ?? null;
  const tokensTotal = run?.tokens_total ?? null;
  const tokensPctNum =
    tokensSeen != null && tokensTotal
      ? Math.max(0, Math.min(100, (tokensSeen / tokensTotal) * 100))
      : null;
  const tokensPct = tokensPctNum != null ? tokensPctNum.toFixed(1) + "%" : null;

  const gpuMemAll = latest?.gpu_mem_gb_all;
  const gpuAll =
    Array.isArray(gpuMemAll) && gpuMemAll.length
      ? gpuMemAll.map((v) => Number(v))
      : null;
  const gpuMemValue =
    gpuAll && gpuAll.length > 1
      ? gpuAll.map((v) => v.toFixed(2)).join(" / ")
      : nf(latest?.gpu_mem_gb, 2);
  const gpuMemLabel =
    gpuAll && gpuAll.length > 1 ? `gpu mem (${gpuAll.length}x)` : "gpu mem";
  const gpuMemSub =
    gpuAll && gpuAll.length > 1
      ? "total " + gpuAll.reduce((acc, v) => acc + v, 0).toFixed(2) + " GB"
      : "GB allocated";

  const samples = run?.samples ?? [];
  const evalRows = useMemo(
    () =>
      history.filter(
        (m) =>
          m.val_loss != null ||
          m.val_loss_chat != null ||
          m.val_loss_prose != null ||
          m.avg_repetition != null
      ),
    [history]
  );

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand brand-link" href="/">
            <span className="status-dot done" />
            <span>{modelName}</span>
          </a>

          <nav className="nav">
            <a href="/">live</a>
            <a href="/history" className="active">
              history
            </a>
          </nav>

          <div className="topmeta">
            <div className="meta">
              <span className="k">runs</span>
              <span className="v">{runs.length}</span>
            </div>
            <div className="meta">
              <span className="k">archived steps</span>
              <span className="v">
                {compact(runs.reduce((acc, r) => acc + (r.history?.length ?? 0), 0))}
              </span>
            </div>
            <div className="meta">
              <span className="k">source</span>
              <span className="v">archive</span>
            </div>
          </div>
        </div>
      </header>

      <main className="main">
        <div className="section-head">
          <h2>Training history</h2>
          <span className="sub">
            Archived completed runs · independent of the live metrics feed
          </span>
        </div>

        {error && (
          <div className="warn-bar">
            <span className="warn-dot" />
            Can&apos;t load the history archive ({error}).
            <button
              type="button"
              className="retry-btn"
              onClick={() => setReloadKey((k) => k + 1)}
            >
              retry
            </button>
          </div>
        )}

        {!archive && !error && (
          <div className="empty-card">
            <div className="empty-title">loading history</div>
            <div className="empty-sub">Reading archived training runs.</div>
          </div>
        )}

        {archive && runs.length === 0 && (
          <div className="empty-card">
            <div className="empty-title">no archived runs yet</div>
            <div className="empty-sub">
              Completed stages will appear here after they are archived.
            </div>
          </div>
        )}

        {run && (
          <>
            <div className="history-tabs" role="tablist" aria-label="Archived training runs">
              {runs.map((r) => {
                const rLatest = r.latest ?? r.history?.[r.history.length - 1] ?? null;
                const active = r.id === run.id;
                return (
                  <button
                    key={r.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    className={"history-tab" + (active ? " active" : "")}
                    onClick={() => setSelectedId(r.id)}
                  >
                    <span className="tab-name">
                      {r.label || r.stage || r.id}
                      <span className="tab-step">
                        {r.history?.length ?? 0} steps
                      </span>
                    </span>
                    <span className="tab-meta">
                      best val {nf(r.best_val, 3)} · final train{" "}
                      {nf(rLatest?.train_loss, 3)}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="run-card">
              <div className="run-top">
                <span className={`status-dot ${statusClass}`} />
                <div className="run-id">
                  <div className="run-name">
                    {run.label || modelName}
                    {run.stage && <span className="stage-badge">{run.stage}</span>}
                  </div>
                  <div className="run-chips">
                    <span className="chip">{status}</span>
                    {run.model && (
                      <span className="chip chip-mono">{run.model}</span>
                    )}
                    {run.model_version && (
                      <span className="chip chip-mono">{run.model_version}</span>
                    )}
                    {run.gpu && <span className="chip">{run.gpu}</span>}
                    {run.git_sha && (
                      <span className="chip chip-mono">{run.git_sha}</span>
                    )}
                    {run.dataset_fingerprint && (
                      <span className="chip chip-mono">
                        cache {run.dataset_fingerprint.slice(0, 8)}
                      </span>
                    )}
                    {run.source && (
                      <span className="chip chip-mono">{run.source}</span>
                    )}
                  </div>
                </div>
                <div className="run-step">
                  <span className="lbl">step</span>
                  <span className="n">{latestStep ?? 0}</span>
                  <span className="of">/ {totalSteps ?? "—"}</span>
                </div>
              </div>

              {run.note && <div className="run-note">{run.note}</div>}

              <div className="run-progress" title={`${progressPct.toFixed(1)}% complete`}>
                <div
                  className="run-progress-fill"
                  style={{ width: `${progressPct}%` }}
                />
              </div>

              <div className="run-stats">
                <div className="cell">
                  <div className="k">final train loss</div>
                  <div className="v">{nf(latest?.train_loss, 3)}</div>
                  <div className="s">step {latestStep ?? "—"}</div>
                </div>
                <div className="cell">
                  <div className="k">final val loss</div>
                  <div className="v">{nf(finalVal, 3)}</div>
                  <div className="s">last evaluation</div>
                </div>
                <div className="cell">
                  <div className="k">final prose val</div>
                  <div className="v">{nf(finalProse, 3)}</div>
                  <div className="s">prose retention</div>
                </div>
                <div className="cell">
                  <div className="k">best val</div>
                  <div className="v">{nf(run.best_val, 3)}</div>
                  <div className="s">best checkpoint</div>
                </div>
                <div className="cell">
                  <div className="k">learning rate</div>
                  <div className="v">{sci(latest?.lr)}</div>
                  <div className="s">final</div>
                </div>
                <div className="cell">
                  <div className="k">grad norm</div>
                  <div className="v">{nf(latest?.grad_norm, 3)}</div>
                  <div className="s">
                    {run.grad_clip != null
                      ? `clipped @ ${run.grad_clip}`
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
                    {tokensPct ? `${tokensPct} of run` : "seen"}
                  </div>
                </div>
                <div className="cell">
                  <div className="k">tokens remaining</div>
                  <div className="v">
                    {compact(
                      latest?.tokens_remaining ??
                        (tokensSeen != null && tokensTotal != null
                          ? Math.max(0, tokensTotal - tokensSeen)
                          : null)
                    )}
                  </div>
                  <div className="s">
                    {tokensTotal != null
                      ? `of ${compact(tokensTotal)} planned`
                      : "to end of run"}
                  </div>
                </div>
                <div className="cell">
                  <div className="k">{gpuMemLabel}</div>
                  <div className="v">{gpuMemValue}</div>
                  <div className="s">{gpuMemSub}</div>
                </div>
                <div className="cell">
                  <div className="k">params</div>
                  <div className="v">
                    {run.n_params
                      ? (run.n_params / 1e6).toFixed(1) + "M"
                      : "—"}
                  </div>
                  <div className="s">model size</div>
                </div>
              </div>
            </div>

            <div className="section-head">
              <h2>Metrics</h2>
              <span className="sub">
                archived run {run.stage || run.id} · hover a chart for the exact step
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
              <span className="steps-note">
                showing {history.length} archived steps
              </span>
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
                                {diff >= 0 ? "↑" : "↓"}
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
                <div className="section-head">
                  <h2>Eval samples</h2>
                  <span className="sub">
                    Final fixed prompts · repetition ratio shown per reply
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

            {evalRows.length > 0 && (
              <>
                <div className="section-head">
                  <h2>Evaluation checkpoints</h2>
                  <span className="sub">
                    {evalRows.length} evaluation points from this archived run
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
                          <th>val_chat</th>
                          <th>val_prose</th>
                          <th>repetition</th>
                          <th>lr</th>
                          <th>tokens/s</th>
                        </tr>
                      </thead>
                      <tbody>
                        {evalRows
                          .slice()
                          .reverse()
                          .map((m) => (
                            <tr key={m.step}>
                              <td>{m.step}</td>
                              <td>{nf(m.train_loss, 3)}</td>
                              <td>{nf(m.val_loss, 3)}</td>
                              <td>{nf(m.val_loss_chat, 3)}</td>
                              <td>{nf(m.val_loss_prose, 3)}</td>
                              <td>{nf(m.avg_repetition, 3)}</td>
                              <td>{sci(m.lr)}</td>
                              <td>{compact(m.tokens_per_sec)}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}

            <div className="section-head">
              <h2>Recent steps</h2>
              <span className="sub">
                Last {Math.min(50, history.length)} of {history.length} archived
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
        archived snapshot · reads /history.json once · not connected to live training
      </div>
    </div>
  );
}
