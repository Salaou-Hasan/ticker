"use client";
import { useMemo } from "react";
import { chartDefsFor, formatGpuMemCell, statusClassOf } from "@/lib/charts";
import { compact, lastAndDelta, nf, sci } from "@/lib/format";
import TimeSeriesChart, { type ChartSeries } from "@/components/TimeSeriesChart";
import RLDashboard from "@/components/RLDashboard";
import type { Metric } from "@/lib/metrics";

export type RunViewData = {
  status?: string;
  model?: string | null;
  model_version?: string | null;
  stage?: string | null;
  label?: string | null;
  note?: string | null;
  source?: string | null;
  latest?: Metric | null;
  history?: Metric[];
  best_val?: number | null;
  n_params?: number | null;
  gpu?: string | null;
  gpu_count?: number | null;
  tokens_seen?: number | null;
  tokens_total?: number | null;
  tokens_remaining?: number | null;
  total_steps?: number | null;
  step?: number | null;
  grad_clip?: number | null;
  git_sha?: string | null;
  dataset_fingerprint?: string | null;
  tokenizer_fingerprint?: string | null;
  samples?: { prompt: string; response: string; repetition?: number }[] | null;
};

export type RunVariant = "live" | "history";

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

function gpuSummary(latest: Metric | null, run: RunViewData, variant: RunVariant) {
  const gpuMemAll = latest?.gpu_mem_gb_all;
  const gpuAll =
    Array.isArray(gpuMemAll) && gpuMemAll.length
      ? gpuMemAll.map((v) => Number(v))
      : null;
  const value =
    gpuAll && gpuAll.length > 1
      ? gpuAll.map((v) => v.toFixed(2)).join(" / ")
      : nf(latest?.gpu_mem_gb, 2);
  const label = gpuAll && gpuAll.length > 1 ? `gpu mem (${gpuAll.length}x)` : "gpu mem";
  const sub =
    gpuAll && gpuAll.length > 1
      ? "total " + gpuAll.reduce((acc, v) => acc + v, 0).toFixed(2) + " GB"
      : variant === "live" && run.gpu && /x\s*[2-9]/i.test(run.gpu)
        ? "1 GPU reported"
        : "GB allocated";
  const tooltip =
    gpuAll && gpuAll.length
      ? [
          ...gpuAll.map((v, i) => `GPU ${i}: ${v.toFixed(2)} GB`),
          gpuAll.length > 1
            ? `Total: ${gpuAll.reduce((acc, v) => acc + v, 0).toFixed(2)} GB`
            : "",
        ]
          .filter(Boolean)
          .join("\n")
      : "GPU memory allocated";
  return { label, value, sub, tooltip };
}

export default function RunView({
  variant,
  run,
  latest,
  history,
  smoothing,
  logScale,
  onSmoothing,
  onLogScale,
  renderCharts = true,
}: {
  variant: RunVariant;
  run: RunViewData;
  latest: Metric | null;
  history: Metric[];
  smoothing: number;
  logScale: boolean;
  onSmoothing: (v: number) => void;
  onLogScale: (v: boolean) => void;
  renderCharts?: boolean;
}) {
  const live = variant === "live";
  const chartDefs = useMemo(() => chartDefsFor(history), [history]);
  const steps = useMemo(() => history.map((m) => m.step), [history]);

  const status = run.status ?? (live ? "idle" : "done");
  const statusClass = statusClassOf(status, Boolean(run), null);
  const latestStep = latest?.step ?? run.step ?? null;
  const totalSteps = run.total_steps ?? null;
  const progressPct =
    totalSteps && latestStep != null
      ? Math.max(0, Math.min(100, (latestStep / totalSteps) * 100))
      : 100;

  const tokensSeen = latest?.tokens_seen ?? run.tokens_seen ?? null;
  const tokensTotal = run.tokens_total ?? null;
  const tokensRemaining =
    latest?.tokens_remaining ??
    run.tokens_remaining ??
    (tokensSeen != null && tokensTotal != null
      ? Math.max(0, tokensTotal - tokensSeen)
      : null);
  const tokensPctNum =
    tokensSeen != null && tokensTotal
      ? Math.max(0, Math.min(100, (tokensSeen / tokensTotal) * 100))
      : null;
  const tokensPct = tokensPctNum != null ? tokensPctNum.toFixed(1) + "%" : null;

  const finalVal = live
    ? (latest?.val_loss ?? null)
    : (latest?.val_loss ?? lastValue(history, (m) => m.val_loss));
  const finalProse = live
    ? (latest?.val_loss_prose ?? null)
    : (latest?.val_loss_prose ?? lastValue(history, (m) => m.val_loss_prose));

  const gpuMem = gpuSummary(latest, run, variant);
  const samples = run.samples ?? [];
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
  const deltaArrow = live ? { up: "▴", down: "▾" } : { up: "↑", down: "↓" };

  return (
    <>
      <div className="run-card">
        <div className="run-top">
          <span className={`status-dot ${statusClass}`} />
          <div className="run-id">
            <div className="run-name">
              {live ? run.model || "Ticker" : run.label || run.model || "Ticker"}
              {run.stage && <span className="stage-badge">{run.stage}</span>}
            </div>
            <div className="run-chips">
              <span className="chip">{status}</span>
              {!live && run.model && (
                <span className="chip chip-mono">{run.model}</span>
              )}
              {run.model_version && (
                <span className="chip chip-mono">{run.model_version}</span>
              )}
              {run.gpu && <span className="chip">{run.gpu}</span>}
              {run.git_sha && <span className="chip chip-mono">{run.git_sha}</span>}
              {run.dataset_fingerprint && (
                <span className="chip chip-mono">
                  cache {run.dataset_fingerprint.slice(0, 8)}
                </span>
              )}
              {!live && run.source && (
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

        {!live && run.note && <div className="run-note">{run.note}</div>}

        {live ? (
          tokensPctNum != null && (
            <div
              className="run-progress"
              title={`${tokensPct} of run tokens learned`}
            >
              <div
                className="run-progress-fill"
                style={{ width: `${tokensPctNum}%` }}
              />
            </div>
          )
        ) : (
          <div className="run-progress" title={`${progressPct.toFixed(1)}% complete`}>
            <div
              className="run-progress-fill"
              style={{ width: `${progressPct}%` }}
            />
          </div>
        )}

        <div className="run-stats">
          <div className="cell">
            <div className="k">{live ? "train loss" : "final train loss"}</div>
            <div className="v">{nf(latest?.train_loss, 3)}</div>
            <div className="s">{live ? "latest" : `step ${latestStep ?? "—"}`}</div>
          </div>
          <div className="cell">
            <div className="k">{live ? "val loss" : "final val loss"}</div>
            <div className="v">{nf(finalVal, 3)}</div>
            <div className="s">{live ? "latest" : "last evaluation"}</div>
          </div>
          <div className="cell">
            <div className="k">{live ? "prose val" : "final prose val"}</div>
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
            <div className="s">{live ? "current" : "final"}</div>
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
              {tokensPct
                ? `${tokensPct} of run`
                : live
                  ? "seen so far"
                  : "seen"}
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
          <div className="cell" title={gpuMem.tooltip}>
            <div className="k">{gpuMem.label}</div>
            <div className="v">{gpuMem.value}</div>
            <div className="s">{gpuMem.sub}</div>
          </div>
          <div className="cell">
            <div className="k">params</div>
            <div className="v">
              {run.n_params ? (run.n_params / 1e6).toFixed(1) + "M" : "—"}
            </div>
            <div className="s">model size</div>
          </div>
        </div>
      </div>

      <RLDashboard history={history} latest={latest} smoothing={smoothing} />

      {renderCharts && (
        <>
          <div id="metrics" className="anchor" />
          <div className="section-head">
            <h2>Metrics</h2>
            <span className="sub">
              {live
                ? "live values · hover a chart for the exact step"
                : `archived run ${run.stage || run.label || ""} · hover a chart for the exact step`}
            </span>
          </div>

          <div className="controls">
            <div className="seg">
              <button
                type="button"
                className={!logScale ? "active" : undefined}
                onClick={() => onLogScale(false)}
              >
                linear
              </button>
              <button
                type="button"
                className={logScale ? "active" : undefined}
                onClick={() => onLogScale(true)}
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
                onChange={(e) => onSmoothing(Number(e.target.value))}
              />
              <span className="sl-val">
                {smoothing > 0
                  ? Math.round((smoothing / 0.95) * 100) + "%"
                  : "off"}
              </span>
            </label>
            <span className="steps-note">
              showing {history.length} {live ? "steps" : "archived steps"}
            </span>
          </div>

          <div className="charts-grid">
            {chartDefs.map((def, idx) => {
              const isLoss = def.id === "loss";
              const otherCount = chartDefs.filter((d) => d.id !== "loss").length;
              const trailingWide =
                !isLoss &&
                otherCount > 0 &&
                otherCount % 3 === 1 &&
                idx === chartDefs.length - 1;
              return (
              <div
                key={def.id}
                className={
                  "chart-card" +
                  (isLoss ? " chart-card--wide chart-card--loss" : "") +
                  (trailingWide ? " chart-card--wide" : "")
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
                              {diff >= 0 ? deltaArrow.up : deltaArrow.down}
                              {s.fmt(Math.abs(diff))}
                            </span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
                <div className="chart-wrap">
                  <TimeSeriesChart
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
              );
            })}
          </div>
        </>
      )}

      {samples.length > 0 && (
        <>
          <div id="samples" className="anchor" />
          <div className="section-head">
            <h2>Eval samples</h2>
            <span className="sub">
              {live
                ? "Latest fixed prompts · repetition ratio shown per reply"
                : "Final fixed prompts · repetition ratio shown per reply"}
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

      {!live && evalRows.length > 0 && (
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

      <div id="steps" className="anchor" />
      <div className="section-head">
        <h2>Recent steps</h2>
        <span className="sub">
          Last {Math.min(50, history.length)} of {history.length}{" "}
          {live ? "recorded steps" : "archived steps"}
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
                {live && <th>prose</th>}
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
                    {live && <td>{nf(m.val_loss_prose, 3)}</td>}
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
  );
}
