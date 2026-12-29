"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import EChart from "@/components/EChart";
import {
  fetchBenchmarks,
  type BenchmarkSummary,
} from "@/lib/metrics";
import {
  BENCH_COLORS,
  difficultyOption,
  domainBarOption,
  heatmapOption,
  latencyOption,
  outcomeDonutOption,
} from "@/lib/benchmarkCharts";
import { compact, errorText, formatDuration, nf } from "@/lib/format";

function pct(v: number | null | undefined): string {
  return v == null ? "—" : `${(v * 100).toFixed(1)}%`;
}

function clsLabel(c: string): string {
  if (c === "correct") return "correct";
  if (c === "partial") return "partial";
  if (c === "incorrect") return "incorrect";
  return c;
}

function shortScoring(methods: string[]): string {
  const map: Record<string, string> = {
    exact_match: "exact",
    concept_match: "concept",
    instruction_constraints: "constraints",
    code_tests: "unit tests",
    conversation_rubric: "conversation rubric",
    scientific_rubric: "science rubric",
    summary_rubric: "summary rubric",
    uncertainty_rubric: "uncertainty rubric",
  };
  return methods.map((m) => map[m] ?? m).join(" · ");
}

export default function BenchmarksDashboard() {
  const [data, setData] = useState<BenchmarkSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshKey, setRefreshKey] = useState(0);
  const ctrlRef = useRef<AbortController | null>(null);

  const load = useCallback(() => {
    if (ctrlRef.current) ctrlRef.current.abort();
    const ctrl = new AbortController();
    ctrlRef.current = ctrl;
    const timeout = window.setTimeout(() => ctrl.abort(), 15000);
    setError(null);
    fetchBenchmarks(ctrl.signal)
      .then((next) => {
        if (ctrlRef.current !== ctrl) return;
        setData(next);
        setLoading(false);
      })
      .catch((e: unknown) => {
        if (ctrlRef.current !== ctrl) return;
        setError(errorText(e, "benchmark fetch failed"));
        setLoading(false);
      })
      .finally(() => {
        window.clearTimeout(timeout);
      });
  }, []);

  useEffect(() => {
    load();
    const timer = window.setInterval(() => {
      if (!document.hidden) load();
    }, 60000);
    return () => {
      window.clearInterval(timer);
      ctrlRef.current?.abort();
    };
  }, [load, refreshKey]);

  useEffect(() => {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
  }, []);

  const charts = useMemo(() => {
    if (!data || !data.available) return null;
    return {
      domain: domainBarOption(data),
      outcome: outcomeDonutOption(data),
      difficulty: difficultyOption(data),
      latency: latencyOption(data),
      heatmap: heatmapOption(data),
    };
  }, [data]);

  const meta = data?.metadata;
  const overall = data?.overall;
  const ck = meta?.checkpoint_metadata;
  const inferenceConfig = meta?.inference?.config;
  const modelName = ck?.model_name || "Ticker";
  const generatedDate = data?.generated_at
    ? data.generated_at.replace("T", " ").slice(0, 16) + " UTC"
    : "—";
  const accuracyPct = overall?.overall_accuracy != null ? overall.overall_accuracy * 100 : 0;
  const topReasons = data?.failure_analysis?.top_reasons ?? [];
  const maxReason = Math.max(1, ...topReasons.map((r) => r.count));
  const ho = data?.hallucination_observations;
  const examples = data?.examples;
  const available = Boolean(data?.available);

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand brand-link" href="/">
            <span className={`status-dot ${available ? "done" : "idle"}`} />
            <span>{modelName}</span>
          </a>

          <nav className="nav">
            <a href="/">live</a>
            <a href="/benchmarks" className="active">
              benchmarks
            </a>
            <a href="/history">history</a>
          </nav>

          <div className="topmeta">
            <div className="meta">
              <span className="k">score</span>
              <span className="v">{pct(overall?.mean_score)}</span>
            </div>
            <div className="meta">
              <span className="k">evaluated</span>
              <span className="v">
                {overall ? `${overall.evaluated} / ${overall.total_questions}` : "—"}
              </span>
            </div>
            <div className="meta">
              <span className="k">device</span>
              <span className="v">{meta?.gpu ? meta.gpu.replace(/^NVIDIA /, "") : "—"}</span>
            </div>
            <div className="meta">
              <span className="k">run date</span>
              <span className="v">{generatedDate}</span>
            </div>
          </div>
        </div>
      </header>

      <main className="main">
        <div className="section-head">
          <h2>Benchmarks</h2>
          <span className="sub">
            100 questions · 10 domains · post-SFT checkpoint · runs locally on the RTX 5060, stored on the server
          </span>
        </div>

        {error && (
          <div className="warn-bar">
            <span className="warn-dot" />
            Can&apos;t load benchmark results ({error}).
            <button
              type="button"
              className="retry-btn"
              onClick={() => {
                setLoading(!data);
                setRefreshKey((k) => k + 1);
              }}
            >
              retry
            </button>
          </div>
        )}

        {loading && !data && (
          <div className="empty-card">
            <div className="empty-title">loading benchmarks</div>
            <div className="empty-sub">Reading the latest local GPU evaluation from the server.</div>
          </div>
        )}

        {!loading && data && !available && (
          <div className="empty-card">
            <div className="empty-title">no benchmark results yet</div>
            <div className="empty-sub">
              Run <code>python scripts/run_benchmark.py --upload</code> on the RTX 5060 to populate this page.
            </div>
          </div>
        )}

        {data && available && overall && charts && (
          <>
            <div className="run-card">
              <div className="run-top">
                <span className="status-dot done" />
                <div className="run-id">
                  <div className="run-name">
                    Post-SFT benchmark
                    {ck?.stage && <span className="stage-badge">{ck.stage}</span>}
                  </div>
                  <div className="run-chips">
                    <span className="chip chip-mono">{meta?.checkpoint || "checkpoint"}</span>
                    {ck?.model_name && <span className="chip chip-mono">{ck.model_name}</span>}
                    {ck?.step != null && <span className="chip">step {ck.step}</span>}
                    {bestVal(ck?.best_val)}
                    {meta?.gpu && <span className="chip">{meta.gpu}</span>}
                    {inferenceConfig && (
                      <span className="chip chip-mono">
                        T={inferenceConfig.temperature} · p={inferenceConfig.top_p} · {inferenceConfig.max_new_tokens} tok
                      </span>
                    )}
                  </div>
                </div>
                <div className="run-step">
                  <span className="lbl">accuracy</span>
                  <span className="n">{accuracyPct.toFixed(1)}%</span>
                  <span className="of">full credit</span>
                </div>
              </div>

              <div className="run-progress" title={`${accuracyPct.toFixed(1)}% full-credit accuracy`}>
                <div
                  className="run-progress-fill"
                  style={{ width: `${Math.max(0, Math.min(100, accuracyPct))}%` }}
                />
              </div>

              <div className="run-stats">
                <div className="cell">
                  <div className="k">overall accuracy</div>
                  <div className="v">{pct(overall.overall_accuracy)}</div>
                  <div className="s">{overall.correct} / {overall.evaluated} full credit</div>
                </div>
                <div className="cell">
                  <div className="k">mean score</div>
                  <div className="v">{pct(overall.mean_score)}</div>
                  <div className="s">per-item 0–1 average</div>
                </div>
                <div className="cell">
                  <div className="k">correct</div>
                  <div className="v">{overall.correct}</div>
                  <div className="s">full credit</div>
                </div>
                <div className="cell">
                  <div className="k">partially correct</div>
                  <div className="v">{overall.partial}</div>
                  <div className="s">partial credit</div>
                </div>
                <div className="cell">
                  <div className="k">incorrect</div>
                  <div className="v">{overall.incorrect}</div>
                  <div className="s">no credit</div>
                </div>
                <div className="cell">
                  <div className="k">avg latency</div>
                  <div className="v">{nf(overall.avg_latency_s, 2)} s</div>
                  <div className="s">p50 {nf(overall.p50_latency_s, 2)} s · p95 {nf(overall.p95_latency_s, 2)} s</div>
                </div>
                <div className="cell">
                  <div className="k">throughput</div>
                  <div className="v">{nf(overall.tokens_per_sec, 1)}</div>
                  <div className="s">tokens / sec (aggregate)</div>
                </div>
                <div className="cell">
                  <div className="k">total eval time</div>
                  <div className="v">{formatDuration(overall.total_evaluation_seconds)}</div>
                  <div className="s">{nf(overall.total_evaluation_seconds, 1)} s wall time</div>
                </div>
                <div className="cell">
                  <div className="k">generated tokens</div>
                  <div className="v">{compact(overall.total_generated_tokens)}</div>
                  <div className="s">avg {nf(overall.avg_generated_tokens, 1)} / question</div>
                </div>
                <div className="cell">
                  <div className="k">eval failures</div>
                  <div className="v">{overall.infrastructure_failures}</div>
                  <div className="s">
                    {overall.all_questions_evaluated ? "all 100 evaluated" : "review needed"}
                  </div>
                </div>
              </div>
            </div>

            <div className="section-head">
              <h2>Charts</h2>
              <span className="sub">
                dynamic ECharts · hover or tap for exact numbers · black / white / green
              </span>
            </div>

            <div className="bench-charts">
              <div className="chart-card">
                <div className="chart-head">
                  <div className="chart-title">Accuracy by domain</div>
                  <div className="chart-sub">full-credit accuracy (0–100%) · weakest at bottom</div>
                </div>
                <div className="bench-chart bench-chart--domain">
                  <EChart option={charts.domain} ariaLabel="Benchmark accuracy by domain bar chart" />
                </div>
              </div>

              <div className="chart-card">
                <div className="chart-head">
                  <div className="chart-title">Outcome mix</div>
                  <div className="chart-sub">full credit vs partial vs incorrect</div>
                </div>
                <div className="bench-chart bench-chart--donut">
                  <EChart option={charts.outcome} ariaLabel="Benchmark outcome mix donut chart" />
                </div>
              </div>

              <div className="chart-card">
                <div className="chart-head">
                  <div className="chart-title">Difficulty breakdown</div>
                  <div className="chart-sub">question counts by outcome · 30 easy / 40 intermediate / 30 difficult</div>
                </div>
                <div className="bench-chart bench-chart--small">
                  <EChart option={charts.difficulty} ariaLabel="Benchmark difficulty breakdown chart" />
                </div>
              </div>

              <div className="chart-card">
                <div className="chart-head">
                  <div className="chart-title">Latency vs output length</div>
                  <div className="chart-sub">one point per question · colored by outcome</div>
                </div>
                <div className="bench-chart bench-chart--small">
                  <EChart option={charts.latency} ariaLabel="Benchmark latency versus generated tokens scatter plot" />
                </div>
              </div>

              <div className="chart-card bench-span-2">
                <div className="chart-head">
                  <div className="chart-title">All 100 questions · score heatmap</div>
                  <div className="chart-sub">
                    10 domains × 10 questions · hover or tap a cell for the question, response excerpt and failure reason
                  </div>
                </div>
                <div className="bench-chart bench-chart--heatmap">
                  <EChart option={charts.heatmap} ariaLabel="Heatmap of all 100 benchmark question scores" />
                </div>
                <div className="bench-gradient-legend">
                  <span>0%</span>
                  <span className="bench-gradient-bar" />
                  <span>100%</span>
                  <span className="bench-legend-sep">·</span>
                  <span className="bench-legend-dot" style={{ background: BENCH_COLORS.dim }} /> incorrect
                  <span className="bench-legend-dot" style={{ background: BENCH_COLORS.white }} /> partial
                  <span className="bench-legend-dot" style={{ background: BENCH_COLORS.green }} /> correct
                </div>
              </div>
            </div>

            <div className="section-head">
              <h2>Domain scores</h2>
              <span className="sub">
                accuracy counts full-credit items · mean score includes partial credit
              </span>
            </div>

            <div className="log-card">
              <div className="table-scroll bench-table-scroll">
                <table className="log-table bench-table">
                  <thead>
                    <tr>
                      <th>domain</th>
                      <th>questions</th>
                      <th>correct</th>
                      <th>partial</th>
                      <th>incorrect</th>
                      <th>accuracy</th>
                      <th>mean score</th>
                      <th>avg latency</th>
                      <th>avg tokens/s</th>
                      <th>scoring</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.domains.map((d) => (
                      <tr key={d.id}>
                        <td>{d.name}</td>
                        <td>{d.count}</td>
                        <td>{d.correct}</td>
                        <td>{d.partial}</td>
                        <td>{d.incorrect}</td>
                        <td className={d.accuracy != null && d.accuracy >= 0.75 ? "cell-good" : undefined}>
                          {pct(d.accuracy)}
                        </td>
                        <td>{pct(d.mean_score)}</td>
                        <td>{nf(d.avg_latency_s, 2)} s</td>
                        <td>{nf(d.avg_tokens_per_sec, 1)}</td>
                        <td className="bench-scoring">{shortScoring(d.scoring_methods)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bench-mini-grid">
              <div className="bench-mini-card">
                <div className="chart-title">Accuracy by difficulty</div>
                <div className="table-scroll bench-inline-scroll">
                  <table className="log-table bench-table bench-inline-table">
                    <thead>
                      <tr>
                        <th>difficulty</th>
                        <th>q</th>
                        <th>correct</th>
                        <th>partial</th>
                        <th>incorrect</th>
                        <th>accuracy</th>
                        <th>mean score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.difficulty.map((d) => (
                        <tr key={d.difficulty}>
                          <td>{d.difficulty}</td>
                          <td>{d.count}</td>
                          <td>{d.correct}</td>
                          <td>{d.partial}</td>
                          <td>{d.incorrect}</td>
                          <td>{pct(d.accuracy)}</td>
                          <td>{pct(d.mean_score)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="bench-mini-card">
                <div className="chart-title">Exact-match vs rubric scores</div>
                <div className="table-scroll bench-inline-scroll">
                  <table className="log-table bench-table bench-inline-table">
                    <thead>
                      <tr>
                        <th>scoring family</th>
                        <th>items</th>
                        <th>full credit</th>
                        <th>accuracy</th>
                        <th>mean score</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>exact match</td>
                        <td>{overall.exact_match?.count ?? "—"}</td>
                        <td>{overall.exact_match?.correct ?? "—"}</td>
                        <td>{pct(overall.exact_match?.accuracy)}</td>
                        <td>{pct(overall.exact_match?.mean_score)}</td>
                      </tr>
                      <tr>
                        <td>deterministic checks</td>
                        <td>{overall.deterministic?.count ?? "—"}</td>
                        <td>{overall.deterministic?.correct ?? "—"}</td>
                        <td>{pct(overall.deterministic?.accuracy)}</td>
                        <td>{pct(overall.deterministic?.mean_score)}</td>
                      </tr>
                      <tr>
                        <td>rubric-based</td>
                        <td>{overall.rubric?.count ?? "—"}</td>
                        <td>{overall.rubric?.correct ?? "—"}</td>
                        <td>{pct(overall.rubric?.accuracy)}</td>
                        <td>{pct(overall.rubric_average_score)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
                <div className="bench-footnote">
                  Rubric scores are deterministic keyword checks, not human or LLM-judge ground truth.
                </div>
              </div>
            </div>

            {ho && (
              <>
                <div className="section-head">
                  <h2>Uncertainty and hallucination observations</h2>
                  <span className="sub">
                    unanswerable and false-premise questions · {ho.tested_items} tested
                  </span>
                </div>
                <div className="bench-obs-grid">
                  <div className="bench-stat-tile">
                    <div className="k">appropriate uncertainty</div>
                    <div className="v">{ho.appropriate_uncertainty}</div>
                    <div className="s">acknowledged missing info / corrected premise</div>
                  </div>
                  <div className="bench-stat-tile">
                    <div className="k">partial recognition</div>
                    <div className="v">{ho.partial_recognition}</div>
                    <div className="s">hedged or only part of the premise corrected</div>
                  </div>
                  <div className="bench-stat-tile bench-tile-warn">
                    <div className="k">unjustified confident</div>
                    <div className="v">{ho.unjustified_confident}</div>
                    <div className="s">substantive answer with no uncertainty cue</div>
                  </div>
                  <div className="bench-stat-tile">
                    <div className="k">overconfident wrong</div>
                    <div className="v">{ho.overconfident_wrong_answers}</div>
                    <div className="s">wrong answers with confidence markers</div>
                  </div>
                </div>
                <div className="bench-note-card">
                  <div className="bench-note">{ho.note}</div>
                  {ho.hallucination_flags.length > 0 && (
                    <div className="bench-flag-list">
                      {ho.hallucination_flags.map((f) => (
                        <div className="bench-flag" key={f.id}>
                          <span className="chip chip-mono">{f.id}</span>
                          <div className="bench-flag-body">
                            <div className="bench-flag-q">{f.question}</div>
                            <div className="bench-flag-r">{f.response_excerpt || "(empty)"}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </>
            )}

            <div className="section-head">
              <h2>Failure analysis</h2>
              <span className="sub">
                {data.failure_analysis.failed_ids.length} questions with partial or no credit
              </span>
            </div>
            <div className="bench-mini-grid">
              <div className="bench-mini-card">
                <div className="chart-title">Top failure reasons</div>
                <div className="bench-fail-list">
                  {topReasons.map((r) => (
                    <div className="bench-fail-row" key={r.reason}>
                      <div className="bench-fail-head">
                        <span>{r.reason}</span>
                        <span className="bench-fail-count">{r.count}</span>
                      </div>
                      <div className="bench-fail-track">
                        <div
                          className="bench-fail-fill"
                          style={{ width: `${Math.max(4, (r.count / maxReason) * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
              <div className="bench-mini-card">
                <div className="chart-title">Domain ranking</div>
                <div className="bench-rank-list">
                  <div className="bench-rank-row">
                    <span className="bench-rank-label">strongest</span>
                    <span>
                      {data.observations.strongest_domains.map((d) => d.name).join(" · ")}
                    </span>
                  </div>
                  <div className="bench-rank-row">
                    <span className="bench-rank-label">weakest</span>
                    <span>
                      {data.observations.weakest_domains.map((d) => d.name).join(" · ")}
                    </span>
                  </div>
                </div>
                <div className="bench-footnote">
                  Full failure reasons and raw responses are in <code>results.jsonl</code> on the server.
                </div>
              </div>
            </div>

            {examples && (
              <>
                <div className="section-head">
                  <h2>Response examples</h2>
                  <span className="sub">
                    selected successes and failures · full raw responses on the server
                  </span>
                </div>
                <div className="bench-example-grid">
                  {examples.successes.map((ex) => (
                    <div className="sample-card bench-example" key={ex.id}>
                      <div className="sample-head">
                        <span className="sample-prompt">
                          {ex.id} · {shortDomainName(ex.domain_name)}
                        </span>
                        <span className="bench-pill bench-pill-good">correct</span>
                      </div>
                      <div className="bench-example-q">{ex.question}</div>
                      <div className="bench-example-expected">expected: {ex.expected_answer}</div>
                      <div className="sample-reply">{ex.response || "—"}</div>
                    </div>
                  ))}
                  {examples.failures.map((ex) => (
                    <div className="sample-card bench-example" key={ex.id}>
                      <div className="sample-head">
                        <span className="sample-prompt">
                          {ex.id} · {shortDomainName(ex.domain_name)}
                        </span>
                        <span className={`bench-pill bench-pill-${clsLabel(ex.classification)}`}>
                          {ex.classification} {Math.round(ex.score * 100)}%
                        </span>
                      </div>
                      <div className="bench-example-q">{ex.question}</div>
                      <div className="bench-example-expected">expected: {ex.expected_answer}</div>
                      <div className="sample-reply">{ex.response || "—"}</div>
                      {ex.failure_reasons && ex.failure_reasons.length > 0 && (
                        <div className="bench-example-fail">
                          {ex.failure_reasons.join(" · ")}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </>
            )}

            <div className="bench-mini-grid">
              <div className="bench-mini-card">
                <div className="chart-title">Limitations and contamination note</div>
                <ul className="bench-list">
                  {(data.limitations ?? []).map((x, i) => (
                    <li key={i}>{x}</li>
                  ))}
                </ul>
              </div>
              <div className="bench-mini-card">
                <div className="chart-title">Recommendations for the next stage</div>
                <ul className="bench-list">
                  {(data.recommendations ?? []).map((x, i) => (
                    <li key={i}>{x}</li>
                  ))}
                </ul>
                <div className="bench-footnote">
                  System prompt (same for all items): “{meta?.system_prompt}”
                </div>
              </div>
            </div>
          </>
        )}
      </main>

      <div className="footer-note">
        benchmark data stored on the server · generated {generatedDate} · click refresh only if a new run was uploaded
        <button
          type="button"
          className="bench-refresh-inline"
          onClick={() => {
            setLoading(!data);
            setRefreshKey((k) => k + 1);
          }}
        >
          refresh
        </button>
      </div>
    </div>
  );
}

function bestVal(v: number | null | undefined) {
  if (v == null) return null;
  return <span className="chip">best val {nf(v, 3)}</span>;
}

function shortDomainName(name: string): string {
  return name
    .replace(" and hallucination resistance", "")
    .replace("Coding and programming", "Coding")
    .replace("Logical reasoning", "Logic")
    .replace("Conversational ability", "Conversation")
    .replace("Reading comprehension", "Reading")
    .replace("Scientific reasoning", "Science")
    .replace("Instruction following", "Instruction")
    .replace("General knowledge", "General");
}
