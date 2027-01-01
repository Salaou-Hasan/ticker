"use client";

import { useMemo } from "react";
import TimeSeriesChart, { type ChartSeries } from "@/components/TimeSeriesChart";
import { nf } from "@/lib/format";
import type { Metric, RLSample } from "@/lib/metrics";

type Props = {
  history: Metric[];
  latest: Metric | null;
  smoothing?: number;
};

function lastRLValue(history: Metric[], key: keyof Metric): number | null {
  for (let i = history.length - 1; i >= 0; i--) {
    const value = history[i]?.[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return null;
}

function pct(value: number | null | undefined, digits = 0): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

function signed(value: number | null | undefined, digits = 3): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
}

function Kpi({ label, value, sub, tone }: { label: string; value: string; sub: string; tone?: "good" | "warn" | "bad" }) {
  return (
    <div className="cell rl-kpi">
      <div className="k">{label}</div>
      <div className={`v rl-kpi-value${tone ? ` rl-tone-${tone}` : ""}`}>{value}</div>
      <div className="s">{sub}</div>
    </div>
  );
}

function RLChart({
  title,
  history,
  smoothing,
  series,
}: {
  title: string;
  history: Metric[];
  smoothing: number;
  series: ChartSeries[];
}) {
  return (
    <div className="chart-card">
      <div className="chart-head">
        <div className="chart-title">{title}</div>
      </div>
      <div className="chart-wrap">
        <TimeSeriesChart
          labels={history.map((m) => m.step)}
          series={series}
          smoothing={smoothing}
          yLog={false}
        />
      </div>
    </div>
  );
}

function sampleTone(sample: RLSample): "good" | "warn" | "bad" {
  const score = sample.verifier_score ?? 0;
  if (score >= 1) return "good";
  if (score > 0) return "warn";
  return "bad";
}

export default function RLDashboard({ history, latest, smoothing = 0 }: Props) {
  const isRL = useMemo(
    () =>
      latest?.stage === "rl_grpo" ||
      latest?.reward_mean != null ||
      history.some((m) => m.stage === "rl_grpo" || m.reward_mean != null),
    [history, latest]
  );

  const samples = useMemo<RLSample[]>(() => {
    const collected: RLSample[] = [];
    const seen = new Set<string>();
    const sources: (RLSample[] | null | undefined)[] = [
      latest?.rl_samples,
      ...history.slice(-25).reverse().map((m) => m.rl_samples),
    ];
    for (const source of sources) {
      for (const sample of source ?? []) {
        const key = `${sample.category ?? ""}|${sample.prompt ?? ""}|${sample.response ?? ""}`.slice(0, 600);
        if (!sample.prompt || !sample.response || seen.has(key)) continue;
        seen.add(key);
        collected.push(sample);
        if (collected.length >= 8) return collected;
      }
    }
    return collected;
  }, [history, latest]);

  const rlRows = useMemo(
    () => history.filter((m) => m.reward_mean != null).slice(-20).reverse(),
    [history]
  );

  if (!isRL) return null;

  const current = latest ?? history[history.length - 1] ?? null;
  const get = (key: keyof Metric) =>
    current && typeof current[key] === "number" ? (current[key] as number) : lastRLValue(history, key);

  const reward = get("reward_mean");
  const verifier = get("reward_verify_mean");
  const passRate = get("pass_rate");
  const penalty = get("rep_penalty_mean");
  const rep4 = get("rep4_mean");
  const kl = get("kl");
  const truncation = get("truncation_rate");
  const groupsUsed = get("groups_used") ?? 0;
  const groupsSkipped = get("groups_skipped") ?? 0;
  const evalPass = get("eval_pass_rate");

  const values = (key: keyof Metric) =>
    history.map((m) => {
      const v = m[key];
      return typeof v === "number" && Number.isFinite(v) ? v : null;
    });

  return (
    <section className="rl-dashboard" aria-label="Reinforcement learning stage details">
      <div id="rl" className="anchor" />
      <div className="section-head">
        <h2>RL stage · GRPO rewards</h2>
        <span className="sub">
          verifier score − graded repetition penalty · group-relative advantages · frozen V22b KL
        </span>
      </div>

      <div className="run-stats rl-stats">
        <Kpi label="shaped reward" value={nf(reward, 3)} sub="verifier − penalty" tone={reward != null && reward >= 0.5 ? "good" : reward != null && reward < 0 ? "bad" : "warn"} />
        <Kpi label="verifier score" value={nf(verifier, 3)} sub="mean 0–1 reward" />
        <Kpi label="pass rate" value={pct(passRate)} sub="fully verified completions" tone={passRate != null && passRate >= 0.5 ? "good" : "warn"} />
        <Kpi label="rep penalty" value={nf(penalty, 3)} sub="capped at 0.40" tone={penalty != null && penalty > 0.1 ? "bad" : undefined} />
        <Kpi label="rep4" value={nf(rep4, 3)} sub="4-gram repetition" />
        <Kpi label="KL" value={nf(kl, 4)} sub="to frozen reference" />
        <Kpi label="truncated" value={pct(truncation)} sub="hit max tokens" tone={truncation != null && truncation > 0.2 ? "bad" : undefined} />
        <Kpi label="groups" value={`${groupsUsed}/${groupsUsed + groupsSkipped}`} sub="used / total · skips are unstable or zero-variance" />
        <Kpi label="eval pass" value={pct(evalPass)} sub="held-out verifier families" tone={evalPass != null && evalPass >= 0.5 ? "good" : undefined} />
      </div>

      <div className="rl-formula-card">
        <div className="rl-formula-title">Reward formula</div>
        <code>
          R<sub>total</sub> = clip(R<sub>verify</sub> − min(0.40, P<sub>rep</sub>), −1, 1)
        </code>
        <p>
          P<sub>rep</sub> combines mild 3/4-gram repetition, stopword-filtered content-word reuse,
          short-answer concentration, long loops, and truncation. Code uses identifier/line-aware
          repetition so normal syntax is not treated as looping.
        </p>
      </div>

      <div className="charts-grid rl-charts">
        <RLChart
          title="reward · shaped vs verifier"
          history={history}
          smoothing={smoothing}
          series={[
            { label: "shaped", color: "#22c55e", data: values("reward_mean"), fmt: (v) => v.toFixed(3) },
            { label: "verifier", color: "#3b9eff", data: values("reward_verify_mean"), fmt: (v) => v.toFixed(3) },
          ]}
        />
        <RLChart
          title="pass / truncation / eval"
          history={history}
          smoothing={smoothing}
          series={[
            { label: "pass", color: "#22c55e", data: values("pass_rate"), fmt: (v) => pct(v) },
            { label: "truncated", color: "#f87171", data: values("truncation_rate"), fmt: (v) => pct(v) },
            { label: "eval pass", color: "#a78bfa", data: values("eval_pass_rate"), points: true, fmt: (v) => pct(v) },
          ]}
        />
        <RLChart
          title="penalty / repetition"
          history={history}
          smoothing={smoothing}
          series={[
            { label: "penalty", color: "#f59e0b", data: values("rep_penalty_mean"), fmt: (v) => v.toFixed(3) },
            { label: "rep4", color: "#fb7185", data: values("rep4_mean"), fmt: (v) => v.toFixed(3) },
          ]}
        />
        <RLChart
          title="KL drift"
          history={history}
          smoothing={smoothing}
          series={[
            { label: "KL", color: "#38bdf8", data: values("kl"), fmt: (v) => v.toFixed(4) },
          ]}
        />
      </div>

      <div className="section-head rl-samples-head">
        <h3>Rollout samples</h3>
        <span className="sub">latest scored completions · reward, verifier, and penalty shown per sample</span>
      </div>
      {samples.length === 0 ? (
        <div className="empty-card rl-empty">
          <div className="empty-title">waiting for scored rollout samples</div>
          <div className="empty-sub">
            The trainer emits sample payloads periodically after rollouts are scored. Aggregate reward
            charts are available as soon as RL metrics arrive.
          </div>
        </div>
      ) : (
        <div className="samples-grid rl-samples-grid">
          {samples.map((sample, i) => {
            const tone = sampleTone(sample);
            return (
              <article className="sample-card rl-sample-card" key={`${sample.category}-${i}`}>
                <div className="sample-head rl-sample-head">
                  <div className="rl-sample-titles">
                    <span className="sample-prompt">{sample.prompt}</span>
                    <span className="rl-sample-meta">
                      {sample.category ?? "unknown"}
                      {sample.family ? ` · ${sample.family}` : ""}
                    </span>
                  </div>
                  <span className={`rl-score-badge rl-tone-${tone}`}>
                    {sample.verifier_score != null ? `${(sample.verifier_score * 100).toFixed(0)}%` : "—"}
                  </span>
                </div>
                <div className="sample-reply rl-sample-reply">{sample.response || "—"}</div>
                <div className="rl-sample-stats">
                  <span>reward <b className={`rl-tone-${tone}`}>{signed(sample.reward)}</b></span>
                  <span>penalty <b>{nf(sample.penalty, 3)}</b></span>
                  <span>rep4 <b>{nf(sample.rep4, 3)}</b></span>
                  {sample.advantage != null && <span>adv <b>{signed(sample.advantage, 2)}</b></span>}
                  {sample.truncated && <span className="rl-tag rl-tag-bad">truncated</span>}
                </div>
              </article>
            );
          })}
        </div>
      )}

      {rlRows.length > 0 && (
        <>
          <div className="section-head rl-table-head">
            <h3>RL step details</h3>
            <span className="sub">last {rlRows.length} GRPO steps</span>
          </div>
          <div className="log-card">
            <div className="table-scroll">
              <table className="log-table rl-table">
                <thead>
                  <tr>
                    <th>step</th>
                    <th>reward</th>
                    <th>verifier</th>
                    <th>pass</th>
                    <th>penalty</th>
                    <th>rep4</th>
                    <th>KL</th>
                    <th>trunc</th>
                    <th>groups</th>
                  </tr>
                </thead>
                <tbody>
                  {rlRows.map((m) => (
                    <tr key={m.step}>
                      <td>{m.step}</td>
                      <td>{nf(m.reward_mean, 3)}</td>
                      <td>{nf(m.reward_verify_mean, 3)}</td>
                      <td>{pct(m.pass_rate)}</td>
                      <td>{nf(m.rep_penalty_mean, 3)}</td>
                      <td>{nf(m.rep4_mean, 3)}</td>
                      <td>{nf(m.kl, 4)}</td>
                      <td>{pct(m.truncation_rate)}</td>
                      <td>{m.groups_used ?? 0}/{m.groups_skipped ?? 0}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
