export type EvalSample = {
  prompt: string;
  response: string;
  repetition?: number;
};

export type RLSample = {
  prompt: string;
  response: string;
  category?: string | null;
  family?: string | null;
  reward?: number | null;
  verifier_score?: number | null;
  penalty?: number | null;
  rep4?: number | null;
  truncated?: boolean | null;
  advantage?: number | null;
};

export type Metric = {
  step: number;
  total_steps?: number | null;
  stage?: string | null;
  train_loss?: number | null;
  train_loss_chat?: number | null;
  train_loss_prose?: number | null;
  val_loss?: number | null;
  val_loss_chat?: number | null;
  val_loss_prose?: number | null;
  avg_repetition?: number | null;
  lr?: number | null;
  grad_norm?: number | null;
  step_time?: number | null;
  tokens_per_sec?: number | null;
  gpu_mem_gb?: number | null;
  gpu_mem_gb_all?: number[];
  tokens_seen?: number | null;
  tokens_remaining?: number | null;

  // V23 GRPO / verifiable-reward fields.
  reward_mean?: number | null;
  reward_verify_mean?: number | null;
  rep_penalty_mean?: number | null;
  rep4_mean?: number | null;
  pass_rate?: number | null;
  truncation_rate?: number | null;
  kl?: number | null;
  loss?: number | null;
  groups_used?: number | null;
  groups_skipped?: number | null;
  group_size?: number | null;
  prompts_per_step?: number | null;
  eval_pass_rate?: number | null;
  eval_verifier_mean?: number | null;
  eval_reward_mean?: number | null;
  eval_penalty_mean?: number | null;
  eval_rep4_mean?: number | null;
  eval_truncation_rate?: number | null;
  eval_n?: number | null;
  rl_samples?: RLSample[] | null;
};

export type MetricsResponse = {
  status: string;
  model?: string | null;
  model_version?: string | null;
  run_id?: string | null;
  stage?: string | null;
  latest?: Metric | null;
  history: Metric[];
  history_steps?: number;
  partial?: boolean;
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
  samples?: EvalSample[] | null;
};

// Archived completed runs served as a static snapshot, separate from the live feed.
export type HistoryRun = MetricsResponse & {
  id: string;
  label?: string | null;
  note?: string | null;
  source?: string | null;
  archived_at?: string | null;
};

export type HistoryArchive = {
  version?: number;
  updated_at?: string | null;
  runs: HistoryRun[];
};

// Same-origin proxy routes; the upstream metrics URL stays server-side.
export const API_URL = "/api/metrics";
export const HISTORY_URL = "/api/history";
export const HISTORY_FALLBACK_URL = "/history.json";
export const BENCHMARK_URL = "/api/benchmarks";
export const BENCHMARK_FALLBACK_URL = "/benchmarks.json";

export type BenchmarkDomain = {
  id: string;
  name: string;
  count: number;
  evaluated: number;
  correct: number;
  partial: number;
  incorrect: number;
  infrastructure_failures: number;
  accuracy: number | null;
  mean_score: number | null;
  avg_latency_s: number | null;
  avg_generated_tokens: number | null;
  avg_tokens_per_sec: number | null;
  scoring_methods: string[];
  scoring_types?: string[];
};

export type BenchmarkDifficulty = {
  difficulty: string;
  count: number;
  evaluated: number;
  correct: number;
  partial: number;
  incorrect: number;
  accuracy: number | null;
  mean_score: number | null;
  avg_latency_s: number | null;
  avg_tokens_per_sec: number | null;
};

export type BenchmarkQuestion = {
  id: string;
  domain: string;
  domain_name: string;
  difficulty: string;
  scoring_method: string;
  score: number;
  classification: string;
  latency_s: number;
  generated_tokens: number;
  tokens_per_sec: number;
  question_excerpt: string;
  response_excerpt: string;
  failure_reasons: string[];
  hallucination_flag: boolean;
};

export type BenchmarkExample = {
  id: string;
  domain: string;
  domain_name: string;
  difficulty: string;
  question: string;
  expected_answer: string;
  response: string;
  score: number;
  classification: string;
  failure_reasons?: string[];
};

export type BenchmarkSummary = {
  version?: number;
  available?: boolean;
  generated_at?: string | null;
  metadata: {
    eval_date?: string;
    checkpoint?: string;
    checkpoint_sha256?: string;
    checkpoint_metadata?: {
      model_name?: string;
      model_version?: string;
      stage?: string;
      step?: number;
      best_val?: number;
      [key: string]: unknown;
    };
    checkpoint_config?: Record<string, unknown>;
    n_params?: number;
    tokenizer?: Record<string, unknown>;
    device?: string;
    gpu?: string | null;
    torch_version?: string;
    system_prompt?: string;
    inference?: {
      config?: Record<string, number | string>;
      [key: string]: unknown;
    };
    scoring_methods?: Record<string, string>;
    scoring_rubrics?: Record<string, string>;
    [key: string]: unknown;
  };
  overall: {
    total_questions: number;
    evaluated: number;
    infrastructure_failures: number;
    all_questions_evaluated: boolean;
    correct: number;
    partial: number;
    incorrect: number;
    overall_accuracy: number | null;
    mean_score: number | null;
    overall_score_pct: number | null;
    exact_match?: { count: number; correct: number; accuracy: number | null; mean_score?: number | null };
    deterministic?: { count: number; correct: number; accuracy: number | null; mean_score?: number | null };
    rubric?: { count: number; correct: number; accuracy: number | null; mean_score?: number | null };
    exact_match_accuracy: number | null;
    deterministic_accuracy: number | null;
    rubric_average_score: number | null;
    avg_latency_s: number | null;
    p50_latency_s: number | null;
    p95_latency_s: number | null;
    avg_tokens_per_sec: number | null;
    tokens_per_sec: number | null;
    avg_generated_tokens: number | null;
    total_generated_tokens: number;
    total_generation_seconds: number;
    total_evaluation_seconds: number;
  };
  domains: BenchmarkDomain[];
  difficulty: BenchmarkDifficulty[];
  questions: BenchmarkQuestion[];
  failure_analysis: {
    top_reasons: { reason: string; count: number }[];
    failed_ids: string[];
    infrastructure_error_ids: string[];
  };
  hallucination_observations: {
    tested_items: number;
    appropriate_uncertainty: number;
    partial_recognition: number;
    unjustified_confident: number;
    hallucination_flags: { id: string; question: string; response_excerpt: string; score: number }[];
    overconfident_wrong_answers: number;
    overconfident_examples: { id: string; domain: string; marker: string; response_excerpt: string }[];
    note: string;
  };
  examples: { successes: BenchmarkExample[]; failures: BenchmarkExample[] };
  observations: {
    strongest_domains: { id: string; name: string }[];
    weakest_domains: { id: string; name: string }[];
  };
  limitations: string[];
  recommendations: string[];
};

export async function fetchMetrics(
  url: string,
  signal?: AbortSignal
): Promise<MetricsResponse> {
  const res = await fetch(url, { cache: "no-store", signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function fetchArchive(url: string, signal?: AbortSignal): Promise<HistoryArchive> {
  const res = await fetch(url, { cache: "no-store", signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = (await res.json()) as HistoryArchive;
  return {
    ...data,
    runs: Array.isArray(data?.runs) ? data.runs : [],
  };
}

function summarizeArchive(data: HistoryArchive): HistoryArchive {
  return {
    ...data,
    runs: data.runs.map((r) => {
      const hist = Array.isArray(r.history) ? r.history : [];
      return {
        ...r,
        history: [],
        history_steps: r.history_steps ?? hist.length,
      };
    }),
  };
}

export async function fetchBenchmarks(signal?: AbortSignal): Promise<BenchmarkSummary> {
  try {
    const res = await fetch(BENCHMARK_URL, { cache: "no-store", signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as BenchmarkSummary;
  } catch (e) {
    if (signal?.aborted) throw e;
    const res = await fetch(BENCHMARK_FALLBACK_URL, { cache: "no-store", signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as BenchmarkSummary;
  }
}

export type BenchmarkCompareModel = {
  label: string;
  checkpoint: string;
  model_version: string;
  overall: BenchmarkSummary["overall"];
  domains: BenchmarkDomain[];
};

export type BenchmarkCompare = {
  version?: number;
  generated_at?: string | null;
  baseline: BenchmarkCompareModel;
  candidate: BenchmarkCompareModel;
  // legacy keys accepted for old payloads
  v20?: BenchmarkCompareModel;
  v21?: BenchmarkCompareModel;
  domain_deltas: Array<{
    id: string; name: string;
    baseline?: { accuracy: number | null; mean_score: number | null; correct: number; partial: number; incorrect: number };
    candidate?: { accuracy: number | null; mean_score: number | null; correct: number; partial: number; incorrect: number };
    v20?: { accuracy: number | null; mean_score: number | null; correct: number; partial: number; incorrect: number };
    v21?: { accuracy: number | null; mean_score: number | null; correct: number; partial: number; incorrect: number };
    delta_accuracy: number; delta_mean_score: number;
  }>;
  question_deltas: {
    improved: Array<{ id: string; domain: string; difficulty: string; question: string; delta: number; baseline?: any; candidate?: any; v20?: any; v21?: any }>;
    regressed: Array<{ id: string; domain: string; difficulty: string; question: string; delta: number; baseline?: any; candidate?: any; v20?: any; v21?: any }>;
    unchanged_count: number; improved_count: number; regressed_count: number;
  };
  what_changed: string[];
  how_to_read: string[];
};

export function normalizeBenchmarkCompare(data: any): BenchmarkCompare | null {
  if (!data || typeof data !== "object") return null;
  const baseline = data.baseline ?? data.v20;
  const candidate = data.candidate ?? data.v21;
  if (!baseline || !candidate) return null;
  return { ...data, baseline, candidate } as BenchmarkCompare;
}

export async function fetchBenchmarkCompare(signal?: AbortSignal): Promise<BenchmarkCompare | null> {
  const tryUrls = ["/api/benchmarks/compare", "/benchmarks_compare.json"];
  for (const url of tryUrls) {
    try {
      const res = await fetch(url, { cache: "no-store", signal });
      if (!res.ok) continue;
      const data = await res.json();
      const normalized = normalizeBenchmarkCompare(data);
      if (normalized) return normalized;
    } catch (e) {
      if (signal?.aborted) throw e;
    }
  }
  return null;
}

export async function fetchHistory(
  runId?: string,
  signal?: AbortSignal
): Promise<HistoryArchive> {
  const params = new URLSearchParams();
  if (runId) {
    params.set("run", runId);
  } else {
    params.set("summary", "1");
  }
  try {
    return await fetchArchive(`${HISTORY_URL}?${params.toString()}`, signal);
  } catch (e) {
    if (signal?.aborted) throw e;
    const fallback = await fetchArchive(HISTORY_FALLBACK_URL, signal);
    if (runId) {
      return { ...fallback, runs: fallback.runs.filter((r) => r.id === runId) };
    }
    return summarizeArchive(fallback);
  }
}
