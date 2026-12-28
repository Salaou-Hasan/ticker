export type EvalSample = {
  prompt: string;
  response: string;
  repetition?: number;
};

export type Metric = {
  step: number;
  train_loss: number;
  train_loss_chat?: number | null;
  train_loss_prose?: number | null;
  val_loss: number | null;
  val_loss_chat?: number | null;
  val_loss_prose?: number | null;
  avg_repetition?: number | null;
  lr: number;
  grad_norm: number;
  step_time: number;
  tokens_per_sec: number;
  gpu_mem_gb: number;
  gpu_mem_gb_all?: number[];
  tokens_seen?: number | null;
  tokens_remaining?: number | null;
};

export type MetricsResponse = {
  status: string;
  model?: string | null;
  model_version?: string | null;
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

// Same-origin proxy route; the upstream metrics URL stays server-side.
export const API_URL = "/api/metrics";
export const HISTORY_URL = "/history.json";

export async function fetchMetrics(
  url: string,
  signal?: AbortSignal
): Promise<MetricsResponse> {
  const res = await fetch(url, { cache: "no-store", signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchHistory(
  signal?: AbortSignal
): Promise<HistoryArchive> {
  const res = await fetch(HISTORY_URL, { cache: "no-store", signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = (await res.json()) as HistoryArchive;
  return {
    ...data,
    runs: Array.isArray(data?.runs) ? data.runs : [],
  };
}
