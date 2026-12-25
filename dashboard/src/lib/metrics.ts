export type EvalSample = {
  prompt: string;
  response: string;
  repetition?: number;
};

export type Metric = {
  step: number;
  train_loss: number;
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
  stage?: string | null;
  latest?: Metric | null;
  history: Metric[];
  history_steps?: number;
  partial?: boolean;
  best_val?: number | null;
  n_params?: number | null;
  gpu?: string | null;
  gpu_count?: number | null;
  n_tokens?: number | null;
  train_tokens?: number | null;
  val_tokens?: number | null;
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

// Same-origin proxy route; the upstream metrics URL stays server-side.
export const API_URL = "/api/metrics";

export async function fetchMetrics(
  url: string,
  signal?: AbortSignal
): Promise<MetricsResponse> {
  const res = await fetch(url, { cache: "no-store", signal });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
