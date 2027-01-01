// RL-stage API client: fully independent of the SFT/pretrain metrics feed.
// The upstream exposes the same MetricsResponse shape, so the fetch helpers
// are mirrored here with a separate URL constant so the two pages never share
// polling state, caches, or partial-history merging logic.
import type { MetricsResponse } from "@/lib/metrics";

export const RL_API_URL = "/api/metrics";

export async function fetchRLMetrics(
  url: string = RL_API_URL,
  signal?: AbortSignal
): Promise<MetricsResponse> {
  const res = await fetch(url, { cache: "no-store", signal });
  if (!res.ok) {
    throw new Error(`RL metrics fetch failed: ${res.status}`);
  }
  return (await res.json()) as MetricsResponse;
}
