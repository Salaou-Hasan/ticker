const METRICS_UPSTREAM = (
  process.env.METRICS_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000/metrics"
).trim();

function benchmarkUpstreamUrl(): string {
  if (process.env.BENCHMARK_API_URL) return process.env.BENCHMARK_API_URL.trim();
  try {
    const url = new URL(METRICS_UPSTREAM);
    if (url.pathname.endsWith("/metrics")) {
      url.pathname = url.pathname.slice(0, -"/metrics".length) + "/benchmarks";
    } else {
      url.pathname = "/benchmarks";
    }
    url.search = "";
    url.hash = "";
    return url.toString();
  } catch {
    return METRICS_UPSTREAM;
  }
}

const MAX_CACHE_ENTRIES = 8;
const cache = new Map<string, string>();

function cachePut(key: string, body: string) {
  cache.delete(key);
  cache.set(key, body);
  while (cache.size > MAX_CACHE_ENTRIES) {
    const oldest = cache.keys().next().value;
    if (oldest === undefined) break;
    cache.delete(oldest);
  }
}

async function fetchUpstream(
  url: URL,
  attempts: number,
  timeoutMs: number
): Promise<string> {
  let lastError: unknown;
  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      const token = (process.env.API_AUTH_TOKEN || process.env.METRICS_API_TOKEN || "").trim();
      const headers: Record<string, string> = { "Accept": "application/json" };
      if (token) headers["Authorization"] = `Bearer ${token}`;
      const res = await fetch(url, {
        cache: "no-store",
        headers,
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const body = await res.text();
      JSON.parse(body);
      return body;
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError;
}

export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  let upstream: URL;
  try {
    upstream = new URL(benchmarkUpstreamUrl());
  } catch {
    return Response.json(
      { error: "benchmark upstream is not configured" },
      { status: 500, headers: { "Cache-Control": "no-store" } }
    );
  }

  const requestUrl = new URL(request.url);
  for (const key of ['results', 'questions']) {
    const value = requestUrl.searchParams.get(key);
    if (value !== null) upstream.searchParams.set(key, value);
  }
  const cacheKey = upstream.toString();
  const heavy =
    upstream.searchParams.has("results") ||
    upstream.searchParams.has("questions");

  try {
    const body = await fetchUpstream(upstream, heavy ? 1 : 2, heavy ? 12000 : 6000);
    cachePut(cacheKey, body);
    return new Response(body, {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    });
  } catch {
    const cached = cache.get(cacheKey);
    if (cached !== undefined) {
      return new Response(cached, {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store",
          "X-Benchmarks-Stale": "1",
        },
      });
    }
    return Response.json(
      { error: "benchmark upstream unavailable" },
      { status: 502, headers: { "Cache-Control": "no-store" } }
    );
  }
}
