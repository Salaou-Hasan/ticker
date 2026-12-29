const UPSTREAM = (
  process.env.METRICS_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000/metrics"
).trim();

const ATTEMPT_TIMEOUT_MS = 4000;
const ATTEMPTS = 2;
const MAX_CACHE_ENTRIES = 32;
const responseCache = new Map<string, string>();

function cachePut(key: string, body: string) {
  responseCache.delete(key);
  responseCache.set(key, body);
  while (responseCache.size > MAX_CACHE_ENTRIES) {
    const oldest = responseCache.keys().next().value;
    if (oldest === undefined) break;
    responseCache.delete(oldest);
  }
}

async function fetchUpstream(url: URL): Promise<{ status: number; body: string }> {
  let lastError: unknown;
  const token = (process.env.API_AUTH_TOKEN || process.env.METRICS_API_TOKEN || "").trim();
  for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
    try {
      const headers: Record<string, string> = { "Accept": "application/json" };
      if (token) headers["Authorization"] = `Bearer ${token}`;
      const res = await fetch(url, {
        cache: "no-store",
        headers,
        signal: AbortSignal.timeout(ATTEMPT_TIMEOUT_MS),
      });
      const body = await res.text();
      return { status: res.status, body };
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
    upstream = new URL(UPSTREAM);
  } catch {
    return Response.json(
      { error: "metrics upstream is not configured" },
      { status: 500, headers: { "Cache-Control": "no-store" } }
    );
  }

  const requestUrl = new URL(request.url);
  for (const key of ["since"]) {
    const value = requestUrl.searchParams.get(key);
    if (value !== null) upstream.searchParams.set(key, value);
  }
  const cacheKey = upstream.toString();

  try {
    const { status, body } = await fetchUpstream(upstream);
    if (status === 200) {
      JSON.parse(body);
      cachePut(cacheKey, body);
    }
    return new Response(body, {
      status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    });
  } catch {
    const cached = responseCache.get(cacheKey);
    if (cached !== undefined) {
      return new Response(cached, {
        status: 200,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store",
          "X-Metrics-Stale": "1",
        },
      });
    }
    return Response.json(
      { error: "metrics upstream unavailable" },
      { status: 502, headers: { "Cache-Control": "no-store" } }
    );
  }
}
