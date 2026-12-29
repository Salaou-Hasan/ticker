const METRICS_UPSTREAM = (
  process.env.METRICS_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000/metrics"
).trim();

function benchmarkCompareUpstreamUrl(): string {
  if (process.env.BENCHMARK_COMPARE_API_URL) return process.env.BENCHMARK_COMPARE_API_URL.trim();
  try {
    const url = new URL(METRICS_UPSTREAM);
    if (url.pathname.endsWith("/metrics")) {
      url.pathname = url.pathname.slice(0, -"/metrics".length) + "/benchmarks/compare";
    } else {
      url.pathname = "/benchmarks/compare";
    }
    url.search = "";
    url.hash = "";
    return url.toString();
  } catch {
    return METRICS_UPSTREAM;
  }
}

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const res = await fetch(benchmarkCompareUpstreamUrl(), {
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const body = await res.text();
    JSON.parse(body);
    return new Response(body, {
      status: 200,
      headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" },
    });
  } catch {
    return Response.json({ available: false, error: "benchmark compare upstream unavailable" }, { status: 502, headers: { "Cache-Control": "no-store" } });
  }
}
