const UPSTREAM = (
  process.env.METRICS_API_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000/metrics"
).trim();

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
  for (const [key, value] of requestUrl.searchParams) {
    upstream.searchParams.set(key, value);
  }

  try {
    const res = await fetch(upstream, {
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
    });
    const body = await res.text();
    return new Response(body, {
      status: res.status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    });
  } catch {
    return Response.json(
      { error: "metrics upstream unavailable" },
      { status: 502, headers: { "Cache-Control": "no-store" } }
    );
  }
}
