# Ticker Dashboard

Next.js (App Router) + React + uPlot live dashboard for Ticker training metrics.

```bash
npm install
npm run dev        # http://localhost:3000
npm run typecheck
npm run build
```

The browser polls the same-origin `/api/metrics` route, which proxies the upstream
metrics API server-side. Set `METRICS_API_URL` (defaults to
`http://127.0.0.1:8000/metrics`) to point it at the local `python serve_api.py`
or a public tunnel; the upstream URL is never exposed to the browser.
