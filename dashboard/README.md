# Ticker Dashboard

Next.js (App Router) + React + uPlot live dashboard for Ticker training metrics.

```bash
npm install
npm run dev        # http://localhost:3000
npm run typecheck
npm run build
```

Point it at the local metrics API (`python serve_api.py` → `http://localhost:8000/metrics`),
or set `NEXT_PUBLIC_API_URL` at build time. You can also paste a different endpoint in
the Data source card or load a local `metrics.json` file without a server.
