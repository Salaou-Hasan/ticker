export function errorText(e: unknown, fallback: string): string {
  if (e instanceof Error) {
    return e.name === "AbortError" ? "timeout" : e.message || fallback;
  }
  return fallback;
}

export const nf = (v: number | null | undefined, d = 3): string =>
  v == null || Number.isNaN(v) ? "—" : v.toFixed(d);

export const compact = (v: number | null | undefined): string => {
  if (v == null || Number.isNaN(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
  return v.toFixed(0);
};

export const sci = (v: number | null | undefined): string =>
  v == null || Number.isNaN(v) ? "—" : v.toExponential(2);

export const formatDuration = (seconds: number | null | undefined): string => {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "—";
  const total = Math.round(seconds);
  if (total < 60) return `${total} s`;
  const h = Math.floor(total / 3600);
  const m = Math.round((total % 3600) / 60);
  if (h > 0) return `${h} h ${m} min`;
  return `${m} min`;
};

export function fmtTick(v: number): string {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e6) return (v / 1e6).toFixed(1) + "M";
  if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toExponential(1);
}

export function smoothData(
  data: (number | null)[],
  smoothing: number
): (number | null)[] {
  if (!smoothing || smoothing <= 0) return data.slice();
  const beta = Math.min(0.95, smoothing * 0.9);
  const out: (number | null)[] = [];
  let ema: number | null = null;
  for (const v of data) {
    if (v == null || Number.isNaN(v)) {
      out.push(null);
      continue;
    }
    ema = ema == null ? v : beta * ema + (1 - beta) * v;
    out.push(ema);
  }
  return out;
}

export function lastAndDelta(arr: (number | null | undefined)[]): {
  last: number | null;
  prev: number | null;
} {
  let last: number | null = null;
  let prev: number | null = null;
  for (let i = arr.length - 1; i >= 0; i--) {
    const v = arr[i];
    if (v == null || Number.isNaN(v)) continue;
    if (last == null) last = v;
    else {
      prev = v;
      break;
    }
  }
  return { last, prev };
}
