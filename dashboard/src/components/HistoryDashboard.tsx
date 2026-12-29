"use client";
import { useEffect, useMemo, useState } from "react";
import {
  fetchHistory,
  type HistoryArchive,
  type HistoryRun,
} from "@/lib/metrics";
import { compact, errorText, nf } from "@/lib/format";
import RunView from "@/components/RunView";

export default function HistoryDashboard() {
  const [archive, setArchive] = useState<HistoryArchive | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedRun, setSelectedRun] = useState<HistoryRun | null>(null);
  const [smoothing, setSmoothing] = useState(0);
  const [logScale, setLogScale] = useState(false);

  useEffect(() => {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    let inFlight = false;
    let ctrl: AbortController | null = null;
    const load = () => {
      if (document.hidden || inFlight) return;
      inFlight = true;
      const current = new AbortController();
      ctrl = current;
      const timeout = window.setTimeout(() => current.abort(), 15000);
      fetchHistory(undefined, current.signal)
        .then((next) => {
          if (cancelled) return;
          setArchive(next);
          setError(null);
          setSelectedId((prev) => {
            if (prev && next.runs.some((r) => r.id === prev)) return prev;
            return next.runs.length ? next.runs[next.runs.length - 1].id : null;
          });
        })
        .catch((e: unknown) => {
          if (!cancelled) setError(errorText(e, "history fetch failed"));
        })
        .finally(() => {
          inFlight = false;
          window.clearTimeout(timeout);
        });
    };
    load();
    const timer = window.setInterval(load, 5000);
    const onVisibility = () => {
      if (!document.hidden) load();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
      ctrl?.abort();
    };
  }, [reloadKey]);

  const runs = useMemo(() => archive?.runs ?? [], [archive]);
  const summaryRun = useMemo(() => {
    if (!runs.length) return null;
    return runs.find((r) => r.id === selectedId) ?? runs[runs.length - 1];
  }, [runs, selectedId]);

  const summaryKey = summaryRun
    ? `${summaryRun.id}|${summaryRun.archived_at ?? ""}|${summaryRun.step ?? ""}|${summaryRun.history_steps ?? ""}`
    : "";

  useEffect(() => {
    if (!summaryRun) {
      setSelectedRun(null);
      return;
    }
    const id = summaryRun.id;
    let cancelled = false;
    const ctrl = new AbortController();
    const timeout = window.setTimeout(() => ctrl.abort(), 15000);
    fetchHistory(id, ctrl.signal)
      .then((next) => {
        if (cancelled) return;
        const full = next.runs.find((r) => r.id === id) ?? next.runs[0] ?? null;
        setSelectedRun(full);
      })
      .catch(() => {
        // Keep the previous view; the summary stays visible.
      })
      .finally(() => {
        window.clearTimeout(timeout);
      });
    return () => {
      cancelled = true;
      window.clearTimeout(timeout);
      ctrl.abort();
    };
    // summaryKey changes when the selected run's archive entry updates.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [summaryKey]);

  const run = useMemo(() => {
    if (!summaryRun) return null;
    if (selectedRun && selectedRun.id === summaryRun.id) {
      return { ...summaryRun, ...selectedRun };
    }
    return summaryRun;
  }, [summaryRun, selectedRun]);

  const history = useMemo(() => run?.history ?? [], [run]);
  const latest = run?.latest ?? null;
  const modelName = run?.model || archive?.runs?.[0]?.model || "Ticker";
  const runSteps = (r: HistoryRun) =>
    r.history_steps ?? r.history?.length ?? 0;

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand brand-link" href="/">
            <span className="status-dot done" />
            <span>{modelName}</span>
          </a>

          <nav className="nav">
            <a href="/">live</a>
            <a href="/benchmarks">benchmarks</a>
            <a href="/history" className="active">
              history
            </a>
          </nav>

          <div className="topmeta">
            <div className="meta">
              <span className="k">runs</span>
              <span className="v">{runs.length}</span>
            </div>
            <div className="meta">
              <span className="k">archived steps</span>
              <span className="v">
                {compact(runs.reduce((acc, r) => acc + runSteps(r), 0))}
              </span>
            </div>
            <div className="meta">
              <span className="k">source</span>
              <span className="v">archive</span>
            </div>
          </div>
        </div>
      </header>

      <main className="main">
        <div className="section-head">
          <h2>Training history</h2>
          <span className="sub">
            Archived completed runs · independent of the live metrics feed
          </span>
        </div>

        {error && (
          <div className="warn-bar">
            <span className="warn-dot" />
            Can&apos;t load the history archive ({error}).
            <button
              type="button"
              className="retry-btn"
              onClick={() => setReloadKey((k) => k + 1)}
            >
              retry
            </button>
          </div>
        )}

        {!archive && !error && (
          <div className="empty-card">
            <div className="empty-title">loading history</div>
            <div className="empty-sub">Reading archived training runs.</div>
          </div>
        )}

        {archive && runs.length === 0 && (
          <div className="empty-card">
            <div className="empty-title">no archived runs yet</div>
            <div className="empty-sub">
              Completed stages will appear here after they are archived.
            </div>
          </div>
        )}

        {run && (
          <>
            <div className="history-tabs" role="tablist" aria-label="Archived training runs">
              {runs.map((r) => {
                const rLatest =
                  r.latest ?? r.history?.[r.history.length - 1] ?? null;
                const active = r.id === run.id;
                return (
                  <button
                    key={r.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    className={"history-tab" + (active ? " active" : "")}
                    onClick={() => setSelectedId(r.id)}
                  >
                    <span className="tab-name">
                      {r.label || r.stage || r.id}
                      <span className="tab-step">
                        {runSteps(r)} steps
                      </span>
                    </span>
                    <span className="tab-meta">
                      best val {nf(r.best_val, 3)} · final train{" "}
                      {nf(rLatest?.train_loss, 3)}
                    </span>
                  </button>
                );
              })}
            </div>

            <RunView
              variant="history"
              run={run}
              latest={latest}
              history={history}
              smoothing={smoothing}
              logScale={logScale}
              onSmoothing={setSmoothing}
              onLogScale={setLogScale}
            />
          </>
        )}
      </main>

      <div className="footer-note">
        live archive · refreshes automatically · full run loaded on select
      </div>
    </div>
  );
}
