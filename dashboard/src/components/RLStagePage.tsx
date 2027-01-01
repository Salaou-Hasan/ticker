"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { fetchRLMetrics } from "@/lib/rl";
import { errorText } from "@/lib/format";
import { statusClassOf } from "@/lib/charts";
import type { MetricsResponse } from "@/lib/metrics";
import RLDashboard from "@/components/RLDashboard";

export default function RLStagePage() {
  const [data, setData] = useState<MetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [smoothing, setSmoothing] = useState(0);
  const [reloadKey, setReloadKey] = useState(0);
  const [utc, setUtc] = useState("");

  const ctrlRef = useRef<AbortController | null>(null);

  const load = useCallback(async () => {
    if (ctrlRef.current) return;
    const ctrl = new AbortController();
    ctrlRef.current = ctrl;
    const timeout = window.setTimeout(() => ctrl.abort(), 15000);
    try {
      const d = await fetchRLMetrics("/api/metrics", ctrl.signal);
      setData(d);
      setError(null);
    } catch (e) {
      setError(errorText(e, "RL metrics fetch failed"));
    } finally {
      window.clearTimeout(timeout);
      if (ctrlRef.current === ctrl) ctrlRef.current = null;
    }
  }, []);

  useEffect(() => {
    void load();
    let timer: number | undefined;
    const arm = () => {
      if (timer) window.clearInterval(timer);
      timer = undefined;
      if (!document.hidden) {
        timer = window.setInterval(() => {
          if (!document.hidden) void load();
        }, 5000);
      }
    };
    const onVisibility = () => {
      arm();
      if (!document.hidden) void load();
    };
    arm();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      if (timer) window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
      ctrlRef.current?.abort();
      ctrlRef.current = null;
    };
  }, [load, reloadKey]);

  useEffect(() => {
    const tick = () => setUtc(new Date().toISOString().slice(11, 19) + " UTC");
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, []);

  const history = useMemo(() => data?.history ?? [], [data]);
  const latest = data?.latest ?? null;
  const status = data?.status ?? (error ? "error" : "idle");
  const statusClass = statusClassOf(status, Boolean(data), error);
  const latestStep = latest?.step ?? data?.step ?? null;
  const totalSteps =
    data?.total_steps ?? latest?.total_steps ?? (history.length || null);
  const isRL =
    latest?.stage === "rl_grpo" ||
    latest?.reward_mean != null ||
    history.some((m) => m.stage === "rl_grpo" || m.reward_mean != null);

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand brand-link" href="/rl">
            <span className={`status-dot ${statusClass}`} />
            <span>Ticker · RL</span>
          </a>

          <nav className="nav">
            <a href="/">live</a>
            <a href="/benchmarks">benchmarks</a>
            <a href="/rl" className="active">RL</a>
            <a href="/history">history</a>
          </nav>

          <div className="topmeta">
            <div className="meta">
              <span className="k">status</span>
              <span className="v">
                <span className={`inline-dot ${statusClass}`} />
                {status}
              </span>
            </div>
            <div className="meta">
              <span className="k">step</span>
              <span className="v">
                {latestStep ?? "—"} / {totalSteps ?? "—"}
              </span>
            </div>
            <div className="meta">
              <span className="k">stage</span>
              <span className="v">{data?.stage ?? "—"}</span>
            </div>
            <div className="meta">
              <span className="k">utc</span>
              <span className="v">{utc}</span>
            </div>
          </div>
        </div>
      </header>

      <main className="main">
        <div className="section-head">
          <h2>Reinforcement learning · V23 GRPO</h2>
          <span className="sub">
            Independent RL feed · verifier rewards, graded penalties, and rollout samples
          </span>
        </div>

        {error && (
          <div className="warn-bar">
            <span className="warn-dot" />
            Can't load RL metrics ({error}).
            <button
              type="button"
              className="retry-btn"
              onClick={() => {
                ctrlRef.current?.abort();
                ctrlRef.current = null;
                setReloadKey((k) => k + 1);
              }}
            >
              retry
            </button>
          </div>
        )}

        {!data ? (
          <div className="empty-card">
            <div className="empty-title">waiting for RL metrics</div>
            <div className="empty-sub">
              The RL page polls its own metrics feed independently of the SFT/pretrain
              live section.
              {error && <div className="err">{error}</div>}
            </div>
          </div>
        ) : !isRL ? (
          <div className="empty-card">
            <div className="empty-title">no RL stage data in the current feed</div>
            <div className="empty-sub">
              The metrics endpoint currently serves
              {" "}
              <code>
                {data.model_version ?? "?"} · {data.stage ?? "?"}
              </code>
              . RL panels appear once a GRPO run is the active feed.
            </div>
          </div>
        ) : (
          <>
            <div className="controls">
              <label className="slider">
                <span className="sl-label">smoothing</span>
                <input
                  type="range"
                  min="0"
                  max="0.95"
                  step="0.05"
                  value={smoothing}
                  onChange={(e) => setSmoothing(Number(e.target.value))}
                />
                <span className="sl-val">
                  {smoothing > 0
                    ? Math.round((smoothing / 0.95) * 100) + "%"
                    : "off"}
                </span>
              </label>
              <span className="steps-note">
                showing {history.length} RL steps
              </span>
            </div>

            <RLDashboard
              history={history}
              latest={latest}
              smoothing={smoothing}
            />
          </>
        )}
      </main>

      <div className="footer-note">
        RL page polls every 5s · independent of the live SFT/pretrain feed
      </div>
    </div>
  );
}
