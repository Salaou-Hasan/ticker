"use client";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { API_URL, fetchMetrics, type MetricsResponse } from "@/lib/metrics";
import { statusClassOf } from "@/lib/charts";
import { errorText, formatDuration, nf } from "@/lib/format";
import RunView from "@/components/RunView";

type InstallPromptEvent = Event & {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
};

export default function Dashboard() {
  const [data, setData] = useState<MetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [smoothing, setSmoothing] = useState(0);
  const [logScale, setLogScale] = useState(false);
  const [tab, setTab] = useState("overview");
  const [utc, setUtc] = useState("");
  const [installPrompt, setInstallPrompt] = useState<InstallPromptEvent | null>(null);
  const [isStandalone, setIsStandalone] = useState(false);
  const [isMobile, setIsMobile] = useState(false);

  const inFlightRef = useRef<AbortController | null>(null);
  const lastStepRef = useRef(0);
  const identityRef = useRef<string | null>(null);
  const loadRef = useRef<() => Promise<void>>(async () => {});

  const load = useCallback(async () => {
    if (inFlightRef.current) return;
    let url = API_URL;
    if (lastStepRef.current > 0) {
      url += "?since=" + lastStepRef.current;
    }
    const ctrl = new AbortController();
    inFlightRef.current = ctrl;
    const timeout = window.setTimeout(() => ctrl.abort(), 15000);
    try {
      const d = await fetchMetrics(url, ctrl.signal);
      if (inFlightRef.current !== ctrl) return;
      const identity = `${d.stage ?? ""}|${d.run_id ?? d.model_version ?? ""}`;
      if (d.partial) {
        const changedStage = identityRef.current !== null && identityRef.current !== identity;
        if (
          lastStepRef.current > 0 &&
          (changedStage || (d.latest?.step ?? 0) < lastStepRef.current)
        ) {
          // Stage or run changed, or metrics went backwards: reload full history.
          lastStepRef.current = 0;
          identityRef.current = null;
          inFlightRef.current = null;
          window.setTimeout(() => {
            void loadRef.current();
          }, 30);
          return;
        }
        setData((prev) => {
          const merged = prev ? prev.history.slice() : [];
          for (const m of d.history ?? []) {
            const tail = merged[merged.length - 1];
            if (tail && tail.step === m.step) merged[merged.length - 1] = m;
            else if (!tail || m.step > tail.step) merged.push(m);
          }
          return { ...d, history: merged, partial: undefined };
        });
      } else {
        setData({ ...d, history: d.history ?? [] });
      }
      identityRef.current = identity;
      const latestStep = d.latest?.step ?? d.step;
      if (typeof latestStep === "number") lastStepRef.current = latestStep;
      setError(null);
    } catch (e: unknown) {
      if (inFlightRef.current === ctrl) {
        setError(errorText(e, "fetch failed"));
      }
    } finally {
      window.clearTimeout(timeout);
      if (inFlightRef.current === ctrl) inFlightRef.current = null;
    }
  }, []);

  useEffect(() => {
    loadRef.current = load;
  }, [load]);

  // Poll once per second, pausing while the tab is hidden.
  useEffect(() => {
    let timer: number | undefined;

    const arm = () => {
      if (timer) window.clearInterval(timer);
      timer = undefined;
      if (!document.hidden) {
        timer = window.setInterval(() => {
          if (!document.hidden) void load();
        }, 1000);
      }
    };

    const onVisibility = () => {
      arm();
      if (!document.hidden) void load();
    };

    void load();
    arm();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      if (timer) window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
      const ctrl = inFlightRef.current;
      inFlightRef.current = null;
      ctrl?.abort();
    };
  }, [load]);

  useEffect(() => {
    const tick = () => setUtc(new Date().toISOString().slice(11, 19) + " UTC");
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const mobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || window.matchMedia("(max-width: 700px)").matches;
    setIsMobile(mobile);
    const standalone =
      window.matchMedia("(display-mode: standalone)").matches ||
      (navigator as Navigator & { standalone?: boolean }).standalone === true;
    setIsStandalone(standalone);

    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }

    const onBeforeInstall = (e: Event) => {
      e.preventDefault();
      setInstallPrompt(e as InstallPromptEvent);
    };
    const onInstalled = () => {
      setInstallPrompt(null);
      setIsStandalone(true);
    };
    window.addEventListener("beforeinstallprompt", onBeforeInstall);
    window.addEventListener("appinstalled", onInstalled);
    return () => {
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
      window.removeEventListener("appinstalled", onInstalled);
    };
  }, []);

  const history = useMemo(() => data?.history ?? [], [data]);
  const latest = data?.latest ?? null;
  const samples = data?.samples ?? [];
  const modelName = data?.model || "Ticker";
  const status = data?.status ?? (error ? "error" : "idle");
  const statusClass = statusClassOf(status, Boolean(data), error);
  const latestStep = latest?.step ?? data?.step ?? null;
  const isRL =
    latest?.stage === "rl_grpo" ||
    latest?.reward_mean != null ||
    history.some((m) => m.stage === "rl_grpo" || m.reward_mean != null);

  // ETA: remaining steps x average observed step time.
  const totalSteps = data?.total_steps ?? null;
  const currentStep = latestStep ?? data?.step ?? null;
  const remainingSteps =
    totalSteps != null && currentStep != null
      ? Math.max(0, totalSteps - currentStep)
      : null;
  const recentStepTimes = history
    .slice(-5)
    .map((m) => m.step_time)
    .filter((v): v is number => typeof v === "number" && v > 0);
  const avgStepTime =
    recentStepTimes.length > 0
      ? recentStepTimes.reduce((a, b) => a + b, 0) / recentStepTimes.length
      : null;
  const etaSeconds =
    remainingSteps != null && avgStepTime != null
      ? remainingSteps * avgStepTime
      : null;
  const etaLabel =
    etaSeconds != null ? `≈ ${formatDuration(etaSeconds)}` : null;

  function go(id: string) {
    setTab(id);
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  const tabs = [
    { id: "overview", label: "overview" },
    { id: "metrics", label: "metrics" },
    ...(isRL ? [{ id: "rl", label: "RL" }] : []),
    { id: "steps", label: "steps" },
  ];

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand" onClick={() => go("overview")}>
            <span className={`status-dot ${statusClass}`} />
            <span>{modelName}</span>
          </div>

          <nav className="nav">
            {tabs.map((t) => (
              <a
                key={t.id}
                href={`#${t.id}`}
                className={tab === t.id ? "active" : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  go(t.id);
                }}
              >
                {t.label}
              </a>
            ))}
            <a href="/benchmarks">benchmarks</a>
            <a href="/history">history</a>
            {samples.length > 0 && (
              <a
                href="#samples"
                className={tab === "samples" ? "active" : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  go("samples");
                }}
              >
                samples
              </a>
            )}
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
                {latestStep ?? "—"} / {data?.total_steps ?? "—"}
              </span>
            </div>
            {etaLabel && (
              <div className="meta">
                <span className="k">eta</span>
                <span className="v">{etaLabel}</span>
              </div>
            )}
            <div className="meta">
              <span className="k">best val</span>
              <span className="v">{nf(data?.best_val, 3)}</span>
            </div>
            <div className="meta">
              <span className="k">utc</span>
              <span className="v">{utc}</span>
            </div>
          </div>
        </div>
      </header>

      <main className="main">
        <div id="overview" className="anchor" />

        {isMobile && !isStandalone && installPrompt && (
          <div className="install-bar">
            <div className="install-copy">
              <span className="install-title">Install Ticker</span>
              <span className="install-sub">Add to your home screen for a full app experience.</span>
            </div>
            <button
              type="button"
              className="install-btn"
              onClick={async () => {
                try {
                  installPrompt.prompt();
                  await installPrompt.userChoice;
                } catch {
                  // ignore
                } finally {
                  setInstallPrompt(null);
                }
              }}
            >
              Install
            </button>
          </div>
        )}

        {error && data && (
          <div className="warn-bar">
            <span className="warn-dot" />
            Can&apos;t reach the metrics endpoint ({error}). Showing the last data.
            Retrying every second.
          </div>
        )}

        {!data ? (
          <div className="empty-card">
            <div className="empty-title">waiting for metrics</div>
            <div className="empty-sub">
              The dashboard updates automatically once training is live.
              {error && <div className="err">{error}</div>}
            </div>
          </div>
        ) : (
          <RunView
            variant="live"
            run={data}
            latest={latest}
            history={history}
            smoothing={smoothing}
            logScale={logScale}
            onSmoothing={setSmoothing}
            onLogScale={setLogScale}
          />
        )}
      </main>

      <div className="footer-note">
        polling every 1s · new steps only · live from the training loop
      </div>
    </div>
  );
}
