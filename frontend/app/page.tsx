"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Activity, ArrowRight, Gauge, LayoutDashboard, MessageCircle, RefreshCw, ShieldAlert } from "lucide-react";
import { api, ApiError, type Info, type Metrics } from "@/lib/api";
import { Card, ErrorNote, PageTitle, Stat } from "@/components/ui";

const FEATURES = [
  { href: "/eta", title: "ETA predictor", text: "Minutes from order to doorstep, from the Part B regression pipeline.", icon: Gauge },
  { href: "/cancel-risk", title: "Cancel-risk checker", text: "Probability of cancellation and the cost-optimal flag.", icon: ShieldAlert },
  { href: "/support", title: "Support chat", text: "Policy answers with retrieval, refusals and guardrails.", icon: MessageCircle },
];

export default function Dashboard() {
  const [healthy, setHealthy] = useState<boolean | null>(null);
  const [info, setInfo] = useState<Info | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState("");

  // Fetch health, info and metrics; state is only set inside the promise callbacks.
  const load = () =>
    Promise.all([api.health(), api.info(), api.metrics()])
      .then(([h, i, m]) => {
        setError("");
        setHealthy(h.status === "ok");
        setInfo(i);
        setMetrics(m);
      })
      .catch((e) => {
        setHealthy(false);
        setError(e instanceof ApiError ? e.message : "Unexpected error");
      });

  useEffect(() => {
    load();
    const id = setInterval(load, 10000); // refresh the live metrics every 10 seconds
    return () => clearInterval(id);
  }, []);

  const ms = (v: number | null | undefined) => (v == null ? "-" : `${v.toFixed(1)} ms`);

  return (
    <div className="space-y-6">
      <PageTitle icon={<LayoutDashboard />} title="Dashboard" subtitle="Live status of the models served by the FastAPI backend." />
      {error && <ErrorNote message={error} />}

      <Card className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <span className="relative flex h-3 w-3">
            {healthy && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />}
            <span className={`relative inline-flex h-3 w-3 rounded-full ${healthy ? "bg-emerald-400" : healthy === false ? "bg-red-500" : "bg-zinc-500"}`} />
          </span>
          <span className="font-medium">API {healthy ? "healthy" : healthy === false ? "unreachable" : "checking..."}</span>
        </div>
        <button onClick={load} className="flex items-center gap-2 text-sm text-muted hover:text-fg">
          <RefreshCw size={14} /> Refresh
        </button>
      </Card>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card delay={0.05}><Stat label="ETA test RMSE" value={info ? `${info.eta_model.test_rmse_min.toFixed(2)} min` : "-"} hint={info?.eta_model.name} /></Card>
        <Card delay={0.1}><Stat label="Cancel threshold" value={info ? info.cancel_model.threshold.toFixed(2) : "-"} hint={info?.cancel_model.name} /></Card>
        <Card delay={0.15}><Stat label="Predictions served" value={metrics?.total_predictions ?? "-"} hint={`${metrics?.total_errors ?? 0} errors`} /></Card>
        <Card delay={0.2}>
          <Stat label="Flagged (last 100)" value={metrics ? `${(metrics.flagged_share_last_100 * 100).toFixed(0)}%` : "-"} hint="cancel-risk gauge" />
        </Card>
      </div>

      <Card delay={0.25}>
        <div className="mb-4 flex items-center gap-2 font-medium"><Activity size={16} className="text-accent" /> Latency</div>
        <div className="grid grid-cols-3 gap-4">
          <Stat label="P50" value={ms(metrics?.latency_ms.p50)} />
          <Stat label="P95" value={ms(metrics?.latency_ms.p95)} />
          <Stat label="P99" value={ms(metrics?.latency_ms.p99)} />
        </div>
      </Card>

      <div className="grid gap-4 md:grid-cols-3">
        {FEATURES.map(({ href, title, text, icon: Icon }, i) => (
          <motion.div key={href} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 + i * 0.08 }} whileHover={{ y: -4 }}>
            <Link href={href} className="glass group block h-full p-6">
              <Icon className="text-accent" />
              <div className="mt-3 font-semibold">{title}</div>
              <p className="mt-1 text-sm text-muted">{text}</p>
              <span className="mt-4 inline-flex items-center gap-1 text-sm text-accent">
                Open <ArrowRight size={14} className="transition group-hover:translate-x-1" />
              </span>
            </Link>
          </motion.div>
        ))}
      </div>
    </div>
  );
}
