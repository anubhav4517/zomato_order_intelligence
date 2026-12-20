"use client";

import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Cpu, HeartPulse, Info as InfoIcon } from "lucide-react";
import { api, ApiError, type Info } from "@/lib/api";
import { Card, ErrorNote, PageTitle } from "@/components/ui";

export default function InfoPage() {
  const [info, setInfo] = useState<Info | null>(null);
  const [health, setHealth] = useState<string>("checking...");
  const [error, setError] = useState("");
  const [infoError, setInfoError] = useState("");

  useEffect(() => {
    let cancelled = false;

    api
      .health()
      .then((h) => {
        if (!cancelled) setHealth(h.status);
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        // An ApiError means the server responded with an error; anything else means it couldn't be reached.
        setHealth(e instanceof ApiError ? "error" : "unreachable");
      });

    api
      .info()
      .then((data) => {
        if (!cancelled) {
          setInfo(data);
          setInfoError("");
        }
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        setInfoError(
          e instanceof ApiError
            ? e.message
            : "Could not load model info. Please try again."
        );
      });

    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="space-y-6">
      <PageTitle icon={<InfoIcon />} title="Model info" subtitle="GET /info and GET /health" />
      {infoError && <ErrorNote message={infoError} />}
      <Card className="flex items-center gap-3">
        <HeartPulse className={health === "ok" ? "text-emerald-400" : "text-red-400"} />
        <span>/health: <code className="font-mono">{JSON.stringify({ status: health })}</code></span>
      </Card>
      {info && (
        <>
          <div className="grid gap-6 md:grid-cols-2">
            <ModelCard title="ETA model" rows={[["name", info.eta_model.name], ["version", info.eta_model.version], ["file", info.eta_model.file], ["test RMSE", `${info.eta_model.test_rmse_min.toFixed(3)} min`]]} />
            <ModelCard title="Cancel-risk model" rows={[["name", info.cancel_model.name], ["version", info.cancel_model.version], ["file", info.cancel_model.file], ["threshold", info.cancel_model.threshold.toFixed(2)]]} />
          </div>
          <Card delay={0.15}>
            <div className="mb-3 font-medium">Request fields</div>
            <Chips items={info.request_features} />
            <div className="mb-3 mt-5 font-medium">Model features after build_features</div>
            <Chips items={[...info.model_features.numeric, ...info.model_features.categorical]} />
          </Card>
          <Card delay={0.2} className="flex items-center gap-3 text-sm">
            <Cpu className="text-accent" /> Assistant LLM: <code className="font-mono">{info.assistant.llm_model}</code> (backend setting: {info.assistant.llm_backend_setting})
          </Card>
        </>
      )}
    </div>
  );
}

function ModelCard({ title, rows }: { title: string; rows: [string, string][] }) {
  return (
    <Card delay={0.05}>
      <div className="mb-4 font-semibold">{title}</div>
      <dl className="space-y-2 text-sm">
        {rows.map(([k, v]) => (
          <div key={k} className="flex justify-between gap-4 border-b border-white/5 pb-2">
            <dt className="text-muted">{k}</dt>
            <dd className="break-all text-right font-mono">{v}</dd>
          </div>
        ))}
      </dl>
    </Card>
  );
}

function Chips({ items }: { items: string[] }) {
  return (
    <div className="flex flex-wrap gap-2">
      {items.map((f, i) => (
        <motion.span key={f} initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} transition={{ delay: i * 0.02 }} className="rounded-full bg-white/5 px-3 py-1 font-mono text-xs ring-1 ring-white/10">
          {f}
        </motion.span>
      ))}
    </div>
  );
}