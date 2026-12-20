"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Clock, Gauge } from "lucide-react";
import { api, ApiError, type EtaResponse, type Order } from "@/lib/api";
import OrderForm from "@/components/OrderForm";
import { Card, ErrorNote, PageTitle } from "@/components/ui";

export default function EtaPage() {
  const [result, setResult] = useState<EtaResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const predict = async (o: Order) => {
    setLoading(true);
    setError("");
    try {
      setResult(await api.eta(o));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Unexpected error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <PageTitle icon={<Gauge />} title="ETA predictor" subtitle="POST /predict/eta - the same build_features pipeline used in training." />
      <div className="grid gap-6 lg:grid-cols-[1fr_340px]">
        <Card><OrderForm onSubmit={predict} loading={loading} cta="Estimate delivery time" /></Card>
        <Card delay={0.1} className="flex flex-col items-center justify-center text-center">
          {error && <ErrorNote message={error} />}
          <AnimatePresence mode="wait">
            {result ? (
              <motion.div key={result.eta_minutes} initial={{ scale: 0.85, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ opacity: 0 }}>
                <Clock className="mx-auto text-accent" size={32} />
                <div className="mt-3 text-6xl font-bold tabular-nums">{Math.round(result.eta_minutes)}</div>
                <div className="text-muted">minutes</div>
                <div className="mt-4 text-sm text-muted">
                  Shown to the customer as {Math.max(5, Math.round(result.eta_minutes - 5))}-{Math.round(result.eta_minutes + 5)} min
                </div>
                <div className="mt-4 font-mono text-xs text-muted">{result.model_version}</div>
              </motion.div>
            ) : (
              !error && <p key="empty" className="text-sm text-muted">Fill in the order and press the button.</p>
            )}
          </AnimatePresence>
        </Card>
      </div>
    </div>
  );
}
