"use client";

import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { CheckCircle2, PhoneCall, ShieldAlert } from "lucide-react";
import { api, ApiError, type CancelResponse, type Order } from "@/lib/api";
import OrderForm from "@/components/OrderForm";
import { Card, ErrorNote, PageTitle } from "@/components/ui";

// Bands from the Part E human-oversight policy (high band starts at 0.89 in reports/partE_*.md).
function action(p: number, threshold: number) {
  if (p >= 0.89) return { label: "Human support call", icon: PhoneCall, color: "text-red-400" };
  if (p >= threshold) return { label: "Send a confirmation message", icon: ShieldAlert, color: "text-amber-300" };
  return { label: "No action needed", icon: CheckCircle2, color: "text-emerald-400" };
}

const GENERIC_ERROR = "Something went wrong. Please try again later.";

export default function CancelRiskPage() {
  const [result, setResult] = useState<CancelResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  // Ignores responses that arrive after the page is left, and only the latest request may update the result.
  const mounted = useRef(true);
  const latestRequest = useRef(0);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const check = async (o: Order) => {
    const requestId = ++latestRequest.current;
    setLoading(true);
    setError("");
    try {
      const res = await api.cancel(o);
      if (!mounted.current || requestId !== latestRequest.current) return;
      setResult(res);
    } catch (e: unknown) {
      if (!mounted.current || requestId !== latestRequest.current) return;
      setError(e instanceof ApiError ? e.message : GENERIC_ERROR);
    } finally {
      if (mounted.current && requestId === latestRequest.current) setLoading(false);
    }
  };

  const pct = result ? result.cancel_probability * 100 : 0;
  const a = result ? action(result.cancel_probability, result.threshold) : null;

  return (
    <div>
      <PageTitle icon={<ShieldAlert />} title="Cancel-risk checker" subtitle="POST /predict/cancel-risk - flag uses the cost-optimal threshold saved in Part B." />
      <div className="grid gap-6 lg:grid-cols-[1fr_340px]">
        <Card><OrderForm onSubmit={check} loading={loading} cta="Check cancellation risk" /></Card>
        <Card delay={0.1}>
          {error && <ErrorNote message={error} />}
          <AnimatePresence mode="wait">
            {result && a ? (
              <motion.div key={result.cancel_probability} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="space-y-5">
                <div className="text-sm text-muted">Cancellation probability</div>
                <div className="text-5xl font-bold tabular-nums">{pct.toFixed(1)}%</div>
                <div className="relative h-3 overflow-hidden rounded-full bg-white/10">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.min(pct, 100)}%` }}
                    transition={{ duration: 0.8, ease: "easeOut" }}
                    className="h-full rounded-full bg-gradient-to-r from-emerald-400 via-amber-300 to-[#e23744]"
                  />
                  <div className="absolute top-0 h-full w-0.5 bg-white" style={{ left: `${result.threshold * 100}%` }} title="threshold" />
                </div>
                <div className="text-xs text-muted">White marker = threshold {result.threshold.toFixed(2)}</div>
                <div className={`flex items-center gap-2 font-medium ${a.color}`}>
                  <a.icon size={18} /> {result.flag ? "Flagged" : "Not flagged"} - {a.label}
                </div>
                <div className="font-mono text-xs text-muted">{result.model_version}</div>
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