"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Bot, MessageCircle, Send, ShieldCheck, ShieldX, User } from "lucide-react";
import { api, ApiError, type AskResponse } from "@/lib/api";
import { Card, PageTitle } from "@/components/ui";

type Message = { role: "user" | "bot"; text: string; meta?: AskResponse };

const SUGGESTIONS = [
  "How long until my cancelled order's money comes back?",
  "Can I pay cash for a 4,500 rupee party order?",
  "What does ZPOL-GC-04 say?",
  "Do you deliver to London?",
];

const GENERIC_ERROR = "Something went wrong. Please try again.";

export default function SupportPage() {
  const [messages, setMessages] = useState<Message[]>([
    { role: "bot", text: "Hi! Ask me about refunds, delays, payments, your account or other help-centre policies." },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);
  const mounted = useRef(true);

  // Braces matter: the effect must return nothing (newer browsers make scrollIntoView return a Promise).
  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // Tracks whether the component is still mounted so late responses don't update unmounted state.
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const send = async (question: string) => {
    const trimmed = question.trim();
    if (!trimmed || loading) return;

    setMessages((m) => [...m, { role: "user", text: trimmed }]);
    setInput("");
    setLoading(true);

    try {
      const res = await api.ask(trimmed);
      if (!mounted.current) return;
      setMessages((m) => [...m, { role: "bot", text: res.answer, meta: res }]);
    } catch (e: unknown) {
      if (!mounted.current) return;
      // An ApiError carries a message the server meant for users; anything else is treated as a network or unknown failure.
      const text = e instanceof ApiError ? e.message : GENERIC_ERROR;
      setMessages((m) => [...m, { role: "bot", text, meta: undefined }]);
    } finally {
      if (mounted.current) setLoading(false);
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    send(input);
  };

  return (
    <div>
      <PageTitle icon={<MessageCircle />} title="Support chat" subtitle="POST /support/ask - input guard, retrieval, similarity guard and output guard." />
      <Card className="flex h-[70vh] flex-col p-0">
        <div className="flex-1 space-y-4 overflow-y-auto p-6">
          <AnimatePresence initial={false}>
            {messages.map((m, i) => (
              <motion.div key={i} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className={`flex gap-3 ${m.role === "user" ? "flex-row-reverse" : ""}`}>
                <div className={`grid h-8 w-8 shrink-0 place-items-center rounded-full ${m.role === "user" ? "bg-white/10" : "bg-accent/20 text-accent"}`}>
                  {m.role === "user" ? <User size={16} /> : <Bot size={16} />}
                </div>
                <div className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm ${m.role === "user" ? "bg-accent text-white" : "bg-white/[0.06] ring-1 ring-white/10"}`}>
                  <p className="whitespace-pre-wrap">{m.text}</p>
                  {m.meta && <Meta meta={m.meta} />}
                </div>
              </motion.div>
            ))}
            {loading && (
              <motion.div key="typing" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex gap-1 pl-11">
                {[0, 1, 2].map((d) => (
                  <motion.span key={d} className="h-2 w-2 rounded-full bg-muted" animate={{ y: [0, -4, 0] }} transition={{ repeat: Infinity, duration: 0.8, delay: d * 0.15 }} />
                ))}
              </motion.div>
            )}
          </AnimatePresence>
          <div ref={bottom} />
        </div>
        <div className="border-t border-white/5 p-4">
          <div className="mb-3 flex flex-wrap gap-2">
            {SUGGESTIONS.map((s) => (
              <button key={s} onClick={() => send(s)} disabled={loading} className="rounded-full bg-white/5 px-3 py-1 text-xs text-muted ring-1 ring-white/10 hover:text-fg disabled:opacity-60">
                {s}
              </button>
            ))}
          </div>
          <form onSubmit={submit} className="flex gap-2">
            <input className="field" placeholder="Type your question..." value={input} onChange={(e) => setInput(e.target.value)} maxLength={1000} disabled={loading} />
            <button disabled={loading || !input.trim()} className="grid w-12 shrink-0 place-items-center rounded-xl bg-accent text-white transition hover:brightness-110 disabled:opacity-60">
              <Send size={18} />
            </button>
          </form>
        </div>
      </Card>
    </div>
  );
}

function Meta({ meta }: { meta: AskResponse }) {
  const g = meta.guardrails;
  const sim = g.similarity_guard?.top_similarity;
  return (
    <div className="mt-3 space-y-1 border-t border-white/10 pt-2 text-xs text-muted">
      <div className="flex items-center gap-1">
        {meta.refused ? <ShieldX size={12} className="text-amber-300" /> : <ShieldCheck size={12} className="text-emerald-400" />}
        {meta.refused ? "Refused" : "Answered"}
        {sim != null && ` - top similarity ${sim.toFixed(2)}`}
        {g.injection?.blocked && " - injection blocked"}
        {g.harmful_content !== "allow" && ` - harmful content: ${g.harmful_content}`}
      </div>
      {meta.sources.length > 0 && <div>Sources: {meta.sources.join(", ")}</div>}
      {g.output_guard.length > 0 && <div>Output guard: {g.output_guard.join(", ")}</div>}
    </div>
  );
}