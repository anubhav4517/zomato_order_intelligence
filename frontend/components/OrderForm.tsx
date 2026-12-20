"use client";

import { useState, type FormEvent } from "react";
import type { Order } from "@/lib/api";
import { SAMPLE_ORDER } from "@/lib/api";
import { Button } from "./ui";

const CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"] as const;
const WEATHER = ["clear", "rain", "heavy_rain"] as const;
const PAYMENT = ["upi", "card", "cod", "wallet"] as const;

type NumericKey = "restaurant_id" | "items" | "order_value_inr" | "distance_km" | "rider_load";

/** The order fields shared by the ETA and cancel-risk pages (the same fields the API validates). */
export default function OrderForm({ onSubmit, loading, cta }: { onSubmit: (o: Order) => void; loading: boolean; cta: string }) {
  const [o, setO] = useState<Order>(SAMPLE_ORDER);
  const [errors, setErrors] = useState<Partial<Record<NumericKey | "order_ts", string>>>({});

  const set = <K extends keyof Order>(k: K, v: Order[K]) => setO((prev) => ({ ...prev, [k]: v }));

  // Keeps the raw text the user typed, so an empty or partial value isn't forced to 0 or NaN.
  const num = (k: NumericKey) => (e: React.ChangeEvent<HTMLInputElement>) => {
    const raw = e.target.value;
    const parsed = raw === "" ? NaN : Number(raw);
    set(k, parsed as never);
    setErrors((prev) => ({ ...prev, [k]: Number.isFinite(parsed) ? undefined : "Enter a number" }));
  };

  const validate = (order: Order): Partial<Record<NumericKey | "order_ts", string>> => {
    const next: Partial<Record<NumericKey | "order_ts", string>> = {};
    if (!order.order_ts) next.order_ts = "Pick an order time";
    if (!Number.isFinite(order.restaurant_id) || order.restaurant_id < 1 || order.restaurant_id > 240)
      next.restaurant_id = "Must be between 1 and 240";
    if (!Number.isFinite(order.items) || order.items < 1) next.items = "Must be at least 1";
    if (!Number.isFinite(order.order_value_inr) || order.order_value_inr <= 0)
      next.order_value_inr = "Must be greater than 0";
    if (!Number.isFinite(order.distance_km) || order.distance_km < 0.1) next.distance_km = "Must be at least 0.1";
    if (!Number.isFinite(order.rider_load) || order.rider_load < 0) next.rider_load = "Must be 0 or more";
    return next;
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (loading) return;
    const found = validate(o);
    setErrors(found);
    // Stop before sending if any field is invalid; the API would reject it anyway.
    if (Object.values(found).some(Boolean)) return;
    onSubmit(o);
  };

  const hasErrors = Object.values(errors).some(Boolean);

  return (
    <form onSubmit={submit} noValidate className="grid grid-cols-1 gap-4 sm:grid-cols-2">
      <Field label="Order time" error={errors.order_ts}>
        <input
          type="datetime-local"
          className="field"
          value={o.order_ts.replace(" ", "T")}
          onChange={(e) => {
            const v = e.target.value.replace("T", " ");
            set("order_ts", v);
            setErrors((prev) => ({ ...prev, order_ts: v ? undefined : "Pick an order time" }));
          }}
          required
        />
      </Field>
      <Field label="Restaurant id (1-240)" error={errors.restaurant_id}>
        <input type="number" min={1} max={240} className="field" value={Number.isNaN(o.restaurant_id) ? "" : o.restaurant_id} onChange={num("restaurant_id")} required />
      </Field>
      <Field label="City">
        <select className="field" value={o.city} onChange={(e) => set("city", e.target.value as Order["city"])}>
          {CITIES.map((c) => <option key={c}>{c}</option>)}
        </select>
      </Field>
      <Field label="Weather">
        <select className="field" value={o.weather} onChange={(e) => set("weather", e.target.value as Order["weather"])}>
          {WEATHER.map((w) => <option key={w} value={w}>{w.replace("_", " ")}</option>)}
        </select>
      </Field>
      <Field label="Items" error={errors.items}>
        <input type="number" min={1} className="field" value={Number.isNaN(o.items) ? "" : o.items} onChange={num("items")} required />
      </Field>
      <Field label="Order value (INR)" error={errors.order_value_inr}>
        <input type="number" min={1} step="any" className="field" value={Number.isNaN(o.order_value_inr) ? "" : o.order_value_inr} onChange={num("order_value_inr")} required />
      </Field>
      <Field label="Distance (km)" error={errors.distance_km}>
        <input type="number" min={0.1} step="any" className="field" value={Number.isNaN(o.distance_km) ? "" : o.distance_km} onChange={num("distance_km")} required />
      </Field>
      <Field label="Rider load (orders already assigned)" error={errors.rider_load}>
        <input type="number" min={0} className="field" value={Number.isNaN(o.rider_load) ? "" : o.rider_load} onChange={num("rider_load")} required />
      </Field>
      <Field label="Payment mode">
        <select className="field" value={o.payment_mode} onChange={(e) => set("payment_mode", e.target.value as Order["payment_mode"])}>
          {PAYMENT.map((p) => <option key={p} value={p}>{p.toUpperCase()}</option>)}
        </select>
      </Field>
      <Field label="Promo code used">
        <select className="field" value={o.promo_used} onChange={(e) => set("promo_used", Number(e.target.value))}>
          <option value={0}>No</option>
          <option value={1}>Yes</option>
        </select>
      </Field>
      <div className="sm:col-span-2">
        <Button type="submit" loading={loading} disabled={loading || hasErrors}>{cta}</Button>
      </div>
    </form>
  );
}

function Field({ label, error, children }: { label: string; error?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-xs font-medium uppercase tracking-wide text-muted">{label}</span>
      {children}
      {error && <span className="mt-1 block text-xs text-red-400">{error}</span>}
    </label>
  );
}