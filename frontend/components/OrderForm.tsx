"use client";

import { useState, type FormEvent } from "react";
import type { Order } from "@/lib/api";
import { SAMPLE_ORDER } from "@/lib/api";
import { Button } from "./ui";

const CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"] as const;
const WEATHER = ["clear", "rain", "heavy_rain"] as const;
const PAYMENT = ["upi", "card", "cod", "wallet"] as const;

/** The order fields shared by the ETA and cancel-risk pages (the same fields the API validates). */
export default function OrderForm({ onSubmit, loading, cta }: { onSubmit: (o: Order) => void; loading: boolean; cta: string }) {
  const [o, setO] = useState<Order>(SAMPLE_ORDER);
  const set = <K extends keyof Order>(k: K, v: Order[K]) => setO((prev) => ({ ...prev, [k]: v }));
  const num = (k: keyof Order) => (e: React.ChangeEvent<HTMLInputElement>) => set(k, Number(e.target.value) as never);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    onSubmit(o);
  };

  return (
    <form onSubmit={submit} className="grid grid-cols-1 gap-4 sm:grid-cols-2">
      <Field label="Order time">
        <input
          type="datetime-local"
          className="field"
          value={o.order_ts.replace(" ", "T")}
          onChange={(e) => set("order_ts", e.target.value.replace("T", " "))}
          required
        />
      </Field>
      <Field label="Restaurant id (1-240)">
        <input type="number" min={1} className="field" value={o.restaurant_id} onChange={num("restaurant_id")} required />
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
      <Field label="Items">
        <input type="number" min={1} className="field" value={o.items} onChange={num("items")} required />
      </Field>
      <Field label="Order value (INR)">
        <input type="number" min={1} step="any" className="field" value={o.order_value_inr} onChange={num("order_value_inr")} required />
      </Field>
      <Field label="Distance (km)">
        <input type="number" min={0.1} step="any" className="field" value={o.distance_km} onChange={num("distance_km")} required />
      </Field>
      <Field label="Rider load (orders already assigned)">
        <input type="number" min={0} className="field" value={o.rider_load} onChange={num("rider_load")} required />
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
        <Button type="submit" loading={loading}>{cta}</Button>
      </div>
    </form>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-xs font-medium uppercase tracking-wide text-muted">{label}</span>
      {children}
    </label>
  );
}
