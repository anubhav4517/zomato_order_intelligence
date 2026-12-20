// Typed helpers for the FastAPI backend. Every call goes to /api/..., which next.config.ts rewrites to port 8000.

export type Order = {
  order_ts: string;
  restaurant_id: number;
  city: "Bengaluru" | "Mumbai" | "Delhi" | "Hyderabad" | "Pune";
  items: number;
  order_value_inr: number;
  distance_km: number;
  rider_load: number;
  weather: "clear" | "rain" | "heavy_rain";
  payment_mode: "upi" | "card" | "cod" | "wallet";
  promo_used: number;
};

export type EtaResponse = { eta_minutes: number; model_version: string };
export type CancelResponse = { cancel_probability: number; flag: number; threshold: number; model_version: string };
export type AskResponse = {
  answer: string;
  refused: boolean;
  sources: string[];
  guardrails: {
    harmful_content: string;
    injection: { level1_keyword: boolean; level2_model: boolean; blocked: boolean } | null;
    similarity_guard: { top_similarity: number | null; refused: boolean } | null;
    output_guard: string[];
  };
};
export type Info = {
  eta_model: { name: string; version: string; file: string; test_rmse_min: number };
  cancel_model: { name: string; version: string; file: string; threshold: number };
  request_features: string[];
  model_features: { numeric: string[]; categorical: string[] };
  assistant: { llm_backend_setting: string; llm_model: string };
};
export type Metrics = {
  total_predictions: number;
  total_errors: number;
  flagged_share_last_100: number;
  latency_ms: { p50: number | null; p95: number | null; p99: number | null };
  latency_samples: number;
};

export class ApiError extends Error {}

async function call<T>(path: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    throw new ApiError("Cannot reach the API. Start it with: PYTHONPATH=. uvicorn app.main:app --port 8000");
  }
  if (res.status === 422) {
    const detail = await res.json().catch(() => null);
    const first = detail?.detail?.[0];
    throw new ApiError(first ? `Invalid input: ${first.loc?.slice(-1)[0]} - ${first.msg}` : "Invalid input");
  }
  if (!res.ok) throw new ApiError(`API error ${res.status}`);
  return res.json() as Promise<T>;
}

export const api = {
  health: () => call<{ status: string }>("/health"),
  info: () => call<Info>("/info"),
  metrics: () => call<Metrics>("/metrics"),
  eta: (o: Order) => call<EtaResponse>("/predict/eta", o),
  cancel: (o: Order) => call<CancelResponse>("/predict/cancel-risk", o),
  ask: (question: string) => call<AskResponse>("/support/ask", { question }),
};

export const SAMPLE_ORDER: Order = {
  order_ts: "2026-03-14 20:15",
  restaurant_id: 42,
  city: "Bengaluru",
  items: 3,
  order_value_inr: 780,
  distance_km: 4.2,
  rider_load: 2,
  weather: "rain",
  payment_mode: "upi",
  promo_used: 0,
};
