# Zomato Order Intelligence Platform — Capstone (Masai, 1–20 Dec 2026)

The full brief is in `docs/brief.md`. Read the matching section before you work on any Part.
Do the Parts in order, A → B → C → D → E. Later Parts use the output of earlier ones.

## Stack (fixed by the brief, do not change)
- Python 3.12, with versions pinned in `requirements.txt`
- numpy, pandas, scikit-learn, xgboost, shap, torch (CPU build), joblib
- FastAPI + Uvicorn + Pydantic for the API in `app/main.py`
- Part D: transformers, sentence-transformers (all-MiniLM-L6-v2), ChromaDB
  (in-process, persisted to `chroma_store/`), rank-bm25, Qwen2.5-0.5B-Instruct on CPU
- Data is stored as CSV and JSON files in `data/`. ChromaDB is the only database.
  Do NOT add Postgres, MongoDB, Supabase, Prisma or any other database.
- Docker uses a slim Python base and starts uvicorn on 0.0.0.0:8000

## Hard rules
- Use the exact repository layout from the brief (data/, src/, scripts/, reports/,
  experiments/, models/, prompts/, app/, guardrails/, mlops/, tests/, docs/).
- Every random seed is 42. The data generator keeps its own seed, 2026.
- Run scripts from the repository root: `PYTHONPATH=. python scripts/<name>.py`
- Every script prints the key numbers that its report quotes. Never invent a number.
- Each model file must be under 25 MB.
- Do not commit .ipynb files, images, PDFs, plots, screenshots or SVG/PNG/ICO files.
- No URLs in the README, reports or code comments: no deployed app link and no dashboard link.
- Do not commit secrets or API keys.
- Everything goes on `main` in one public GitHub repository.
- Keep code simple and commented. The student must be able to explain every line.

## Frontend (extra, not graded by the brief)
- Lives in `frontend/`: Next.js (App Router) + TypeScript + Tailwind CSS
- Talks to the FastAPI backend ONLY through HTTP. In `next.config.ts`, rewrite
  `/api/:path*` → `http://localhost:8000/:path*` so the backend needs no CORS changes.
- Pages: Dashboard (/), ETA predictor, Cancel-risk checker, Support chat (/support/ask),
  Model info (/info, /health)
- Design: Zomato-style dark/red theme, glassmorphism cards, smooth framer-motion
  animations, lucide-react icons. No image files: use CSS gradients and icons only.
  Delete the default `public/*.svg` files and `favicon.ico` that create-next-app adds.
- Add `frontend/node_modules/` and `frontend/.next/` to `.gitignore`.
- Do not touch Python code from frontend tasks.

## Commands
- Generate data: `python data/generate_data.py`
- API: `PYTHONPATH=. uvicorn app.main:app --reload --port 8000`
- API checks: `PYTHONPATH=. python tests/api_checks.py`
- Release gates: `PYTHONPATH=. python mlops/pipeline_gates.py`
- Frontend: `cd frontend && npm run dev` (runs on port 3000)
