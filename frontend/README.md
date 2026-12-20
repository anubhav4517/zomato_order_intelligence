# Frontend (extra, not graded)

Next.js (App Router) + TypeScript + Tailwind CSS + framer-motion + lucide-react.

The browser only calls `/api/...`; `next.config.ts` rewrites that to the FastAPI backend on `localhost:8000`,
so the backend needs no CORS changes.

```bash
# terminal 1, repository root
PYTHONPATH=. uvicorn app.main:app --port 8000
# terminal 2
cd frontend
npm install
npm run dev        # port 3000
```

Pages: `/` dashboard (health, model summary, live metrics), `/eta`, `/cancel-risk`, `/support` (chat),
`/info` (model info and health).
