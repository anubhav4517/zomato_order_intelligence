# First-time setup

Step-by-step instructions for running this project on a new machine. The README explains what the project is;
this file only gets it running.

## 1. Prerequisites

| tool | version | check with |
|---|---|---|
| Python | 3.12 (3.11 also works) | `python --version` |
| Node.js | 20 or newer (only for the frontend) | `node --version` |
| Free disk space | about 4 GB (Python packages + models) | |
| Free RAM | 2 GB for Parts A-C and the API; 4 GB or more to run Part D with the real Qwen model | |
| Internet | needed once, to install packages and download the Hugging Face models | |

Docker is optional (only Part E's container check needs it).

## 2. Create the Python environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install --upgrade pip
pip install -r requirements.txt
$env:PYTHONPATH = "."               # needed in every new terminal
```

**Windows (Git Bash) / Linux / macOS:**
```bash
python -m venv .venv
source .venv/Scripts/activate       # Linux/macOS: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
export PYTHONPATH=.                 # needed in every new terminal
```

On Linux, add the same `--extra-index-url` option that the Dockerfile uses to the `pip install -r` line, to get the
small CPU-only PyTorch build. On macOS, XGBoost needs `brew install libomp`.

## 3. Choose the language-model backend (Part D only)

| setting | when to use |
|---|---|
| `stub` | Less than 4 GB of free RAM, or you want fast, deterministic runs. **The committed Part D numbers use this.** |
| `qwen` | 4 GB or more free. Downloads Qwen2.5-0.5B-Instruct (about 1 GB) on first use; Part D then takes 60-90 minutes. |
| `auto` (default) | Tries Qwen and falls back to the stub if it cannot load. |

PowerShell: `$env:ZOMATO_LLM = "stub"`. Bash: `export ZOMATO_LLM=stub`.

If you switch to `qwen`, re-run all the Part D scripts **and** re-grade `data/human_grades.json`, because the answers change.

## 4. Re-run everything (from the repository root)

The data, models and reports are already included, so this step is only needed to verify or regenerate them.
Run the commands in this order (each one uses the output of the earlier ones). The README lists the line each one
prints.

```bash
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partB_eta.py                  # slowest step, about 7 minutes
python scripts/partB_cancel.py
python scripts/partB_neural.py
python scripts/partC_customer_intelligence.py
python scripts/partD_build_index.py          # downloads the embedding model the first time
python scripts/partD_triage.py
python scripts/partD_retrieval.py            # downloads the cross-encoder the first time
python scripts/partD_guardrails.py
python scripts/partD_evaluate.py
python scripts/partD_report.py
python tests/api_checks.py                   # must end with: ALL API CHECKS PASSED
python mlops/pipeline_gates.py               # must end with: ALL GATES PASSED
python mlops/pipeline_gates.py --constant-column distance_km   # must end with: RELEASE BLOCKED (on purpose)
python scripts/partE_monitoring.py
python scripts/partE_report.py
```

(`PYTHONPATH` must be set as in step 2, otherwise you get `ModuleNotFoundError: No module named 'src'`.)

## 5. Run the API

```bash
python scripts/partD_build_index.py          # once, if chroma_store/ does not exist yet
python -m uvicorn app.main:app --reload --port 8000
```

Open `localhost:8000/docs` in a browser to try every endpoint. `localhost:8000/health` should return `{"status":"ok"}`.

## 6. Run the frontend (optional)

In a second terminal, with the API still running:

```bash
cd frontend
npm install
npm run dev
```

Open `localhost:3000`. If the dashboard says "Cannot reach the API", the API from step 5 is not running.

## 7. Docker (optional)

```bash
docker build -t order-intelligence .
docker run --rm -p 8000:8000 order-intelligence
```

Then open `localhost:8000/health`. If the build works on your machine, paste the commands and the `/health` output into
`docs/verification_log.md`, section 5, replacing the "could not be executed" note.

## 8. Troubleshooting

| problem | fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` (or `app`, `guardrails`, `mlops`) | set `PYTHONPATH` (step 2) and run from the repository root |
| `Collection [help_center] does not exist` | run `python scripts/partD_build_index.py` |
| A Part D script is killed or the computer freezes | not enough RAM for Qwen: set `ZOMATO_LLM=stub` |
| Hugging Face download fails | check the internet connection; after the first download you can set `HF_HUB_OFFLINE=1` |
| Numbers differ slightly from the reports | different library versions; use your own printed numbers and say so in the reports (the brief allows this) |
| `npm run dev` port 3000 busy | `npx next dev --port 3001` |

## 9. Before submitting (from the brief)

- [ ] Re-read every report in `reports/` and rewrite the analysis in your own words; be able to explain every line of code.
- [ ] Grade the 8 answers listed in `data/human_grades.json` yourself (the current grades are placeholders), then
      re-run `partD_evaluate.py` and `partD_report.py`.
- [ ] Check `docs/verification_log.md` matches your own runs (paste your outputs over the existing ones).
- [ ] At least 12 commits with meaningful messages (five or more words) on at least 8 different days between
      1 and 20 December 2026, all on `main`.
- [ ] No images, PDFs, notebooks or links in the README, reports or code comments.
- [ ] Submit the link to the public repository's `main` branch before 20 Dec 2026, 11:59 PM IST.
