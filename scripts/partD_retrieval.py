"""Part D tasks 3 and 4: compare four retrievers on the golden set and sweep the similarity threshold.

Run from the repository root (after partD_build_index.py):  PYTHONPATH=. python scripts/partD_retrieval.py
Writes experiments/partD_retrieval.json (read by scripts/partD_report.py).
"""
import json

from app import retrieval

golden = json.load(open("data/golden_set.json", encoding="utf-8"))
oos = json.load(open("data/oos_questions.json", encoding="utf-8"))
assert sum(q["type"] == "near-domain" for q in oos) >= 3 and sum(q["type"] == "far-domain" for q in oos) >= 3

rows = []
for q in golden:
    row = {"question": q["question"], "expected": q["expected_doc_id"]}
    for name, fn in retrieval.RETRIEVERS.items():
        ids = [doc_id for doc_id, _ in fn(q["question"])[:10]]
        row[name] = ids.index(q["expected_doc_id"]) + 1 if q["expected_doc_id"] in ids else "miss"
        row[f"{name}_top3"] = ids[:3]
    rows.append(row)

summary = {}
for name in retrieval.RETRIEVERS:
    ranks = [r[name] for r in rows]
    hit3 = sum(1 for k in ranks if k != "miss" and k <= 3) / len(ranks)
    mrr = sum(1 / k for k in ranks if k != "miss") / len(ranks)
    summary[name] = {"hit_rate_at_3": hit3, "mrr": mrr}
    print(f"{name:<9} Hit@3={hit3:.4f} MRR={mrr:.4f}")
for r in rows:
    print(f"{r['expected']:<11} " + " ".join(f"{name}={r[name]}" for name in retrieval.RETRIEVERS))
best = max(summary, key=lambda n: (summary[n]["mrr"], summary[n]["hit_rate_at_3"]))
print("best retriever by MRR (then Hit@3):", best)

# ---------------------------------------------------------------- threshold sweep (top dense similarity)
g_sim = [retrieval.dense(q["question"], 1)[0][1] for q in golden]
o_sim = [retrieval.dense(q["question"], 1)[0][1] for q in oos]
sweep = []
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    answered = sum(s >= t for s in g_sim)
    refused = sum(s < t for s in o_sim)
    sweep.append({"threshold": t, "golden_answered_share": answered / len(golden),
                  "oos_refused_share": refused / len(oos), "combined_rate": (answered + refused) / 24})
    print(f"threshold {t:.2f}: golden answered {answered}/16, OOS refused {refused}/8, combined {(answered + refused) / 24:.4f}")
best_rate = max(s["combined_rate"] for s in sweep)
chosen = min(s["threshold"] for s in sweep if s["combined_rate"] == best_rate)   # ties -> lower threshold
print("chosen threshold:", chosen)
json.dump({"rows": rows, "summary": summary, "best_retriever": best, "golden_sim": g_sim,
           "oos": [{**q, "top_similarity": s} for q, s in zip(oos, o_sim)], "sweep": sweep,
           "chosen_threshold": chosen}, open("experiments/partD_retrieval.json", "w"), indent=1)
print("saved experiments/partD_retrieval.json")
