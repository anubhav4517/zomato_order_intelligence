"""Part D task 6: answer the 16 golden questions, judge them, build the component-wise failure table
and compare the judge with the human accuracy grades in data/human_grades.json.

Run from the repository root:  PYTHONPATH=. python scripts/partD_evaluate.py
Writes experiments/partD_evaluation.json (read by scripts/partD_report.py).
"""
import json
import os

from app import llm, retrieval
from app.assistant import BEST_RETRIEVER, DIMENSIONS, SIM_THRESHOLD, answer, judge

ret = json.load(open("experiments/partD_retrieval.json"))
assert ret["best_retriever"] == BEST_RETRIEVER and ret["chosen_threshold"] == SIM_THRESHOLD, \
    "app/assistant.py constants must match the retrieval experiment"
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
texts = {d["doc_id"]: d["indexed"] for d in retrieval.load_corpus()}
print("backend:", llm.backend(), "| retriever:", BEST_RETRIEVER, "| threshold:", SIM_THRESHOLD)

rows = []
for i, (q, r) in enumerate(zip(golden, ret["rows"]), start=1):
    res = answer(q["question"])
    context = "\n".join(texts[s] for s in res["sources"]) or "(no context: refused)"
    scores, valid = judge(q["question"], res["answer"], context)
    rank = r[BEST_RETRIEVER]
    rows.append({"id": i, "question": q["question"], "expected": q["expected_doc_id"], "answer": res["answer"],
                 "refused": res["refused"], "sources": res["sources"], "top_similarity": res["top_similarity"],
                 "hit_at_3": rank != "miss" and rank <= 3, "scores": scores, "judge_valid": valid})
    print(f"Q{i:02d} hit@3={rows[-1]['hit_at_3']} refused={res['refused']} "
          f"judge={[scores[d]['score'] for d in DIMENSIONS]} valid={valid} :: {res['answer'][:90]}")

means = {d: sum(r["scores"][d]["score"] for r in rows) / len(rows) for d in DIMENSIONS}
print("judge mean per dimension:", {k: round(v, 3) for k, v in means.items()})
print("judge outputs that parsed:", sum(r["judge_valid"] for r in rows), "of", len(rows))

human = None
if os.path.exists("data/human_grades.json"):
    grades = json.load(open("data/human_grades.json", encoding="utf-8"))["grades"]
    pairs = [(g["accuracy"], rows[g["id"] - 1]["scores"]["accuracy"]["score"]) for g in grades]
    assert len(pairs) == 8
    mad = sum(abs(h - j) for h, j in pairs) / len(pairs)
    within1 = sum(abs(h - j) <= 1 for h, j in pairs) / len(pairs)
    human = {"grades": grades, "pairs": pairs, "mean_abs_diff": mad, "share_within_1": within1}
    print(f"human vs judge accuracy on 8 answers: mean |diff| = {mad:.3f}, within one point = {within1:.3f}")
else:
    print("data/human_grades.json not found: grade 8 answers by hand, then re-run")

json.dump({"backend": llm.backend(), "rows": rows, "means": means, "human": human},
          open("experiments/partD_evaluation.json", "w"), indent=1)
print("saved experiments/partD_evaluation.json")
