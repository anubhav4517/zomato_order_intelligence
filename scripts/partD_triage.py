"""Part D task 1: zero-shot vs few-shot ticket triage on the same 100 sampled tickets.

Run from the repository root:  PYTHONPATH=. python scripts/partD_triage.py
Writes experiments/partD_triage.json (read by scripts/partD_report.py).
"""
import json
import re

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from app import llm
from app.assistant import LABELS, classify_ticket, read_prompt
from src.utils import set_seed

set_seed()
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)
eval_texts = set(sample.text)

few_shot = read_prompt("triage_few_shot.txt")
examples = re.findall(r"^Ticket: (.+)$", few_shot.split("Examples:")[1], re.M)
examples = [e for e in examples if e != "{ticket}"]
assert len(examples) == 6, "the few-shot prompt must contain six examples"
assert not set(examples) & eval_texts, "a few-shot example text occurs in the evaluation sample"
example_labels = re.findall(r'"category": "(\w+)"', few_shot.split("Examples:")[1])
assert sorted(example_labels) == sorted(LABELS), "need one example per category"
print(f"few-shot examples are text-disjoint from the 100 evaluation tickets (asserted); backend = {llm.backend()}")

results = {"backend": llm.backend(), "n": len(sample), "prompts": {}}
for name, file in [("zero_shot", "triage_zero_shot.txt"), ("few_shot", "triage_few_shot.txt")]:
    prompt = read_prompt(file)
    preds, raws = [], []
    for text in sample.text:
        label, raw = classify_ticket(text, prompt)
        preds.append(label if label else "invalid")
        raws.append(raw)
    y, p = sample.category.tolist(), preds
    acc = sum(a == b for a, b in zip(y, p)) / len(y)
    invalid = p.count("invalid") / len(p)
    prec = precision_score(y, p, labels=LABELS, average=None, zero_division=0)
    rec = recall_score(y, p, labels=LABELS, average=None, zero_division=0)
    cm = confusion_matrix(y, p, labels=LABELS).tolist()   # 6 x 6 over valid labels
    invalid_by_class = {c: sum(1 for a, b in zip(y, p) if a == c and b == "invalid") for c in LABELS}
    results["prompts"][name] = {"accuracy": acc, "invalid_rate": invalid, "precision": dict(zip(LABELS, prec.tolist())),
                                "recall": dict(zip(LABELS, rec.tolist())), "confusion": cm,
                                "invalid_by_class": invalid_by_class,
                                "errors": [{"text": t, "true": a, "pred": b, "raw": r}
                                           for t, a, b, r in zip(sample.text, y, p, raws) if a != b][:15]}
    print(f"{name}: accuracy={acc:.3f} invalid_rate={invalid:.3f}")
    print("  precision:", {k: round(float(v), 3) for k, v in zip(LABELS, prec)})
    print("  recall:   ", {k: round(float(v), 3) for k, v in zip(LABELS, rec)})
results["examples"] = examples
json.dump(results, open("experiments/partD_triage.json", "w"), indent=1)
print("saved experiments/partD_triage.json")
