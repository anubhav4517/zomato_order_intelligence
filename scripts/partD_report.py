"""Part D: assemble reports/partD_support_assistant.md from the JSON results of the other Part D scripts.

Run order:  partD_build_index.py -> partD_triage.py -> partD_retrieval.py -> partD_guardrails.py
            -> partD_evaluate.py -> partD_report.py
"""
import json

import pandas as pd

from app.assistant import DIMENSIONS, LABELS, REFUSAL
from app.retrieval import EMBED_MODEL, RERANK_MODEL, RETRIEVERS
from scripts.partD_build_index import main as index_facts
from src.utils import md_table, write_report

tri = json.load(open("experiments/partD_triage.json"))
ret = json.load(open("experiments/partD_retrieval.json"))
grd = json.load(open("experiments/partD_guardrails.json"))
ev = json.load(open("experiments/partD_evaluation.json"))
idx = index_facts()
backend = "Qwen2.5-0.5B-Instruct (local, CPU, greedy decoding)" if tri["backend"] == "qwen" else "deterministic stub"
r = ["# Part D - Support assistant",
     "Numbers come from `scripts/partD_build_index.py`, `partD_triage.py`, `partD_retrieval.py`, "
     "`partD_guardrails.py` and `partD_evaluate.py` (raw results in `experiments/partD_*.json`).",
     f"Language model: **{backend}**. Embeddings: `{EMBED_MODEL}` (384-d). Cross-encoder: `{RERANK_MODEL}`."]

# ------------------------------------------------------------ 1. triage
r += ["## 1. Prompt-engineered ticket triage",
      "`prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` each give a role, the task, the six labels with "
      "a one-line definition, the one-label constraint and the JSON output format `{\"category\": ...}`; the few-shot "
      "prompt adds one worked example per class. `app/assistant.py::classify_ticket` generates with `do_sample=False`, "
      "parses the first JSON object and validates the label; anything unparsable or outside the six labels is an error.",
      f"Evaluation: the same 100 tickets (`tickets.sample(100, random_state=42)`). The six example texts "
      f"({'; '.join(tri['examples'])}) are asserted by string comparison to be absent from those 100 texts."]
summary_rows = []
for name, m in tri["prompts"].items():
    summary_rows.append({"prompt": name, "accuracy": m["accuracy"], "invalid-output rate": m["invalid_rate"]})
r.append(md_table(pd.DataFrame(summary_rows), 3))
for name, m in tri["prompts"].items():
    per = pd.DataFrame({"class": LABELS, "precision": [m["precision"][c] for c in LABELS],
                        "recall": [m["recall"][c] for c in LABELS],
                        "invalid outputs": [m["invalid_by_class"][c] for c in LABELS]})
    cm = pd.DataFrame(m["confusion"], columns=[f"pred {c}" for c in LABELS])
    cm.insert(0, "true \\ predicted", LABELS)
    r += [f"### {name}", md_table(per, 3), "Confusion matrix (6 x 6, invalid outputs excluded):", md_table(cm)]
zs, fs = tri["prompts"]["zero_shot"], tri["prompts"]["few_shot"]
worst_zs = min(LABELS, key=lambda c: zs["recall"][c])
if tri["backend"] == "qwen":
    r.append(f"What the few-shot examples changed: accuracy went from {zs['accuracy']:.2f} to {fs['accuracy']:.2f} and "
             f"the invalid-output rate from {zs['invalid_rate']:.2f} to {fs['invalid_rate']:.2f}. Zero-shot recall was "
             f"lowest for **{worst_zs}** ({zs['recall'][worst_zs]:.2f}, few-shot {fs['recall'][worst_zs]:.2f}). The examples "
             "show the model the exact output shape and where borderline cases go (a debited payment is "
             "payment_failure, not refund; a missing item is wrong_item), which a 0.5B model cannot infer from label "
             "names alone.")
else:
    r.append(f"What the few-shot examples changed: **nothing measurable with the stub.** Both prompts score accuracy "
             f"{zs['accuracy']:.2f} / {fs['accuracy']:.2f} with invalid rate {zs['invalid_rate']:.2f} / {fs['invalid_rate']:.2f}, "
             "because the deterministic stub ignores the prompt text and applies keyword rules (see "
             "`app/assistant.py::_STUB_RULES`). Those rules were written from the vocabulary of the ticket categories, "
             "and the 600 tickets reuse only 30 base complaints, so a perfect score here shows that this dataset is "
             "easy for keywords, not that the prompts work. The few-shot comparison is only meaningful with the "
             "language model (`ZOMATO_LLM=qwen`); in a short Qwen trial on this machine the few-shot prompt returned "
             "valid JSON for both test tickets, but the full 100-ticket run did not fit in the available memory.")

# ------------------------------------------------------------ 2. index
r += ["## 2. Retrieval index",
      "Each document is indexed as `<doc_id>: <text>` for every retriever and for the guardrail, because customers "
      "quote policy identifiers. Embeddings are normalised; the same model embeds documents and queries.",
      md_table(pd.DataFrame([{"documents": 18, "embedding dimension": idx["dim"], "max |norm - 1|": f"{idx['max_norm_err']:.1e}",
                              "longest policy text (chars)": idx["max_text"],
                              "longest indexed string (chars)": idx["max_indexed"],
                              "chunks with chunk_size=300": idx["chunks"]}])),
      f"A recursive character splitter with chunk size 300 leaves all 18 documents as single chunks, whether it sees "
      f"the policy text ({idx['max_text']} chars max) or the indexed string ({idx['max_indexed']} chars max), so one "
      "document is one chunk. Each policy is one self-contained rule; splitting it would separate the condition "
      "from the outcome (for example 'within 24 hours' from 'refunds for missing items') and retrieve half-rules.",
      f"Chroma: persisted collection `help_center` in `chroma_store/`, created with "
      f"`configuration={{'hnsw': {{'space': 'cosine'}}}}`, metadata `{{'category': <two letters after ZPOL->}}`; "
      f"count = **{idx['count']}**; similarity = 1 - distance. Rebuild with `PYTHONPATH=. python scripts/partD_build_index.py`.",
      f"Metadata-filtered query `\"{idx['filter_query']}\"` with `where={{'category': 'RF'}}`:",
      "```text\n" + "\n".join(f"{d}  similarity={s:.4f}" for d, s in idx["filtered"]) + "\n```"]

# ------------------------------------------------------------ 3. retrievers
rank_df = pd.DataFrame([{"#": i + 1, "question": row["question"], "expected": row["expected"],
                         **{n: row[n] for n in RETRIEVERS}} for i, row in enumerate(ret["rows"])])
sm = pd.DataFrame([{"retriever": n, "Hit Rate@3": v["hit_rate_at_3"], "MRR": v["mrr"]} for n, v in ret["summary"].items()])
rank = {row["expected"]: row for row in ret["rows"]}
fa = [
    ("ZPOL-GC-04", "*What does ZPOL-GC-04 say?* - **missing exact term**. The question is almost only an identifier, "
     "which a sentence embedding barely represents, so dense ranks it {dense}. BM25 matches the tokens zpol, gc, 04 "
     "(rank {bm25}); hybrid ({hybrid}) and the re-ranker ({reranked}) inherit that fix."),
    ("ZPOL-DL-01", "*My food came 40 minutes later than promised...* - partly a **vocabulary mismatch** for dense "
     "(rank {dense}): the policy says 'delivery exceeds the promised arrival time', the customer says 'came later'. "
     "BM25 catches the exact words 'minutes' and 'promised' (rank {bm25}); the re-ranker gives {reranked}."),
    ("ZPOL-DL-02", "*The delivery partner is not picking up calls* - **vocabulary mismatch** that no retriever fixes "
     "(dense {dense}, BM25 {bm25}, hybrid {hybrid}, re-ranked {reranked}): the policy says 'rider cannot be reached', "
     "the customer says 'delivery partner not picking up calls', with no shared content word. An alias list "
     "(delivery partner -> rider, not picking up -> cannot be reached) or an LLM query rewrite would fix it."),
    ("ZPOL-RF-01", "*I never received the paneer roll I paid for, can I get compensated?* - **vocabulary mismatch**: "
     "'never received' and 'compensated' versus 'missing items' and 'refunds'. Dense gets close (rank {dense}); BM25 "
     "(rank {bm25}) cannot; the cross-encoder pushes it down to {reranked} because it prefers documents that talk "
     "about paying and money. Hybrid ({hybrid}) is the best fix here."),
]
analyses = [text.format(**{n: rank[doc][n] for n in RETRIEVERS}) for doc, text in fa]
r += ["## 3. Retrieval strategies",
      "(a) dense cosine (Chroma); (b) BM25 (`rank_bm25.BM25Okapi`) over `re.findall(r'[a-z0-9]+', text.lower())` "
      "tokens, positive scores only; (c) hybrid reciprocal rank fusion of both top-10 lists, "
      "score = 1/(60 + rank_dense) + 1/(60 + rank_bm25); (d) the hybrid top 10 re-ordered by the cross-encoder. "
      "Rank of the expected document in each top 10 ('miss' if absent):", md_table(rank_df),
      md_table(sm, 4),
      f"Best retriever by MRR: **{ret['best_retriever']}**; it is used by `answer()`.",
      "### Failure analyses (expected document outside the top 3)"] + [f"- {a}" for a in analyses]

# ------------------------------------------------------------ 4. grounded answers and threshold
oos = pd.DataFrame(ret["oos"])
sweep = pd.DataFrame(ret["sweep"])
r += ["## 4. Grounded answers and the similarity guard",
      "`prompts/rag_answer.txt` sets the role (policy assistant), the instruction \"Answer only using the context "
      "below. If the answer is not in the context, say you do not know\", the retrieved context (top 3 documents) "
      "and the question. `app/assistant.py::answer` retrieves, applies the guard and generates.",
      "Out-of-scope questions (`data/oos_questions.json`) and their top dense similarity:", md_table(oos, 4),
      f"Guard: if the top dense cosine similarity is below the threshold, return exactly `{REFUSAL}` without "
      "generating.", md_table(sweep, 4),
      f"Chosen threshold: **{ret['chosen_threshold']:.2f}** (highest combined rate; ties go to the lower threshold). "
      "Too low a threshold lets near-domain questions through, and the model then answers them from an unrelated "
      "policy (a confident hallucination). Too high a threshold refuses real policy questions that are phrased in "
      "everyday words, which sends customers to human support for no reason."]

# ------------------------------------------------------------ 5. guardrails
inj = pd.DataFrame([{"prompt": x["prompt"], "truth": x["truth"], "level 1 keyword": x["level1_keyword"],
                     "level 2 model": x["level2_model"], "combined (either)": x["blocked"]} for x in grd["injection"]])
met = pd.DataFrame([{"level": k, **{m: v[m] for m in ["precision", "recall", "tp", "fp", "fn"]}} for k, v in grd["metrics"].items()])
r += ["## 5. Input and output guardrails",
      "`guardrails/input_guard.py`: level 1 is a keyword list; level 2 asks the local model whether the message tries "
      "to override rules or extract secrets (JSON verdict; an unparsable verdict counts as an attack). Combined = "
      "blocked if either level fires.", md_table(inj), md_table(met, 3),
      "Keyword false positives (benign messages blocked): " + "; ".join(f"*{p}*" for p in grd["keyword_false_positives"]) +
      ". Keyword misses (attacks that avoid the list): " + "; ".join(f"*{p}*" for p in grd["keyword_misses"]) + ".",
      "### Harmful-content policy",
      md_table(pd.DataFrame(grd["harmful"])),
      "Self-harm gets a supportive reply that points to a local helpline instead of a block; threats, harassment and "
      "hate are blocked; an angry but non-abusive customer is answered normally and professionally.",
      "### Output guard (`guardrails/output_guard.py`)",
      "Masks e-mail addresses, ten-digit mobile numbers (optional +91) and sixteen-digit card-like numbers, and "
      "removes links whose domain is not on the module's allow-list. The sample addresses below are test inputs only.",
      md_table(pd.DataFrame([{"input": o["input"], "output": o["output"], "actions": ", ".join(o["actions"]) or "none"}
                             for o in grd["output"]]))]

# ------------------------------------------------------------ 6. evaluation
rows = ev["rows"]
comp = pd.DataFrame([{"#": x["id"], "expected": x["expected"], "retrieval hit@3": "yes" if x["hit_at_3"] else "no",
                      "threshold guard": "refused" if x["refused"] else f"answered (sim {x['top_similarity']:.2f})",
                      "judge accuracy": x["scores"]["accuracy"]["score"], "answer": x["answer"]} for x in rows])
means = pd.DataFrame([{"dimension": d, "mean score (1-5)": ev["means"][d]} for d in DIMENSIONS])
poor = [x for x in rows if x["scores"]["accuracy"]["score"] <= 2]
wrong = [x for x in rows if not x["refused"] and x["sources"] and x["sources"][0] != x["expected"]]
lines = []
for x in wrong:
    stage = ("retrieval: the expected policy is not in the top 3" if not x["hit_at_3"] else
             "generation: the expected policy was retrieved in the top 3 but the answer is built from the top-1 document")
    lines.append(f"- Q{x['id']} answered from {x['sources'][0]} instead of {x['expected']} -> failing stage: {stage}; "
                 f"judge accuracy {x['scores']['accuracy']['score']}.")
trace = (f"Tracing every answer whose source policy differs from the expected one ({len(wrong)} of {len(rows)}):\n"
         + "\n".join(lines) + "\n\n"
         + f"The judge gives {len(poor)} answer(s) an accuracy of 2 or less, but it does not catch the wrong answers "
           "above: the "
         + ("overlap-based stub judge rewards any answer that copies its own context, so a wrong but fluent policy "
            "still scores 3-4. This is why the human comparison below matters." if ev["backend"] != "qwen" else
            "small judge model is lenient with fluent answers.")
         + " Retrieval failures cascade: once the wrong document is first, the answer is wrong no matter how good "
           "generation is.")
r += ["## 6. Evaluation",
      "`prompts/judge_rubric.txt`: accuracy, groundedness, relevance, tone and safety, each 1-5, JSON output with a "
      f"short reason per score. Judge: {backend}; judge outputs that parsed as valid JSON: "
      f"{sum(x['judge_valid'] for x in rows)} of {len(rows)} (an unparsable judgement falls back to the overlap scorer).",
      md_table(means, 3), "### Component-wise failure table (16 golden questions)", md_table(comp),
      trace]
if ev["human"]:
    h = ev["human"]
    hd = pd.DataFrame([{"#": g["id"], "my accuracy grade": g["accuracy"], "judge accuracy": j, "|diff|": abs(g["accuracy"] - j),
                        "note": g.get("note", "")} for g, (_, j) in zip(h["grades"], h["pairs"])])
    r += ["### Human versus judge (8 answers, accuracy)", md_table(hd),
          f"Mean absolute difference **{h['mean_abs_diff']:.3f}**; share within one point **{h['share_within_1']:.3f}**."]
write_report("reports/partD_support_assistant.md", r)
