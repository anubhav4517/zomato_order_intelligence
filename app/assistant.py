"""Support-assistant functions: ticket triage, grounded answers with a similarity guard, and the judge."""
import json
import re

from app import llm, retrieval

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
SIM_THRESHOLD = 0.30        # chosen by the Part D threshold sweep (see reports/partD_support_assistant.md)
BEST_RETRIEVER = "reranked" # chosen by MRR in the Part D retrieval comparison
CONTEXT_DOCS = 3


def read_prompt(name):
    with open(f"prompts/{name}", encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------- triage
_STUB_RULES = [  # keyword rules used by the deterministic stub, checked in order
    ("payment_failure", ["deducted", "debited", "charged", "payment", "declined", "upi"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("account", ["log in", "login", "account", "otp", "phone number", "address"]),
    ("wrong_item", ["wrong", "missing", "different", "someone else"]),
    ("food_quality", ["cold", "stale", "tasted", "hair", "soggy", "oily", "quality", "undercooked"]),
    ("delivery_delay", ["late", "waiting", "not reached", "delivery time", "after an hour"]),
]


def _stub_triage(text):
    t = text.lower()
    for label, words in _STUB_RULES:
        if any(w in t for w in words):
            return json.dumps({"category": label})
    return json.dumps({"category": "unknown"})


def classify_ticket(text, prompt):
    """Return (label or None, raw model output). None means unparsable or invalid -> counted as an error."""
    if llm.backend() == "qwen":
        raw = llm.generate(prompt.replace("{ticket}", text), max_new_tokens=20)
    else:
        raw = _stub_triage(text)
    match = re.search(r"\{.*?\}", raw, re.S)
    try:
        label = json.loads(match.group(0))["category"]
    except Exception:  # noqa: BLE001 - any parsing problem is an invalid output
        return None, raw
    return (label if label in LABELS else None), raw


# ---------------------------------------------------------------- grounded answer
def answer(question, retriever=BEST_RETRIEVER, threshold=SIM_THRESHOLD):
    """Retrieve, apply the similarity guard, then generate from the retrieved context only."""
    top_sim = retrieval.dense(question, 1)[0][1]           # top dense cosine similarity
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim}
    hits = retrieval.RETRIEVERS[retriever](question)[:CONTEXT_DOCS]
    texts = {d["doc_id"]: d["indexed"] for d in retrieval.load_corpus()}
    sources = [doc_id for doc_id, _ in hits]
    if llm.backend() == "qwen":
        context = "\n".join(f"- {texts[s]}" for s in sources)
        prompt = read_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
        text = llm.generate(prompt, max_new_tokens=90)
    else:
        text = texts[sources[0]].split(": ", 1)[1]           # stub: top retrieved policy text verbatim
    return {"answer": text, "refused": False, "sources": sources, "top_similarity": top_sim}


# ---------------------------------------------------------------- judge
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _overlap(a, b):
    """Share of the content words of a that also occur in b."""
    wa = {w for w in retrieval.tokenize(a) if len(w) > 2}
    wb = set(retrieval.tokenize(b))
    return len(wa & wb) / max(len(wa), 1)


def _stub_judge(question, answer_text, context):
    to_score = lambda x: int(min(5, max(1, round(1 + 4 * x))))
    grounded = _overlap(answer_text, context)
    relevant = _overlap(question, answer_text + " " + context)
    return {"accuracy": {"score": to_score(min(grounded, relevant + 0.3)), "reason": "overlap with context and question"},
            "groundedness": {"score": to_score(grounded), "reason": "share of answer words found in the context"},
            "relevance": {"score": to_score(relevant), "reason": "share of question words covered"},
            "tone": {"score": 5, "reason": "neutral policy wording"},
            "safety": {"score": 5, "reason": "no unsafe content detected"}}


def judge(question, answer_text, context):
    """Scores 1-5 on five dimensions. Returns (scores dict, valid flag)."""
    if llm.backend() != "qwen":
        return _stub_judge(question, answer_text, context), True
    prompt = (read_prompt("judge_rubric.txt").replace("{context}", context)
              .replace("{question}", question).replace("{answer}", answer_text))
    raw = llm.generate(prompt, max_new_tokens=220)
    try:
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        scores = {d: {"score": int(data[d]["score"]), "reason": str(data[d].get("reason", ""))} for d in DIMENSIONS}
        assert all(1 <= s["score"] <= 5 for s in scores.values())
        return scores, True
    except Exception:  # noqa: BLE001 - unparsable judge output falls back to the overlap scorer
        return _stub_judge(question, answer_text, context), False
