"""Local language model (Qwen2.5-0.5B-Instruct on CPU) with a deterministic stub fallback.

Backend choice, via the environment variable ZOMATO_LLM:
  "qwen" -> load the model (fail loudly if impossible)
  "stub" -> never load a model; callers use their deterministic rule-based fallback
  "auto" (default) -> try Qwen, fall back to the stub if loading fails (for example too little memory)
Any other value is treated as "auto" with a warning.
"""
import logging
import os
import threading

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_VALID_CHOICES = {"qwen", "stub", "auto"}

log = logging.getLogger(__name__)

_lock = threading.Lock()
_STATE = {"loaded": False, "model": None, "tokenizer": None, "backend": None}


def backend():
    """Return 'qwen' or 'stub', loading the model the first time it is needed."""
    if not _STATE["loaded"]:
        with _lock:  # only one thread loads the model; others wait for the result
            if not _STATE["loaded"]:
                _load()
    return _STATE["backend"]


def _load():
    raw = os.environ.get("ZOMATO_LLM", "auto").strip().lower()
    if raw in _VALID_CHOICES:
        choice = raw
    else:
        log.warning("Unknown ZOMATO_LLM=%r; using 'auto'", raw)
        choice = "auto"

    if choice == "stub":
        _STATE.update(backend="stub", loaded=True)
        return

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(42)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).eval()
    except Exception as err:  # noqa: BLE001 - any failure means "use the stub" unless qwen was forced
        if choice == "qwen":
            raise
        log.warning("Qwen could not be loaded (%s); using the deterministic stub", type(err).__name__)
        _STATE.update(backend="stub", loaded=True)
        return

    _STATE.update(tokenizer=tokenizer, model=model, backend="qwen", loaded=True)


def generate(prompt, max_new_tokens=64, system=None):
    """Greedy (deterministic) generation from one user prompt. Only valid when backend() == 'qwen'."""
    import torch

    if backend() != "qwen":
        raise RuntimeError("generate() called while the stub backend is active")
    tok, model = _STATE["tokenizer"], _STATE["model"]
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()