"""Small helpers used by every script: Markdown tables, hashing, seeding."""
import hashlib
import random

import numpy as np

SEED = 42  # every random seed in the project (the data generator keeps 2026)


def set_seed(seed=SEED):
    """Fix the Python and NumPy random generators."""
    random.seed(seed)
    np.random.seed(seed)


def fmt(value, digits=4):
    """Format one cell for a Markdown table."""
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "nan"
        return f"{value:.{digits}f}"
    return str(value)


def md_table(df, digits=4, index=False):
    """Turn a pandas DataFrame into a Markdown table (no extra dependency needed)."""
    if index:
        df = df.reset_index()
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v, digits) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep] + rows)


def sha256_file(path):
    """SHA-256 hash of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_report(path, parts):
    """Write a list of Markdown blocks to a report file."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts).strip() + "\n")
    print(f"report written: {path}")
