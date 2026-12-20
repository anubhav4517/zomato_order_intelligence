"""Part B Stage 3: PyTorch neural-network challenger to the Stage 2 cancellation model.

Run from the repository root:  PYTHONPATH=. python scripts/partB_neural.py
"""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.neural import CancelMLP, param_count_formula
from src.utils import SEED, md_table, set_seed, write_report

set_seed()
torch.manual_seed(SEED)
COST_FN, COST_FP = 120, 15
MAX_EPOCHS, PATIENCE, BATCH = 60, 8, 256


def cost_per_1000(y, flag):
    fn = int(((y == 1) & (flag == 0)).sum())
    fp = int(((y == 0) & (flag == 1)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def best_threshold(y, prob):
    """Same rule as Stage 2: sweep 0.05..0.95 and take the cheapest threshold."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [cost_per_1000(y, (prob >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def summary(y, prob, thr):
    flag = (prob >= thr).astype(int)
    tp = int(((y == 1) & (flag == 1)).sum())
    return {"PR-AUC": average_precision_score(y, prob), "threshold": thr,
            "recall": tp / max(int((y == 1).sum()), 1), "precision": tp / max(int(flag.sum()), 1),
            "cost_inr_per_1000": cost_per_1000(y, flag)}


# ------------------------------------------------------------ data: the SAME fitted Stage 2 preprocessing
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
stage2 = joblib.load("models/cancel_pipeline.joblib")
stage2_thr = json.load(open("models/cancel_threshold.json"))["threshold"]


def to_matrix(df):
    """build_features + the fitted Stage 2 ColumnTransformer, as a dense float32 array."""
    X = stage2.named_steps["prep"].transform(stage2.named_steps["features"].transform(df))
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


X_all, y_all = to_matrix(train), train["cancelled"].to_numpy()
X_te, y_te = to_matrix(test), test["cancelled"].to_numpy()
X_tr, X_val, y_tr, y_val = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
print("input features:", X_tr.shape[1], "| train", len(y_tr), "| validation", len(y_val), "| test", len(y_te))

# ------------------------------------------------------------ task 17: model and parameter count
model = CancelMLP(X_tr.shape[1])
by_formula = param_count_formula(X_tr.shape[1])
by_torch = sum(p.numel() for p in model.parameters())
assert by_formula == by_torch
print(f"parameters by formula = {by_formula} | by torch = {by_torch}")

# ------------------------------------------------------------ task 18-20: loss, optimiser, loop
pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))
X_val_t = torch.from_numpy(X_val)


def predict_logits(net, X):
    net.eval()
    with torch.no_grad():                    # evaluation without gradient tracking
        return net(torch.as_tensor(X)).numpy()


epochs, best_ap, best_epoch, wait = [], -1.0, 0, 0
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()                # 1. zero the gradients
        logits = model(xb)                   # 2. forward pass
        loss = loss_fn(logits, yb)           # 3. loss
        loss.backward()                      # 4. backward pass
        optimizer.step()                     # 5. optimiser step
        total += loss.item() * len(yb)
    val_ap = average_precision_score(y_val, predict_logits(model, X_val_t))
    lr_now = optimizer.param_groups[0]["lr"]
    scheduler.step(val_ap)
    improved = val_ap > best_ap
    if improved:
        best_ap, best_epoch, wait = val_ap, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
    epochs.append({"epoch": epoch, "train_loss": total / len(y_tr), "val_pr_auc": val_ap, "lr": lr_now,
                   "note": "best so far (saved)" if improved else ""})
    print(f"epoch {epoch:2d} loss={total / len(y_tr):.4f} val_pr_auc={val_ap:.4f} lr={lr_now:.6f}")
    if wait >= PATIENCE:
        epochs[-1]["note"] = f"early stop: no improvement for {PATIENCE} epochs"
        print(f"early stopping at epoch {epoch}; best epoch {best_epoch} val PR-AUC {best_ap:.4f}")
        break

# ------------------------------------------------------------ checkpoint reload check
fresh = CancelMLP(X_tr.shape[1])
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
model.load_state_dict(torch.load("models/cancel_mlp.pt"))
diff = np.abs(predict_logits(fresh, X_val_t) - predict_logits(model, X_val_t)).max()
assert diff < 1e-6
print(f"checkpoint reload: max |logit difference| on validation = {diff:.2e} (< 1e-6)")

# ------------------------------------------------------------ task 21: test comparison
sigmoid = lambda z: 1 / (1 + np.exp(-z))
nn_thr = best_threshold(y_val, sigmoid(predict_logits(fresh, X_val_t)))   # chosen on validation, not test
nn_res = summary(y_te, sigmoid(predict_logits(fresh, X_te)), nn_thr)
s2_res = summary(y_te, stage2.predict_proba(test)[:, 1], stage2_thr)
cmp = pd.DataFrame([{"model": "Stage 2 (" + json.load(open("models/cancel_threshold.json"))["model"] + ")", **s2_res},
                    {"model": "MLP challenger", **nn_res}])
print(cmp.round(4).to_string(index=False))
nn_wins = nn_res["cost_inr_per_1000"] < s2_res["cost_inr_per_1000"] and nn_res["PR-AUC"] > s2_res["PR-AUC"]
rec = (("Serve the MLP: it beats the Stage 2 model on both PR-AUC "
        f"({nn_res['PR-AUC']:.3f} vs {s2_res['PR-AUC']:.3f}) and cost ({nn_res['cost_inr_per_1000']:.0f} vs "
        f"{s2_res['cost_inr_per_1000']:.0f} INR per 1,000 orders), although it is harder to explain, so keep SHAP "
        "on the tree model for audits.") if nn_wins else
       ("Serve the Stage 2 model. The MLP does not beat it on both headline numbers (PR-AUC "
        f"{nn_res['PR-AUC']:.3f} vs {s2_res['PR-AUC']:.3f}; cost {nn_res['cost_inr_per_1000']:.0f} vs "
        f"{s2_res['cost_inr_per_1000']:.0f} INR per 1,000 orders). The Stage 2 pipeline is a single "
        "scikit-learn file whose individual decisions operations staff can inspect with SHAP (Stage 2 task 15), "
        "it needs no PyTorch at serving time, and it is cheaper "
        "to retrain and monitor. A neural network only earns its extra complexity when it clearly lowers the "
        "business cost, which it does not do here."))
print("recommendation words:", len(rec.split()))
report = ["# Part B Stage 3 - Neural-network challenger (PyTorch)",
          "All numbers are printed by `scripts/partB_neural.py`.",
          "## Architecture",
          f"`src/neural.py::CancelMLP`: {X_tr.shape[1]} inputs (the fitted Stage 2 preprocessing, dense) -> Linear 64 "
          "-> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (no batch norm or ReLU on the output). "
          "All linear layers use He (Kaiming normal) initialisation, biases start at zero.",
          f"Parameter count by formula: ({X_tr.shape[1]}x64+64) + (64x32+32) + (32x1+1) + batch norm 2x64 + 2x32 = "
          f"**{by_formula}**; `sum(p.numel())` = **{by_torch}** (asserted equal).",
          "## Training",
          f"Loss: `BCEWithLogitsLoss(pos_weight={pos_weight.item():.3f})` (negatives/positives). Optimiser: Adam, "
          "lr 1e-3. DataLoader batch 256 with shuffling. Each batch: zero_grad -> forward -> loss -> backward -> "
          "step. Evaluation under `torch.no_grad()`. Validation: 20% of the training set, stratified, seed 42. "
          f"Scheduler: ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3). Early stopping: patience "
          f"{PATIENCE}, cap {MAX_EPOCHS} epochs.",
          md_table(pd.DataFrame(epochs), 5),
          f"Best epoch **{best_epoch}** (validation PR-AUC {best_ap:.4f}); its weights are in `models/cancel_mlp.pt`. "
          f"Reloaded into a fresh model, the validation logits match within {diff:.1e} (asserted < 1e-6).",
          "## Test comparison",
          f"Each model's threshold comes from the Stage 2 cost rule on data other than the test set: Stage 2 used "
          f"training out-of-fold probabilities ({stage2_thr:.2f}); the MLP uses its validation predictions ({nn_thr:.2f}).",
          md_table(cmp),
          "## Recommendation", rec]
write_report("reports/partB_neural_challenger.md", report)
