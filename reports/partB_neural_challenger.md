# Part B Stage 3 - Neural-network challenger (PyTorch)

All numbers are printed by `scripts/partB_neural.py`.

## Architecture

`src/neural.py::CancelMLP`: 35 inputs (the fitted Stage 2 preprocessing, dense) -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (no batch norm or ReLU on the output). All linear layers use He (Kaiming normal) initialisation, biases start at zero.

Parameter count by formula: (35x64+64) + (64x32+32) + (32x1+1) + batch norm 2x64 + 2x32 = **4609**; `sum(p.numel())` = **4609** (asserted equal).

## Training

Loss: `BCEWithLogitsLoss(pos_weight=14.277)` (negatives/positives). Optimiser: Adam, lr 1e-3. DataLoader batch 256 with shuffling. Each batch: zero_grad -> forward -> loss -> backward -> step. Evaluation under `torch.no_grad()`. Validation: 20% of the training set, stratified, seed 42. Scheduler: ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3). Early stopping: patience 8, cap 60 epochs.

| epoch | train_loss | val_pr_auc | lr | note |
|---|---|---|---|---|
| 1 | 1.28303 | 0.22530 | 0.00100 | best so far (saved) |
| 2 | 1.14859 | 0.26346 | 0.00100 | best so far (saved) |
| 3 | 1.08940 | 0.27420 | 0.00100 | best so far (saved) |
| 4 | 1.06017 | 0.28473 | 0.00100 | best so far (saved) |
| 5 | 1.03066 | 0.29184 | 0.00100 | best so far (saved) |
| 6 | 1.00658 | 0.29932 | 0.00100 | best so far (saved) |
| 7 | 0.98277 | 0.29018 | 0.00100 |  |
| 8 | 0.96695 | 0.29612 | 0.00100 |  |
| 9 | 0.94952 | 0.29148 | 0.00100 |  |
| 10 | 0.93619 | 0.28498 | 0.00100 |  |
| 11 | 0.92448 | 0.28868 | 0.00050 |  |
| 12 | 0.91482 | 0.28400 | 0.00050 |  |
| 13 | 0.90075 | 0.28556 | 0.00050 |  |
| 14 | 0.89550 | 0.28256 | 0.00050 | early stop: no improvement for 8 epochs |

Best epoch **6** (validation PR-AUC 0.2993); its weights are in `models/cancel_mlp.pt`. Reloaded into a fresh model, the validation logits match within 0.0e+00 (asserted < 1e-6).

## Test comparison

Each model's threshold comes from the Stage 2 cost rule on data other than the test set: Stage 2 used training out-of-fold probabilities (0.61); the MLP uses its validation predictions (0.67).

| model | PR-AUC | threshold | recall | precision | cost_inr_per_1000 |
|---|---|---|---|---|---|
| Stage 2 (e_xgb_scale_pos_weight) | 0.3240 | 0.6100 | 0.5541 | 0.2296 | 5342.8094 |
| MLP challenger | 0.2914 | 0.6700 | 0.4777 | 0.2542 | 5493.3110 |

## Recommendation

Serve the Stage 2 model. The MLP does not beat it on both headline numbers (PR-AUC 0.291 vs 0.324; cost 5493 vs 5343 INR per 1,000 orders). The Stage 2 pipeline is a single scikit-learn file whose individual decisions operations staff can inspect with SHAP (Stage 2 task 15), it needs no PyTorch at serving time, and it is cheaper to retrain and monitor. A neural network only earns its extra complexity when it clearly lowers the business cost, which it does not do here.
