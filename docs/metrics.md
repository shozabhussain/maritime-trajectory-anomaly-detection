# Evaluation Metrics

This document describes the metrics used in `evaluate.py` to assess the LSTM-Autoencoder anomaly detection model on the DTU dataset.

---

## How scoring works

The model is an LSTM-Autoencoder trained on normal AIS trajectories. At evaluation time it tries to reconstruct every trajectory. The **anomaly score** is the reconstruction error — anomalous vessels deviate from learned normal patterns, so their scores are higher. All metrics compare these scores (or a threshold applied to them) against ground-truth labels from the DTU dataset.

---

## Threshold-independent metrics

These evaluate ranking quality — how well the model separates anomalies from normal trajectories — regardless of where the decision cutoff is set. Use these to compare model configurations.

### ROC-AUC

- **Computation:** Area under the ROC curve (True Positive Rate vs. False Positive Rate swept across all thresholds).
- **Interpretation:** Probability that a randomly chosen anomaly receives a higher score than a randomly chosen normal trajectory. 0.5 = random, 1.0 = perfect.
- **Baseline:** `BASELINE_AUC = 0.79` — the model must exceed this to be considered an improvement (`beats_baseline` flag).
- **Use for tuning:** Primary headline metric. Compare architectures, hidden sizes, sequence lengths, or feature sets without worrying about threshold choice.

### PR-AUC (Average Precision)

- **Computation:** Area under the Precision-Recall curve.
- **Interpretation:** How useful the model's ranking is specifically for the anomaly class.
- **Why it matters:** The DTU dataset is class-imbalanced (few anomalies). ROC-AUC can look good even when many false positives are produced. PR-AUC drops sharply in that case, making it a stricter and more honest metric on imbalanced data.
- **Use for tuning:** Watch alongside ROC-AUC. A large gap (ROC-AUC high, PR-AUC low) indicates the model struggles specifically with the rare anomaly class.

---

## Threshold-dependent metrics

These require a fixed cutoff score. Trajectories with a score above the threshold are predicted anomalous; below it, normal. Use `find_best_f1_threshold()` to pick the threshold that maximises F1 rather than guessing.

### Precision

```text
Precision = TP / (TP + FP)
```

Of all trajectories the model flagged as anomalous, how many actually were?  
**Low precision** → too many false alarms, the model is trigger-happy.

### Recall (Sensitivity)

```text
Recall = TP / (TP + FN)
```

Of all actual anomalies, how many did the model catch?  
**Low recall** → real anomalies are being missed.

### F1 Score

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

Harmonic mean of Precision and Recall. Only high when both are reasonable. This is the main threshold-dependent metric to optimise.

`find_best_f1_threshold()` sweeps the PR curve to find the threshold that maximises F1 — use that value rather than a manual guess.

### Confusion Matrix

| | Predicted Normal | Predicted Anomaly |
| --- | --- | --- |
| **Actually Normal** | TN | FP |
| **Actually Anomaly** | FN | TP |

- **TP** — anomaly correctly flagged
- **FP** — normal trajectory wrongly flagged
- **TN** — normal trajectory correctly passed
- **FN** — anomaly missed entirely

---

## Feature errors

`compute_feature_errors()` returns per-feature reconstruction error (lat, lon, SOG, COG sin/cos, heading sin/cos) broken out individually. This is not a classification metric — it is used for diagnostics:

- Which feature drives the anomaly score?
- Useful for deciding whether to weight features differently in the training loss.
