# Operating-Point Metrics: F2-Optimized Thresholds

AUROC is threshold-independent, so it doesn't say what happens at an actual decision point. This applies a per-class threshold chosen on the validation set to maximize F2-score (recall-weighted — missing a positive finding is costlier than a false alarm) subject to a minimum-precision floor (P ≥ 0.05, relaxed to P ≥ 0.01 for the rarest classes), then reports recall and F2 on the held-out test set, for a 128×128 attention-model training run from the same project.

**This is not confirmed to be the same trained model instance as the run in `findings_matrix.md`.** The two were initially assumed to be paired (matching date stamps, adjacent tables in the source material), but that assumption couldn't be verified against training logs — the source notebook logged this kind of threshold-tuning pass multiple times against what may have been different underlying checkpoints. Read this table as "what threshold tuning looks like for this architecture on this task," not as the specific operating point of the AUROC numbers in `findings_matrix.md`.

**Macro F2: 0.2176 | Macro Recall: 0.5249**

| Disease Label | Threshold | Test Recall | Test F2 |
|---|---|---|---|
| Atelectasis | 0.227 | 0.7126 | 0.4122 |
| Cardiomegaly | 0.310 | 0.1212 | 0.1042 |
| Effusion | 0.337 | 0.6633 | 0.4717 |
| Infiltration | 0.271 | 0.9431 | 0.4507 |
| Mass | 0.132 | 0.7568 | 0.1947 |
| Nodule | 0.324 | 0.5435 | 0.2515 |
| Pneumonia | 0.135 | 0.3000 | 0.0676 |
| Pneumothorax | 0.251 | 0.3125 | 0.1916 |
| Consolidation | 0.266 | 0.1739 | 0.1000 |
| Edema | 0.279 | 0.5000 | 0.2326 |
| Emphysema | 0.356 | 0.3158 | 0.2419 |
| Fibrosis | 0.103 | 0.2667 | 0.0794 |
| Pleural_Thickening | 0.157 | 0.7391 | 0.1657 |
| Hernia | 0.150 | 1.0000 | 0.0820 |

## Reading this honestly

Macro F2 of 0.22 and macro recall of 0.52 are modest but real — several clinically important classes reach usable recall at their tuned threshold: Infiltration 0.94, Atelectasis 0.71, Mass 0.76, Effusion 0.66, Pleural_Thickening 0.74. Others stay weak even after threshold tuning (Cardiomegaly 0.12, Consolidation 0.17, Pneumonia 0.30, Fibrosis 0.27) — a threshold search can surface a model's existing signal but can't manufacture signal it never learned. Hernia's 1.0 recall is a single caught case out of 2 positives, not a stable result.

This run used a lower, class-adaptive precision floor and a different threshold search than earlier iterations (see the project writeup's optimization log for the full sequence of fixes); rerunning this same search on a different training run produced macro F2/recall as low as 0.19/0.46 in other logged runs, consistent with the run-to-run variability documented in `cross_run_consistency.md`. Treat the macro numbers above as representative of a good run, not a guaranteed operating point.

## Known issue: confusion matrices not included

Per-class confusion matrix plots were generated during this project, but they don't agree with the recall numbers above at the same thresholds — several classes that show substantial recall in this table (e.g. Atelectasis 0.71, Mass 0.76, Infiltration 0.94) show **zero true positives** in the corresponding confusion matrix. That's a real inconsistency between the two evaluation code paths, not just presentation noise, and it hasn't been root-caused yet (most likely candidates: stale model weights reloaded before the confusion-matrix pass, or a probability array computed from a different dataset ordering than the one used for the threshold report).

Rather than publish plots that visibly contradict the metrics next to them, they're left out of this repo until the discrepancy is resolved. This is on the list in the main README's "what I'd change next."
