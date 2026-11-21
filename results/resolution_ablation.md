# Resolution Ablation: Does 224×224 Buy Anything Over 128×128?

Motivated by inconsistent regressions on Mass/Nodule/Consolidation at 128×128 across runs, the pipeline was re-run at the standard 224×224 input resolution (~4x the memory and compute per epoch, due to the quadratic scaling of self-attention over token count) to check whether more spatial detail would stabilize or improve the attention mechanism's effect.

| Pathology Type | Disease Label | Baseline AUROC | Attention AUROC | Delta |
|---|---|---|---|---|
| Global/Large | Atelectasis | 0.5071 | 0.6020 | +0.0949 |
| Global/Large | Cardiomegaly | 0.5205 | 0.6408 | +0.1202 |
| Global/Large | Effusion | 0.5951 | 0.6781 | +0.0830 |
| Global/Large | Infiltration | 0.5895 | 0.5409 | -0.0486 |
| Local/Small | Mass | 0.5848 | 0.5909 | +0.0061 |
| Local/Small | Nodule | 0.5885 | 0.5657 | -0.0228 |
| Local/Small | Pneumonia | 0.5253 | 0.5502 | +0.0248 |
| Local/Small | Pneumothorax | 0.5223 | 0.6233 | +0.1009 |
| Global/Large | Consolidation | 0.5345 | 0.6270 | +0.0924 |
| Global/Large | Edema | 0.5285 | 0.6430 | +0.1145 |
| Global/Large | Emphysema | 0.5428 | 0.6353 | +0.0925 |
| Local/Small | Fibrosis | 0.4859 | 0.5056 | +0.0197 |
| Local/Small | Pleural_Thickening | 0.4950 | 0.6121 | +0.1171 |
| Local/Small | Hernia | 0.4761 | 0.5888 | +0.1128 |

**Macro-average AUROC:** Baseline ≈ 0.531, Attention ≈ 0.601 (+0.070) — training time 2,367s (39.5m), vs. ~1,400-1,700s for a comparable 128×128 run.

## Reading this

At 224×224, the **baseline model's** AUROC drops substantially relative to its own 128×128 runs (e.g. Atelectasis baseline 0.51 here vs. 0.58-0.70 at 128×128) — this looks less like "224×224 hurts the baseline" and more like the frozen-backbone/short-training-budget setup (25 epochs, no LR adjustment for the larger input) being under-tuned for the higher resolution, since nothing about the backbone architecture should perform *worse* with more spatial detail available. The attention model's absolute numbers here are comparable to its 128×128 runs, and the two classes the local-finding hypothesis cares most about — Mass and Nodule — show negligible-to-negative deltas at this resolution, no better than at 128×128.

**Conclusion: the 4x compute cost of 224×224 didn't buy a clearer or more stable result** than 128×128 in this setup. That's a legitimate negative finding worth keeping rather than discarding — it suggests that for this architecture and training budget, the bottleneck is elsewhere (more data, backbone fine-tuning, more epochs) rather than input resolution, and that further iteration should stay at 128×128 for faster experimentation until those other constraints are addressed.
