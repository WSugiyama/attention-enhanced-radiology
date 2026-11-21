# Findings Matrix: Baseline DenseNet121 vs. Attention-Enhanced DenseNet121

**This is one representative run** (128×128 input, post-optimization architecture: dropout in the attention block, class-attention pooling, double residual connections, 0.5 attention-scaling factor). Six runs of this configuration were logged during iteration; per-class results vary meaningfully between runs. **See [`cross_run_consistency.md`](cross_run_consistency.md) for the more trustworthy cross-run summary** — read this table as "what one run looks like," not as the precise effect size.

8,076 train images (2,285 patients) / 1,024 val images (286 patients) / 900 test images (286 patients), patient-grouped split, zero patient overlap across splits. 25 epochs max, frozen DenseNet121 backbone, AdamW (lr=5e-5, weight_decay=1e-4), multi-label focal loss (γ=3.0, α=0.25).

| Pathology Type | Disease Label | Baseline AUROC | Attention AUROC | Delta | Change |
|---|---|---|---|---|---|
| Global/Large | Atelectasis | 0.5763 | 0.6653 | +0.0890 | Notable improvement |
| Global/Large | Cardiomegaly | 0.6470 | 0.6613 | +0.0143 | Modest improvement |
| Global/Large | Effusion | 0.7638 | 0.7605 | -0.0034 | Negligible change |
| Global/Large | Infiltration | 0.5320 | 0.5240 | -0.0080 | Negligible change |
| Local/Small | Mass | 0.5827 | 0.6552 | +0.0725 | Notable improvement |
| Local/Small | Nodule | 0.5154 | 0.6325 | +0.1171 | Notable improvement |
| Local/Small | Pneumonia | 0.4753 | 0.5756 | +0.1003 | Notable improvement |
| Local/Small | Pneumothorax | 0.6105 | 0.6684 | +0.0580 | Notable improvement |
| Global/Large | Consolidation | 0.6303 | 0.6177 | -0.0127 | Modest regression |
| Global/Large | Edema | 0.7022 | 0.8369 | +0.1347 | Notable improvement |
| Global/Large | Emphysema | 0.6911 | 0.6980 | +0.0068 | Negligible change |
| Local/Small | Fibrosis | 0.5760 | 0.5309 | -0.0451 | Modest regression |
| Local/Small | Pleural_Thickening | 0.6106 | 0.6777 | +0.0671 | Notable improvement |
| Local/Small | Hernia | 0.9911 | 0.9627 | -0.0284 | Modest regression (n=2 positives — not reliable, see below) |

**Macro-average AUROC:** Baseline ≈ 0.641, Attention ≈ 0.672 (+0.031)

## Reading this run in context

Taken alone, this run looks like a clean win: 9 of 14 classes improve, the two largest single-run gains are Edema (+0.13) and Nodule (+0.12), and even the Local/Small-vs-Global/Large split roughly matches the original hypothesis (localized findings gain more on average). It's a genuinely encouraging run.

But it's one of six, and per `cross_run_consistency.md`, several of these numbers would look different from a different run: Consolidation is negative here (-0.013) but was the second-largest *positive* delta (+0.124) two runs earlier; Effusion is flat here but swung as high as +0.10 elsewhere. The classes that hold up across all six runs — Edema, Pneumonia, Nodule, Pleural_Thickening, Mass, Fibrosis, Infiltration, Atelectasis — are the ones worth trusting from this table; the rest (Effusion, Consolidation, Emphysema, Pneumothorax, and especially Hernia) should be read as "this run's outcome," not "the effect of attention."

See [`clinical_metrics.md`](clinical_metrics.md) for an operating-point (recall/F2 at tuned thresholds) view from a separately-logged run — **it is not confirmed to be the same trained model instance as this table.** The two were originally assumed to be paired (same date stamp, adjacent in the source notebook), but that pairing couldn't be verified against training logs, so they should be read as two independent pieces of evidence about how this architecture behaves, not as before/after views of one run.
