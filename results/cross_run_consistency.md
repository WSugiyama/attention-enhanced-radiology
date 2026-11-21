# Cross-Run Consistency: Does Attention Reliably Help?

A single train/eval run of a frozen-backbone model on a ~900-image test set is a noisy estimate — AUROC on a class with 10-40 positive test examples can swing substantially between runs from initialization and data-order randomness alone, even with no code changes. **Seven** 128×128 and 224x224 runs are aggregated here: six logged during the original Colab + local iterations (dropout placement, class-attention pooling, residual scaling — see the project writeup for the full change log), plus one independent local reproduction of the cleaned-up repo code (`Run7_local_repro`, same architecture/hyperparameters, same machine, no shared random state with the earlier runs). Looking at the *distribution* of the baseline→attention AUROC delta across all seven, rather than any single run, is a more honest read of what the architecture change actually buys.

| Pathology | Mean Δ AUROC | Min Δ | Max Δ | Runs improved | Verdict |
|---|---|---|---|---|---|
| Edema | +0.111 | +0.040 | +0.178 | 7 / 7 | **Consistently improves** — the only class positive in every single run; the most reliable result in the study |
| Pneumonia | +0.132 | -0.018 | +0.311 | 6 / 7 | **Consistently improves** — also the largest average gain, though high variance |
| Cardiomegaly | +0.032 | +0.002 | +0.071 | 7 / 7 | **Consistently improves**, but small/negligible magnitude in most runs |
| Nodule | +0.063 | -0.044 | +0.117 | 6 / 7 | Consistently improves |
| Pleural_Thickening | +0.053 | -0.045 | +0.119 | 6 / 7 | Consistently improves |
| Atelectasis | +0.049 | -0.002 | +0.094 | 6 / 7 | Consistently improves |
| Mass | +0.047 | -0.051 | +0.092 | 6 / 7 | Consistently improves |
| Infiltration | +0.034 | -0.008 | +0.073 | 6 / 7 | Consistently improves |
| Effusion | +0.030 | -0.023 | +0.102 | 5 / 7 | Leans positive — small, not fully consistent |
| Consolidation | +0.031 | -0.087 | +0.124 | 5 / 7 | Leans positive — wide swings, not fully consistent |
| Emphysema | +0.035 | -0.066 | +0.137 | 4 / 7 | Mixed — no reliable direction |
| Pneumothorax | +0.024 | -0.044 | +0.130 | 3 / 7 | Mixed — leans toward no effect / slight regression risk |
| Fibrosis | +0.015 | **-0.130** | +0.124 | 5 / 7 | **Downgraded to mixed** — a majority of runs are positive, but the local-repro run produced the single largest regression seen anywhere in this table, which undercuts confidence in the earlier "consistently improves" read |
| Hernia | +0.028 | -0.089 | +0.196 | 5 / 7 | **Unstable** — swings across a ±0.2 range; test set has only 2 positive Hernia cases, so this metric is close to un-interpretable at this sample size |

## What changed with the 7th run

The independent local reproduction (different machine, same code/hyperparameters) mostly **confirmed** the existing pattern rather than overturning it — Edema, Pneumonia, Mass, Nodule, Atelectasis, and Infiltration all landed positive again, right where the prior six runs would have predicted. Two things moved:

- **Fibrosis** went from "consistently improves" (5/6 runs positive) to **mixed**. The local run produced -0.130, the largest single regression anywhere in this study, on a class with only 15 positive test examples — small enough that one bad run should meaningfully change how much you trust the class, and it did.
- **Cardiomegaly** is now positive in all 7 runs, but its 7th data point (+0.071) is more than double the previous max (+0.046) — worth knowing, but a single outlier isn't enough to say the effect is actually larger than previously estimated, just that the true effect (if any beyond noise) is still uncertain within a wider range than 6 runs suggested.

## What this actually supports

- **8 of 14 classes improve in ≥6 of 7 runs** — attention gives a real, direction-consistent benefit on most pathologies, including several localized ones the original hypothesis targeted (Mass, Nodule, Pleural_Thickening).
- **Edema is the standout** — the only class positive in every run, by a meaningful margin (+0.11 average). It's a *global/large* finding, not a localized one, so the "attention specifically helps localized findings" hypothesis is only partially supported — it also reliably helps at least one large-structure class.
- **6 of 14 classes (Effusion, Consolidation, Emphysema, Pneumothorax, Fibrosis, Hernia) don't have a reliable direction** at this sample size. Any single-run table (including the one published in `findings_matrix.md`) will make several of these look like a clear win or loss; on the current evidence, they aren't.
- **Hernia numbers should not be trusted at this sample size**, full stop. With 2 positive test examples, a single misclassified case swings AUROC by roughly 0.5.

**Bottom line, updated:** the defensible claim is that attention shows a real, mostly-consistent benefit on 8 of 14 classes (Edema and Pneumonia most reliably, Cardiomegaly consistently but small), no reliable effect on the rest, and — as of this 7th run — Fibrosis should be moved out of the "reliable" bucket rather than left there on the strength of 5/6 early runs. That's a narrower, more cautious claim than either the abstract of any single run or the original 6-run summary would suggest, and it's a better one for deciding what to try next: it says where to trust the architecture, where more data or more runs are needed before trusting it, and where the sample size (Hernia) is the actual limiting factor, not the architecture.
