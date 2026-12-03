# Attention-Enhanced Radiology: Does Spatial Attention Rescue Localized Findings from Global Average Pooling?

A controlled ablation study comparing a standard DenseNet121 chest X-ray classifier against the same backbone augmented with a custom multi-scale spatial attention (MSSA) block, on the NIH ChestX-ray14 multi-label pathology classification task — run six times at 128×128 resolution and across 224×224 cohort-seed splits to separate real architectural effect from run-to-run and split-to-split noise.

**This is an ablation study, not a finished model**, and I've kept it that way on purpose. The headline result is real but narrower than a single run would suggest: attention reliably helps about 8 of 14 pathologies (most reliably Edema and Pneumonia), shows no consistent effect on 4, and produces unusable signal on the rarest class regardless of architecture. That pattern — and being able to say which parts of it are trustworthy — is the actual finding.

## Motivation

Chest X-ray pathologies vary enormously in spatial footprint: Cardiomegaly can occupy up to ~60% of the image, while an early lung nodule may occupy under 2%. A backbone that ends in global average pooling computes one mean activation per channel across the whole spatial grid — which means a large, high-contrast finding like an enlarged heart dominates that mean by construction, while a small nodule's signal gets averaged away before the classifier ever sees it. This isn't just a capacity problem, it's closer to Simpson's Paradox: the local truth (an anomaly exists in one region) gets reversed or erased by the aggregate statistic. Standard architectures also compound this by downsampling — the very operation that builds high-level semantic abstraction for large structures actively destroys the minority spatial signal that small pathologies depend on.

The hypothesis: replacing (or supplementing) global average pooling with attention over the backbone's spatial feature maps should recover ranking performance specifically on localized findings, without sacrificing performance on global/large findings that GAP already handles well.

## Related work

Baltruschat et al. (2019) found that ImageNet-pretrained DenseNet121 fine-tuning outperformed training from scratch on chest X-ray classification despite the domain gap between natural and medical images, and that incorporating non-image (patient) metadata with a ResNet-38 backbone gave the best overall AUROC across the 14 pathologies in their comparison. The MSSA block here borrows its self-attention mechanism from the general attention/CBAM literature (Woo et al., 2018) rather than a chest-X-ray-specific design. More recent work (Wang et al., 2026) proposes dual-branch multi-scale attention specifically for this multi-label setting, which frames the same feature-coupling problem this project targets. Full references at the bottom.

## Architecture

Both models share a frozen, ImageNet-pretrained DenseNet121 backbone.

- **Baseline:** backbone → global average pool → linear classifier.
- **Attention-enhanced:** backbone → `MultiScaleSpatialAttention`, which takes two intermediate feature maps (a mid-level and the final backbone feature map), projects/downsamples them to a shared resolution, flattens both into a token sequence with learned positional embeddings, and runs multi-head self-attention with residual connections over the combined sequence. Output pooling mixes mean (global context) and max (peak/localized signal) statistics over the token sequence. The attention output is concatenated with the backbone's own pooled features (down-weighted 0.5x) before the final classifier, so the attention branch supplements rather than replaces the backbone's global context.

See [`src/models.py`](src/models.py) for the implementation. The attention block's token counts are derived dynamically from the actual backbone feature map shapes rather than hard-coded, so it works correctly at any input resolution (the original notebook had this hard-coded for one resolution, which caused a resolution/filename inconsistency — fixed during cleanup).

## Data & training setup

- **Cohort:** patient-grouped 10,000-image NIH ChestX-ray14 sample — 8,076 train images (2,285 patients) / 1,024 val images (286 patients) / 900 test images (286 patients). Splits are computed at the patient level and verified to have zero patient overlap, so no patient's images appear in more than one split.
- **Class imbalance:** severe and uneven across the 14 pathologies and varies by split seed — the 128×128 reference split had as few as 2 positive Hernia cases and 10 positive Pneumonia cases (versus 123 for Infiltration), while the 224×224 test splits had 1 Hernia / 9 Pneumonia / 155 Infiltration (`findings_matrix_seed42.csv`) and 0 Hernia / 9 Pneumonia / 166 Infiltration (`data123_findings_seed42.csv`). Low positive counts widen patient-level bootstrap confidence intervals and limit how much any single-split rare-class metric should be trusted.
- **Loss:** multi-label focal loss (γ=3.0, α=0.25) in place of binary cross-entropy, to push the network toward hard/minority-class examples instead of majority-class suppression.
- **Optimizer:** AdamW, lr=5e-5, weight_decay=1e-4, with `ReduceLROnPlateau` and early stopping on validation AUROC.
- **Backbone:** frozen (not fine-tuned) — isolates the effect of the attention block, though it's also a real capacity constraint (see "what I'd change next").
- **Budget:** 25 epochs max, batch size 16, identical across baseline/attention runs for a controlled comparison.

## Results

Key result files, because a single table overstates what any one run tells you:

1. **[`results/cross_run_consistency.md`](results/cross_run_consistency.md) — start here.** Aggregates six 128×128 runs to separate real architectural effect from run-to-run noise. This is the most trustworthy summary in the repo.
2. **[`results/findings_matrix.md`](results/findings_matrix.md)** — one representative 128×128 run's per-class AUROC, with notes on where it agrees/disagrees with the cross-run pattern.
3. **[`results/clinical_metrics.md`](results/clinical_metrics.md)** — F2-optimized decision thresholds and recall from a separately-logged 128×128 run (AUROC is threshold-independent and doesn't say what happens at an actual operating point). **Not confirmed to be the same trained model as #2** — see the note at the top of that file.
4. **[`results/resolution_ablation.md`](results/resolution_ablation.md)** — the second headline finding: a 224×224 run (~4x the compute of 128×128) that did not produce a clearer or more stable result than 128×128, suggesting resolution isn't the current bottleneck.

**Summary:** Edema improved in 6/6 runs (+0.11 average) and Pneumonia in 5/6 (+0.14 average, also the largest single-run gains observed) — the two most trustworthy positive results. Nodule, Mass, Pleural_Thickening, Fibrosis, Infiltration, and Atelectasis also improved in 5/6 runs, with smaller/more variable magnitude. Effusion, Consolidation, Emphysema, and Pneumothorax showed no reliable direction — roughly half the runs improved, half regressed, by comparable margins. Hernia's numbers (2 positive test examples) swung from -0.09 to +0.20 across runs and shouldn't be read as signal either way.

### 224×224 Cohort-Seed & Patient-Bootstrap Runs (`--seed 42`, 1,000 bootstraps)

Running the 224×224 pipeline across patient-grouped cohort splits (`prepare_data.py --seed N --output-dir data_seedN`) with `test_positive_counts.json` and 1,000 patient-level bootstrap replicates (resampling test patients with replacement rather than individual images) reinforces the main takeaway from the 128×128 runs: **attention helps several classes, but specific winners and magnitudes shift with the data split, and wide confidence intervals warn against over-reading small-sample classes.**

- **Strongest repeated gains on the 224×224 runs shown:** **Atelectasis** improved in both runs (`+0.1296` on the earlier 224×224 run, 102 test positives; `+0.0853`, 95% CI `[0.0269, 0.1493]` on `data_seed123`, 114 test positives) as did **Effusion** (`+0.0734`, 96 positives; `+0.0506`, 95% CI `[0.0094, 0.0931]`, 128 positives). **Infiltration** saw a notable gain on `data_seed123` (`0.5230 -> 0.6222`, `Δ = +0.0992`, 95% CI `[0.0320, 0.1581]`, 166 positives) compared to `+0.0167` (155 positives) on the earlier 224×224 run.
- **Split sensitivity & wide uncertainty:** Classes such as **Edema** (`+0.0962` on the earlier 224×224 run vs. `-0.0113`, 95% CI `[-0.0773, 0.0613]` on `data_seed123`), **Consolidation** (`+0.0747` vs. `-0.0181`, 95% CI `[-0.0879, 0.0498]`), and focal lesions (**Mass**, **Nodule**) vary across splits and have 95% CIs that cross zero.
- **Rare-class fragility (`Hernia`):** In `data_seed123`, the test split contained **0** positive `Hernia` cases (vs. **1** in the earlier 224×224 test split), highlighting why rare pathologies in a 10k sample require larger cohorts or multi-split reporting rather than single-split point deltas.


## What I'd change next

1. **Unfreeze the last DenseNet block** and fine-tune at a lower learning rate. A frozen backbone limits how much the domain gap (ImageNet → radiographs) can close, and several of the "mixed/unstable" classes above may stabilize with a backbone that can actually adapt.
2. **More data for the rare classes.** Hernia (2 test positives), Pneumonia (10), and Fibrosis (15) are all too sparse in this 10k-image cohort to draw reliable conclusions; ChestX-ray14 has ~112k images total.
3. **Root-cause the confusion-matrix discrepancy.** The per-class confusion matrices generated during this project don't match the recall numbers in `clinical_metrics.md` at the same thresholds — likely a stale-weights or dataset-ordering bug in the confusion-matrix code path, not yet fixed. Flagged explicitly in `results/clinical_metrics.md` rather than published inconsistently.
4. **Seed-tagged checkpoints and run tracking across data splits.** `--seed`, `--seeds`, `--data-dir`, `test_positive_counts.json`, and patient-level bootstrap 95% CIs (`results/bootstrap_ci*.csv`) are now wired into the training/evaluation scripts so per-seed CSVs don't overwrite each other. Next steps here are saving seed-specific `.keras` checkpoints (so each seed keeps its best weights rather than overwriting `./checkpoints/best_densenet_*.keras`), completing multi-seed sweeps across all `data_seedN` folders, and logging run IDs/configs to prevent table-to-model ambiguity.
5. **Real-time inference constraint.** If this model were deployed for ED triage rather than nightly batch scoring, sub-200ms per-image latency would be a hard requirement — worth benchmarking the attention block's inference-time overhead specifically, since self-attention scales quadratically with token count and that's a cost the baseline doesn't pay.

## Repo structure

```
src/
  data_pipeline.py   # cohort sampling, patient-grouped splitting, TFRecord I/O
  augmentation.py     # lightweight on-device augmentation
  models.py           # MultiScaleSpatialAttention layer + both model builders
  losses.py           # multi-label focal loss
  train.py            # controlled experiment runner
  evaluate.py         # AUROC, F2-threshold optimization, confusion matrices
scripts/
  prepare_data.py     # builds patient-grouped cohort (--seed, --output-dir) + writes TFRecords & test_positive_counts.json
  run_experiment.py   # trains both models (--data-dir, --seed / --seeds, --n-bootstraps) and writes findings + bootstrap CI CSVs
results/
  cross_run_consistency.md  # the main 128x128 result — aggregated across 6 runs
  findings_matrix.md        # one representative 128x128 run's AUROC table
  clinical_metrics.md       # F2-optimized threshold recall for that run
  resolution_ablation.md    # 128x128 vs 224x224 comparison
  findings_matrix_seed*.csv # per-seed AUROC matrices and test positive counts
  bootstrap_ci_seed*.csv    # per-seed patient-level bootstrap 95% CIs
  cross_run_summary.csv     # multi-seed aggregate delta summary when running --seeds
```

## Running it

**1. Get the data.** Download `Data_Entry_2017.csv` and the chest X-ray images from the [NIH ChestX-ray14 dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC) (also mirrored on Kaggle).

**2. Prepare TFRecords (single cohort or separate `data_seedN` folders):**
```bash
python -m scripts.prepare_data \
    --metadata Data_Entry_2017.csv \
    --image-dir /path/to/images \
    --output-dir data_seed42 \
    --seed 42
```

**3. Run the experiment (single seed or multi-seed sweep on a cohort directory):**
```bash
# Single seed on a prepared cohort directory (prints Train set size during prepare_data.py)
python -m scripts.run_experiment \
    --data-dir data_seed42 \
    --train-len <N> \
    --seed 42 \
    --n-bootstraps 1000 \
    --output-csv results/data42_findings.csv \
    --ci-csv results/data42_bootstrap_ci.csv

# Multi-seed sweep writing one CSV per seed plus an aggregate summary CSV
python -m scripts.run_experiment \
    --data-dir data_seed42 \
    --train-len <N> \
    --seeds 0 1 2 3 4 5 \
    --n-bootstraps 1000
```

See `requirements.txt` for dependencies.

## A note on how this repo came together

This started as an iterative Colab notebook (15+ logged experimental runs across resolution, loss weighting, threshold tuning, and attention-block variants) and was cleaned up into a proper package here — removing dead/duplicated code and notebook-only artifacts (Colab cell references, interactive auth calls), and fixing a real resolution/hard-coded-shape inconsistency in the attention block. The results and discussion reflect the actual logged runs, not a re-run of the cleaned code — model weights and TFRecords aren't included, so exact reproduction requires re-running the pipeline against the source dataset.

## References

Baltruschat, I. M., Nickisch, H., Grass, M., Knopp, T., & Saalbach, A. (2019). Comparison of deep learning approaches for multi-label chest X-ray classification. *Scientific Reports*. https://pmc.ncbi.nlm.nih.gov/articles/PMC6476887/

Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). CBAM: Convolutional block attention module. In *Computer Vision – ECCV 2018* (LNCS, Vol. 11211, pp. 3–19). Springer. https://doi.org/10.1007/978-3-030-01234-2_1

Wang, Y., Bao, C., Wang, Z., Shi, Y., & Yang, J. (2026). CR-MSNet: A dual-branch multi-scale attention network for multi-label chest X-ray classification. *Scientific Reports*, 16(1), 44591. https://doi.org/10.1038/s41598-026-44591-5

Falcao, A. M. C., & Cordeiro, F. R. (2026). Does machine unlearning preserve clinical safety? A risk analysis for medical image classification [Preprint]. arXiv. https://doi.org/10.48550/arXiv.2604.23854


## Research & Non-Clinical Use Disclaimer

This repository is strictly a **research and experimentation codebase** for exploring spatial attention mechanisms on chest X-ray classification benchmarks. It is **not a medical device**, has not undergone clinical validation or regulatory review, and must **not** be used for clinical diagnosis, prognosis, triage, or patient care.

## Licensing & Artifact Scope

- **Code (`src/`, `scripts/`):** Licensed under the [Apache License 2.0](LICENSE).
- **Documentation & result reports (`README.md`, `results/`):** Covered under the [Apache License 2.0](LICENSE) (unless otherwise noted; third-party papers/links retain their respective copyrights).
- **Dataset & derived TFRecords:** Not included in this repository. Access to **NIH ChestX-ray14** (`Data_Entry_2017.csv` and images) is governed by the dataset provider's terms, and TFRecords are generated locally via `scripts/prepare_data.py`.
- **Model weights:** Trained ablation weights are not included in this repository; external pretrained backbone weights remain subject to their respective provider licenses.

