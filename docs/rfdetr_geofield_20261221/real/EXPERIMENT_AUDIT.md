# Experiment Audit Report

**Date**: 2026-12-21  
**Auditor**: GPT-5.6-luna xhigh (read-only integrity review)  
**Project**: RF-DETR Seg Nano GeoField frozen-head study  
**Scope**: Main HRSID DEV705, Instance-RSDD reserve transfer, frozen-head training/evaluation, paired analysis, and 5202 NORA outputs. The separate `shore.py`/`shore.json` post-hoc scene split is outside this main audit.

## Overall Verdict: WARN

## Integrity Status: warn

The checked artifacts form a consistent, hash-verified evaluation chain. I found no evidence of model-derived ground truth, prediction-self-normalized scores, phantom result files, or an uncalled metric pipeline. The warning is about claim scope and experimental interpretation: DEV705 is a historically used development split; RSDD is a 74-image reserve drawn from the author's train split; and the three NORA head seeds are repeated heads for one 5202 detector, not independent detector repetitions.

## Checks

### A. Ground Truth Provenance: PASS

- `real/metrics.py:40-55` loads the pinned HRSID `DEV_ORIGINAL_GT` file, verifies its digest, and requires 705 images and 1,782 annotations. It uses this file as COCO ground truth rather than deriving targets from predictions.
- `real/rsdd.py:69-90` verifies the pinned Instance-RSDD train annotation file and selects the 81 original annotations belonging to the 74-image reserve roster. `real/rsdd.py:54-66` loads only images for inference; labels enter through the separate `ground_truth()` path.
- `real/train.py:65-77` loads the FIT COCO annotations and asserts FIT image IDs are disjoint from the DEV manifest. `real/nora.py:1-17` states that DEV labels are not consumed during the NORA readout; `real/nora_fit.py:67-112` fits NORA heads on FIT109 and writes the fit receipt.
- Classification: HRSID and RSDD scoring are `real_gt`; NORA is supervised on FIT GT and scored against HRSID real GT. RSDD remains a train-split transfer evaluation, not a held-out test.

### B. Score Normalization: PASS

- `real/metrics.py:81-108` uses `COCOeval` and converts its unit scores to percentage points by multiplying by 100. `real/metrics.py:216-225` computes continuous IoU as intersection over union times 100. No denominator is taken from a model's own prediction statistics.
- `real/metrics.py:268-305` keeps fixed .50 baseline pairs for the geometric diagnostic and reports both pair-weighted and equal-source-group means. `real/paired.py:13-19` resamples source-group effects only; it does not normalize scores.
- The independent version check `real/check_coco.py:15-35,39-63` recomputed 21 DEV705 streams with pycocotools 2.0.7 and 2.0.11. `real/coco_parity.json` reports zero maximum absolute error for all eight metrics in every stream, resolving the otherwise visible version-record difference.

### C. Result File Existence and Number Correspondence: PASS

- `real/engine.py:188-210` writes and verifies the two base replay receipts. `real/evaluate.py:144-150` records prediction hashes for each evaluated arm. `real/collect.py:29-40,61-96,99-122` verifies output streams, hashes, fit receipts, paired-report hashes, and NORA head hashes before writing `real/results.json`.
- The base AP/AP75 in `real/PROTOCOL.md:7` match `tmp/gf_real_20261221/initial.json:32-34`, `tmp/gf_real_20261221/5202/dev.json:32-34`, and `tmp/gf_real_20261221/5202/nora/base_metrics.json:32-34` exactly. The 5202 replay hash matches the base prediction stream; the 5203 replay has its own distinct hash and mapped count.
- `real/results.json:114-155` and `real/results.json:2097-2138` contain the two DEV705 base rows and arm metrics; `real/results.json:6676-6690` contains the NORA final-vs-base summaries. All referenced result files exist and their keys/hashes correspond.
- `tmp/gf_real_20261221/initial.json` is an earlier baseline snapshot with no background threshold (`null`, zero images), whereas the completed DEV reports use the archive and report 177 high-background-variation images. This is a schema/timepoint difference, not a metric mismatch: the base AP values are identical, and the completed evaluator is parity-checked.

### D. Dead Code Detection: PASS

- The metric functions in `real/metrics.py` are connected: `ground_truth`, `predictions`, `coco_score`, `load_polygons`, `high_clutter`, `strata`, `continuous`, `topology`, `edits`, `diagnostic`, and `paired` are called from the main evaluation path (`metrics.py:321-378` and call sites at `40-305`).
- The paired functions are connected through `paired.py:44-107`; timing and kernel-variation outputs are connected through `evaluate.py:32-81,84-150`; NORA readout and fit functions are connected through `nora.py:234-325` and `nora_fit.py:16-112`.
- No defined metric function was found whose output is absent from the corresponding result path. The `high_clutter`/shore distinction is explicit: `metrics.py:134-155` labels background heterogeneity as exploratory and not a shore label.

### E. Scope Assessment: WARN

- The main experiment covers two detector checkpoints (5202 and 5203), each with 2,937 FIT images, 9,256 matched instances, and 735 optimizer updates (`real/results.json:2-73,1985-2056`). It evaluates HRSID DEV705 (705 images, 1,782 GT) and a 74-image/13-group Instance-RSDD reserve transfer (`real/results.json:114-126,1182-1194`; `real/rsdd.py:33-42`).
- NORA is run only for the 5202 detector. Its three 5217/5218/5219 seeds are repeated point heads, with 18 FIT initializations (five folds plus all-FIT per seed) and 200 steps per head (`tmp/gf_real_20261221/5202/nora/fit/RESULT_SAFE.json:1`; `real/nora_fit.py:105-112`). They must not be counted as three independent detector repeats.
- `real/PROTOCOL.md:3,29-31` correctly states that DEV705 is historically used, 5203 is an unrefined detector check, and the result must not be interpreted as a blind test, convergence proof, formal test, or external ranking. `real/paired.py:99-104` also states that intervals are conditional on fitted models and that there is no AP or training uncertainty interval.
- The local branch is not consistently superior: DEV705 local-minus-base AP is +0.0587 for 5202 but −0.0407 for 5203 (`tmp/gf_real_20261221/dev_paired.json:17-19,94-96`), while the same-budget `last` control is higher in AP on both detector seeds. The frozen-head evidence therefore does not support a general local-kernel advantage or an isolated attribution to spatially varying kernels.
- The separate `real/shore.py` and `real/shore.json` post-hoc inshore/offshore analysis is not included in this main A-F verdict. Main `high_background_variation` must not be described as a nearshore label.

### F. Evaluation Type: `real_gt`

- HRSID DEV705: `real_gt`, standard COCO segmentation GT with per-arm rematching.
- Instance-RSDD reserve: `real_gt`, but a frozen transfer evaluation using the author's train-split reserve, not an official held-out test.
- NORA: FIT109 supervised fitting on real annotations followed by DEV705 real-GT scoring; its readout does not consume DEV labels.
- No synthetic-proxy or self-normalized score is used in the audited main results.

## Action Items

- Keep every main result qualified as a fixed-budget, historically used DEV705 comparison; do not describe it as a formal test, comprehensive benchmark, converged result, or SOTA comparison.
- Report 5202 and 5203 separately and retain `last`, `image`, and `uniform` controls. Do not claim that local is better overall or that its small 5202 gain establishes the spatial-kernel mechanism.
- Describe RSDD as a 74-image/13-group train-split reserve transfer and retain the possible physical-region overlap caveat from `real/PROTOCOL.md:29`.
- Describe NORA's approximately +0.79 AP natural-count gain as applying to the 5202 base detector/head-seed average only. The local interaction is essentially null for frozen heads (+0.00025 AP) and negative for refit heads (−0.05564 AP) (`real/results.json:6614-6638,6676-6690`).
- Preserve the pycocotools parity receipt (`real/check_coco.py`, `real/coco_parity.json`) when presenting scores.

## Claim Impact

- C1 — Standard HRSID DEV705 COCO numbers and fixed-pair diagnostics: **supported within the stated split, code path, and budget**.
- C2 — `local` is generally better than base or controls: **unsupported; needs qualifier**. The sign changes across detector seeds and `last` is stronger in AP on both seeds.
- C3 — NORA improves the 5202 base detector: **supported with a narrow qualifier**; the mean base-head natural-count gain is about +0.79 AP, but this is not an independent detector-seed result.
- C4 — NORA and local are complementary: **not supported by this run**; same-head final deltas are near zero for frozen heads and negative for refit heads.
- C5 — RSDD demonstrates independent generalization: **needs qualifier**; it is real-GT frozen transfer on a train-split reserve and has only 74 images/13 acquisition groups.
- C6 — Nearshore behavior: **outside this main audit**; use the separate shore result with its own scope and do not substitute background heterogeneity for a shore label.

