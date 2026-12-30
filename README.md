# ORA-SRec

**Order-Reliability-Aware Candidate Fusion for Robust Session-Based Recommendation.** Research prototype for a controlled, reduced-catalog evaluation; no official benchmark or SOTA claim.

## Method

ORA-SRec uses shared item embeddings, a GRU/last-state attention sequential expert and a permutation-invariant attention-pooled expert. During expert training, a session-level gate and branch losses encourage both experts to remain predictive. For ranking, a fixed probability mixture (0.6 sequential + 0.4 set) retrieves 100 candidates. A 24-unit MLP uses score, transition/support and session features to refine each candidate's mixture weight: alpha = 0.4 + 0.4 tanh(g(f)). Experts are frozen during candidate gate calibration. No target is injected into the shortlist.

## Chapter 4 experiment

- Datasets: RetailRocket view-only, 30-minute sessions; Diginetica native sessions (train-item-views.csv). Chronological 80/10/10 event-time cutoffs; crossing sessions excluded. Training-only top 6,000 items (min frequency 5); unknown prefixes mapped to UNK, OOV targets excluded and counted. All eligible train prefixes and final validation/test targets retained, max prefix length 20. This is *not* standard full-catalog evaluation.
- Seeds: 42, 123, 2026 on both datasets. Complete prior runs with compatible frozen protocol are reused; Diginetica 123 and 2026 are the planned additions. Missing checkpoint files require restoration or retraining.
- Experts: d=64, batch=256, 5 epochs, AdamW lr=0.001, dropout=0.1, best clean validation MRR@20; shared stochastic order shuffle on 30% of training examples. Branch losses and soft utility target for hybrid; gate reference 0.4, width 24, 10 epochs, AdamW lr=0.002, lambda=0.05, strength=1.0. Calibration split is separate from held diagnostic validation half. Same perturbations and test samples across models.
- Conditions: clean, noise10, noise30, noise_last, shuffle_all, shuffle_protected (defined in pilot4.py). These are synthetic stress tests, not ground-truth natural noise.
- Baselines: NARM and simplified SRGNN controlled reimplementations; not official reproductions. Ablations on the same frozen experts: native session-level gate, fixed 0.4 mixture, score-only candidate gate, session-only gate, full candidate gate. Candidate feature ablations use the same calibration objective.
- Ranking metrics: Recall, MRR and NDCG at 10 and 20. Macro robustness is the unweighted mean of the six condition scores within each seed; report mean and sample SD across seeds, plus clean and per-condition scores separately. Paired session bootstrap CIs are per seed and exploratory, not proof of independent cross-seed significance.
- Validation-only hyperparameter grid (seed 42 for each dataset): learning rate {0.001,0.002,0.004}, lambda {0,0.05,0.1}, epochs {5,10}, gate strength {0.25,0.5,1}. Fit and dev originate from disjoint calibration sessions. This sensitivity search reports validation best and frozen main-test configuration separately; it never retunes the already inspected test runs. No claim of exhaustive expert HPO.
- Complexity: actual trainable parameter counts, expert training time if recorded, transition-table bytes, GPU median/p95 batch latency and throughput at batches 1 and 256, synchronized CUDA timings, and peak allocated memory. Candidate timing includes expert forward, full scores, shortlist, features, gate and top-20 retrieval. Excludes data loading.

## Run (Colab T4 or equivalent)

Use a GPU runtime and install requirements if missing. Retrieve the two original files under their respective dataset terms; no dataset is bundled here.

```bash
pip install -r requirements.txt
python -m py_compile pilot78.py evaluate.py
python -u evaluate.py --retailrocket /path/events.csv --diginetica /path/train-item-views.csv --root /path/ora_validation78 --report /path/chapter4
```

Optional: --previous /path/ora_pilot5_seed42 for compatible expert checkpoint reuse; --backup /path/persistent_storage to save report and per-seed archives; --skip-hpo for a ranking/profile-only run. Re-run the same command after interruption. Successful per-seed ranking results are preserved, with checkpoints and per-run archives; incomplete expert training may restart from the last saved model checkpoint. Runtime-local /content is volatile: copy archives to authorized persistent storage or download them before disconnecting. Use a fresh report directory if changing the protocol.

## Evidence mapped to manuscript

| Section | Artifact |
|---|---|
| 4.1 Hardware and Software Environment | environment.json, per-seed complexity.csv |
| 4.2 Datasets | datasets.csv, per-run data_report.json |
| 4.3 Evaluation Metrics | plan.json, all_results.csv, ranks.npz |
| 4.4 Hyperparameter Optimization | hpo_all.csv (validation sensitivity only), plan.json and expert curves |
| 4.5 Overall Performance | clean_summary.csv, macro_summary.csv, condition_summary.csv |
| 4.6 Ablation Study | condition_summary.csv and macro_summary.csv (same frozen expert) |
| 4.7 Complexity Analysis | complexity_all.csv, expert_training.csv |
| 4.8 Baseline Comparison | clean_summary.csv, condition_summary.csv, paired_bootstrap.csv |
| 4.9 Discussions | robustness_by_seed.csv, paired_bootstrap.csv, subgroup results in all_results.csv |

## Earlier pilots and limitations

pilot.py / ORA_SRec_Pilot.ipynb: initial single-seed capped pilot (60k train, 4k validation/test), plus all-eligible variant. See PILOT3.md for architecture ladder; pilot4.py handles controlled perturbations, pilot5.py frozen session-level utility and pilot6.py candidate-level development. pilot78.py freezes the candidate configuration for cross-dataset/seed evaluation. The original RetailRocket test was inspected during exploration; all current evidence is exploratory. Shared reduced-catalog results cannot be compared directly to published full-catalog benchmarks. The gate is not an estimate of actual user intent or natural noise. Do not mix earlier capped runs with the Chapter 4 tables.
