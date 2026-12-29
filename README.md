# ORA-SRec (pilot)
Order-Reliability-Aware Hybrid Architecture for Robust Session-Based Recommendation. Research prototype, not a validated novelty or SOTA claim.

## Controlled experiment
RetailRocket events.csv ("view" events only), anonymous sessions segmented by 30-minute gaps. Global chronological 80/10/10 event-time cutoffs; sessions spanning cutoffs discarded. Item IDs and counts are fitted exclusively to training sessions; top 6,000 items with frequency >=5; other prefix items mapped to UNK, OOV targets excluded and counted. Train prefixes are sampled deterministically up to 60,000; final next-item per validation/test session up to 4,000 each. This is a reduced-catalog pilot, **not** the standard full-catalog benchmark. Ranking is exhaustive over the retained train catalog.
Seed 42, d=64, max prefix length 20, batch 256, AdamW lr 0.001, five epochs, best validation MRR@20 checkpoint. Same data/config for all neural runs. Shared shuffle augmentation (30% examples; exceptions explicitly marked). Report metrics Recall/MRR/NDCG@10/20, parameters, training/evaluation time, mean gate by condition and session length. Inference stress: adjacent swaps (25%, 50%) and randomly replaced nonlast prefix items (10%, 30%); target and last observed item preserved. Synthetic corruption is not verified natural behavioral noise.

## Models / ablations
* POP: train click counts.
* GRU: GRU4Rec-style, common cross-entropy objective (not original training loss).
* NARM: global GRU + attentive local readout, common objective.
* SRGNN: simplified SR-GNN-style gated occurrence graph, exact official implementation not claimed.
* CORE_like: CORE-inspired attention over shared item space, not official implementation.
* Transformer: order-sensitive branch alone; ablation without set encoder.
* DeepSets: order-invariant branch alone; ablation without sequence encoder.
* DSET_like: DeepSets with masked context reconstruction (DSETRec-inspired, not official DSETRec).
* ORA_fixed: both branches, fixed alpha=0.5; shared branch losses, no gate supervision.
* ORA_noaux: learned gate, no utility-target supervision; shared branch losses.
* ORA_noaug: full method + utility-target supervision, no shuffle augmentation.
* ORA: adaptive gate with relative next-item loss as a detached soft target, plus branch loss and training shuffle. Gate estimates relative branch utility, not observed true user intent or true reliability. The set branch preserves repeat counts via mean aggregation and is permutation-invariant in eval mode.

Run:
```bash
pip install torch pandas numpy
python pilot.py --events /path/events.csv --out results
```
Kaggle data source: retailrocket/ecommerce-dataset. Attach the dataset and enable the GPU. Use the included notebook, which embeds the exact pilot.py source for offline execution (no internet needed). On Colab upload/download events.csv according to the dataset terms and adjust path.

Outputs: config.json, data_report.json, per-model validation curves, checkpoints and metrics, comparison.csv and results.json. Use --resume with identical config to skip completed models (does not restore unfinished epoch). One seed only: no statistical significance or final SOTA claims. Baseline variants are transparent controlled reimplementations; official reproductions are required for final benchmark.
