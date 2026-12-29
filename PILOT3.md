# Pilot 3: controlled architecture ladder

Run from the repository root (requires CUDA and RetailRocket events.csv):

```bash
python -u pilot3.py --events /path/events.csv --out results_pilot3 --models SRGNN,NARM,CORE_like,DSET_like,IMAM_like,A_ORA,B_NARM,C_AttSet,D_Both,E_NewGate,F_Paired,E_NoGateLoss,E_Fixed,Seq_only,Set_only --seed 42 --catalog 6000 --train-cap 1000000000 --eval-cap 1000000000 --epochs 5 --resume
```

A is the original ORA. B changes the sequential expert to a NARM-style GRU/attention readout; C changes the set expert to semantic attention with symmetric pooling; D combines B and C. E adds empirical transition support/direction, repetition, unknown-token ratio, expert confidence and probability-level fusion. F adds paired clean/permuted utility-change supervision and an extra clean-view loss. Relative expert utility supervision already existed in A. E_NoGateLoss removes gate supervision, E_Fixed fixes alpha at 0.5, and Seq_only/Set_only isolate the experts. IMAM_like, SRGNN, CORE_like, DSET_like and NARM are controlled implementations; not official reproductions.

Matched protocol: chronological split, d=64, batch=256, lr=0.001, five epochs, clean validation MRR@20 checkpoint, seed 42. Train-only transition counts (prefixes and training targets); no validation/test labels used as gate inputs. Test conditions: clean, adjacent swap rates .10/.20/.25/.30/.50, random replacement rates .10/.20/.30. Last observed item and target preserved. Reports actual changed-position/session fractions, short/long MRR, gate dispersion and correlation with relative expert loss. The two E changes (features and probability fusion) are bundled, and F adds both clean-view training and paired loss; isolate these if promising.

All eligible examples within the retained 6,000-item catalog; NOT a full-catalog benchmark. OOV targets are excluded as in prior pilots; report coverage. Previous test set has been inspected, so treat this as development/pilot evidence, not a held-out final claim. Synthetic perturbations are not verified real user-intent labels. Run on a fresh dataset/split with multiple seeds before final paper claims. Checkpoints, curves, comparison.csv and config/data report are written incrementally. Resume skips fully completed models only; keep the exact config and output directory.
