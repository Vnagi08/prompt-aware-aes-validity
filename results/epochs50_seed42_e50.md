# ProTACT baseline trained for 50 epochs (seed 42) - baseline only, the gate was not retrained
Kaggle notebook notebook74ba2343c8, version 4, session 375332259, GPU T4 x2, 33014.7 s (9.2 h), 8/8 jobs rc=0 (129-144 min per prompt, two in parallel).
Script: code/25_epochs50_baseline.py (script 16 with EPOCHS=50, SEED='42', all BASE_PROMPTS, GATE_PROMPTS=[]).
The output files have the same names as the 15-epoch seed-42 run (pilot_p*_s42.json); they are referred to here with the suffix _e50 and this output is never attached to the rule or bootstrap notebooks.

| Prompt | best dev epoch | avg QWK 50 ep | avg QWK 15 ep (seed 42) | reported (Do et al. 2023) | Content 50 ep |
|---|---|---|---|---|---|
| 1 | 50 | 0.650 | 0.637 | 0.647 | 0.644 |
| 2 | 50 | 0.591 | 0.563 | 0.587 | 0.608 |
| 3 | 50 | 0.604 | 0.573 | 0.623 | 0.628 |
| 4 | 50 | 0.564 | 0.537 | 0.632 | 0.591 |
| 5 | 50 | 0.662 | 0.640 | 0.674 | 0.664 |
| 6 | 50 | 0.578 | 0.561 | 0.584 | 0.539 |
| 7 | 50 | 0.432 | 0.376 | 0.446 | 0.452 |
| 8 | 50 | 0.566 | 0.458 | 0.541 | 0.580 |
| mean | | 0.581 | 0.543 | 0.592 | |

Wrong-prompt test: 7 wrong prompts x 8 target prompts = 56 conditions; the largest absolute change in any trait's mean predicted score is exactly 0 (every trait, every condition).
Best dev epoch is the last epoch on all 8 prompts, so QWK might still rise slightly with more epochs.
Paper: Section IV-C (Empirical confirmation) now says most of the 0.054 gap comes from 15 vs 50 epochs (50 ep: 0.581, 0.011 below the reported mean; 15 ep same seed: 0.543), and that the 50-epoch model still ignores the prompt; Limitations says the gate was not trained for 50 epochs.
