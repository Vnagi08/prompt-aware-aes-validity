# Input ablations with max and mean absolute change, all 8 prompts (seed 12, 15 epochs)

Source: Kaggle committed run "stage2 baseline ablations" (Version 3, 18 Nov 2026), script `code/09_stage2_baseline.py`, output files `stage2_results/extra_p*_s12.json` (the prompt-1 file is copied to `results/extra_p1_s12.json`).

Changes are in the model's normalised output (0-1), over all test essays and all traits of the target prompt. Avg QWK is the average over traits on the test set. The wrong-prompt test (all 7 swaps) changes no prediction on any prompt (see `results/stage2_baseline.md`).

The prompt-1 rows are the values in the paper's ablation table.

## Prompt 1

| Input changed | Max abs change | Mean abs change | Avg QWK |
|---|---|---|---|
| None | -- | -- | 0.658 |
| Prompt removed (zeros) | 0.000000 | 0.000000 | 0.658 |
| Essay POS shuffled | 0.000055 | 0.000005 | 0.658 |
| Linguistic features shuffled | 0.406 | 0.073 | 0.519 |
| Readability features shuffled | 0.646 | 0.125 | 0.189 |
| Both feature sets shuffled | 0.802 | 0.172 | -0.021 |

## Prompt 2

| Input changed | Max abs change | Mean abs change | Avg QWK |
|---|---|---|---|
| None | -- | -- | 0.560 |
| Prompt removed (zeros) | 0.000000 | 0.000000 | 0.560 |
| Essay POS shuffled | 0.000078 | 0.000006 | 0.560 |
| Linguistic features shuffled | 0.610 | 0.076 | 0.435 |
| Readability features shuffled | 0.639 | 0.126 | 0.175 |
| Both feature sets shuffled | 0.866 | 0.173 | 0.014 |

## Prompt 3

| Input changed | Max abs change | Mean abs change | Avg QWK |
|---|---|---|---|
| None | -- | -- | 0.578 |
| Prompt removed (zeros) | 0.000000 | 0.000000 | 0.578 |
| Essay POS shuffled | 0.000018 | 0.000002 | 0.578 |
| Linguistic features shuffled | 0.443 | 0.080 | 0.415 |
| Readability features shuffled | 0.642 | 0.143 | 0.220 |
| Both feature sets shuffled | 0.750 | 0.191 | -0.017 |

## Prompt 4

| Input changed | Max abs change | Mean abs change | Avg QWK |
|---|---|---|---|
| None | -- | -- | 0.541 |
| Prompt removed (zeros) | 0.000000 | 0.000000 | 0.541 |
| Essay POS shuffled | 0.000019 | 0.000002 | 0.541 |
| Linguistic features shuffled | 0.398 | 0.074 | 0.405 |
| Readability features shuffled | 0.612 | 0.142 | 0.210 |
| Both feature sets shuffled | 0.737 | 0.194 | 0.003 |

## Prompt 5

| Input changed | Max abs change | Mean abs change | Avg QWK |
|---|---|---|---|
| None | -- | -- | 0.625 |
| Prompt removed (zeros) | 0.000000 | 0.000000 | 0.625 |
| Essay POS shuffled | 0.000032 | 0.000003 | 0.625 |
| Linguistic features shuffled | 0.432 | 0.081 | 0.446 |
| Readability features shuffled | 0.598 | 0.132 | 0.287 |
| Both feature sets shuffled | 0.783 | 0.188 | 0.002 |

## Prompt 6

| Input changed | Max abs change | Mean abs change | Avg QWK |
|---|---|---|---|
| None | -- | -- | 0.557 |
| Prompt removed (zeros) | 0.000000 | 0.000000 | 0.557 |
| Essay POS shuffled | 0.000029 | 0.000003 | 0.557 |
| Linguistic features shuffled | 0.436 | 0.063 | 0.424 |
| Readability features shuffled | 0.675 | 0.133 | 0.198 |
| Both feature sets shuffled | 0.734 | 0.162 | 0.012 |

## Prompt 7

| Input changed | Max abs change | Mean abs change | Avg QWK |
|---|---|---|---|
| None | -- | -- | 0.383 |
| Prompt removed (zeros) | 0.000000 | 0.000000 | 0.383 |
| Essay POS shuffled | 0.000047 | 0.000004 | 0.383 |
| Linguistic features shuffled | 0.621 | 0.073 | 0.284 |
| Readability features shuffled | 0.626 | 0.114 | 0.137 |
| Both feature sets shuffled | 0.782 | 0.163 | -0.009 |

## Prompt 8

| Input changed | Max abs change | Mean abs change | Avg QWK |
|---|---|---|---|
| None | -- | -- | 0.403 |
| Prompt removed (zeros) | 0.000000 | 0.000000 | 0.403 |
| Essay POS shuffled | 0.000098 | 0.000011 | 0.403 |
| Linguistic features shuffled | 0.558 | 0.069 | 0.339 |
| Readability features shuffled | 0.694 | 0.137 | 0.151 |
| Both feature sets shuffled | 0.821 | 0.187 | 0.024 |

## Weight check

On every prompt the trained model has 276 weight tensors, of which 82 are bit-identical to their initial values (listed in `results/extra_p1_s12.json`, field `unchanged_weights`).
