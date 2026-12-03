# Multi-key attention (fix variant 1) trained for 15 epochs, prompt 1, seed 12
Kaggle notebook notebooke2db83791f, version 2 (version 1 was cancelled), run 377271725, GPU T4 x2, 3,079 s (51 min), finished 2026-12-03 19:02 UTC.
Cell: code 01 -> 02 -> 05 from GitHub, then smoke(prompt='1', epochs='15'). Mismatch training as in 05_fix_mismatch.py: copies of half of the training essays (our first setting).
Output: ProTACT/results/smoke_p1_s12.json, logs/smoke_p1.log.

Best dev epoch: 15. Test QWK (correct prompt): Overall 0.810, Content 0.234, Organization 0.602, Word choice 0.639, Sentence fluency 0.595, Conventions 0.590; average 0.578 (ProTACT seed 12: 0.658, Content 0.661).

Wrong-prompt test (mean over the 7 other prompts): Overall 0.0000, Content -0.0010 (largest single wrong prompt 0.0011; 0.1% of essays lower), Organization 0.0000, Word choice 0.0000, Sentence fluency 0.0000, Conventions +0.0002 (max 0.0006).
Reading: same as the 2-epoch test (fix_runs.md). With many keys the attention can in principle use the prompt, but the essay is represented only by POS tags, so a wrong prompt still changes nothing, and Content accuracy collapses.
Paper: Section VII-F now reports 15 epochs and the Content QWK (0.23 vs 0.661); the "two epochs" caveat is removed.
