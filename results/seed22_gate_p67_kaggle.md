# Seed 22, gate on prompts 6 and 7 rerun on Kaggle (fills the further tests lost to the Colab OOM)
Kaggle notebook notebook8d565125c2, version 4, session 375332077, GPU T4 x2, 5041.9 s (1.4 h), both jobs rc=0.
Script: code/24_seed22_gate_p67.py (script 16 with SEED='22', BASE_PROMPTS=[], GATE_PROMPTS=['6','7']; gatev4r25, mismatch share 0.25, STAGE4=1).
Outputs: seed22_results/gatev4r25_p{6,7}_s22.json, gatev4r25_stage4_p{6,7}_s22.json, gate_p{6,7}_s22.log.

## Check against the Colab run (colab_seed22_rest.md, Table V)
Identical to three decimals:
- p6: best dev epoch 12, avg QWK 0.550; score 0.600, Content 0.495, PA 0.512, Language 0.563, Narrativity 0.579. Wrong prompt: Content -0.941 (83.1% lower), PA -0.730 (69.9% lower), other traits 0.000.
- p7: best dev epoch 12, avg QWK 0.325; score 0.748, Content 0.160, Organization 0.219, Conventions 0.171. Wrong prompt: Content -0.596 (56.1% lower), other traits 0.000.
Table V and Table VI need no change.

## Further tests (added to multiseed_stage4_raw.txt)
s22p6 g0.973 se0.112/-0.142 para-0.008/-0.024/-0.017 nm-0.067(6.8) un-1.044/-0.739/-0.850/-0.981/-0.931/-1.021 sp-0.039/-0.106/-0.281/-0.918
s22p7 g0.714 se-1.803/na para-0.112/-0.025/-0.120 nm-0.066(14.3) un-0.754/-0.711/-0.722/-0.778/-0.371/-0.500 sp-0.057/-0.179/-0.326/-0.579

## Table VIII (tab:beyond), now five seeds on every prompt
Changed rows (old four-seed values in brackets):
- p6: unseen -0.70 to -0.98 [-0.69 to -0.96]; splice 75/100% -0.26 / -0.89 [-0.25 / -0.88]; paraphrases and same-passage unchanged.
- p7: paraphrase 1 -0.10 [-0.09]; nearby -0.06 (14%) [(13%)]; unseen -0.35 to -0.74 [-0.73]; splice 25% -0.06 [-0.05].
Mean gate value: p6 0.975, p7 0.714 (text "0.71" unchanged).
