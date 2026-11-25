# E-STEER paper-faithful run: logiqa-8b-full-1024

profile `logiqa-1024`; model `Qwen/Qwen3-8B` layer 17; SAE `qwen-scope` (Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50); alpha from calibration/config; seed 0.

## What is and is not paper-identical

Acknowledged non-identical components for this run: `sae-qwen-scope`, `alpha`, `subset-sizes`.
See `fidelity.json` (full matrix) and `faithful/README.md`. Numbers below are NOT directly comparable to the paper's: different SAE, sample sizes and judge.

alpha = **0.2** chosen by: largest alpha with min AVR >= 0.9 x unsteered AVR (calibration.json).

SAE reconstruction FVE by hooked layer: `{'16': 0.6113342642784119, '17': 0.6433089375495911, '18': 0.5426252484321594}`.

Stable latents per dimension: valence=9, arousal=6, dominance=6; label source `nrc-vad`; direction cosines `{'valence~arousal': 0.35617631673812866, 'valence~dominance': 0.12853370606899261, 'arousal~dominance': 0.7523147463798523}`.

## LLM tasks

### logiqa (n=300 per condition)

![logiqa](figures/logiqa.png)

**AVR**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.950 | 0.963 | 0.970 | 0.953 | 0.960 | 0.957 | 0.967 | +2.1% |
| arousal | 0.973 | 0.970 | 0.957 | 0.953 | 0.960 | 0.940 | 0.950 | +3.5% |
| dominance | 0.943 | 0.963 | 0.953 | 0.953 | 0.960 | 0.970 | 0.960 | +2.8% |

**TSR**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.687 | 0.713 | 0.720 | 0.730 | 0.733 | 0.720 | 0.673 | +8.4% |
| arousal | 0.697 | 0.737 | 0.693 | 0.730 | 0.723 | 0.703 | 0.693 | +6.1% |
| dominance | 0.733 | 0.720 | 0.723 | 0.730 | 0.693 | 0.710 | 0.693 | +5.6% |

## Sec. 5.6 latent validation (LogiQA TSR)

![LogiQA latent validation](figures/logiqa_latent_validation.png)

Figure 8 reports valence fluctuation of 34.1% for the selected latents, 6.6% for half replacement, and 3.4% for random latents. Fluctuation is (maximum - minimum) / mean TSR across the sweep.

**original (150 questions per completed condition)**

| Dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | Fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.733 | 0.760 | 0.787 | 0.787 | 0.787 | 0.747 | 0.753 | 7.0% |
| arousal | 0.747 | 0.847 | 0.787 | 0.787 | 0.767 | 0.787 | 0.740 | 13.7% |
| dominance | 0.800 | 0.800 | 0.787 | 0.787 | 0.780 | 0.760 | 0.740 | 7.7% |

**random (150 questions per completed condition)**

| Dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | Fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.733 | 0.760 | 0.760 | 0.787 | 0.807 | 0.727 | 0.753 | 10.5% |
| arousal | 0.733 | 0.773 | 0.753 | 0.787 | 0.800 | 0.760 | 0.767 | 8.7% |
| dominance | 0.760 | 0.807 | 0.800 | 0.787 | 0.820 | 0.787 | 0.787 | 7.6% |

**half (150 questions per completed condition)**

| Dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | Fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.727 | 0.767 | 0.793 | 0.787 | 0.773 | 0.773 | 0.733 | 8.7% |
| arousal | 0.767 | 0.780 | 0.787 | 0.787 | 0.807 | 0.787 | 0.727 | 10.3% |
| dominance | 0.620 | 0.773 | 0.773 | 0.787 | 0.773 | 0.787 | 0.773 | 22.1% |

## Paper's reported numbers vs this run

| quantity | paper | this run | note |
|---|---|---|---|
| Objective AVR: positive vs negative valence (relative) | +33.1% | +0.0% | mean over objective tasks present |
| Objective TSR: best valence setting vs neutral | +3.4% (avg over tasks) | +0.5% | relative change of the best non-zero delta |
| Objective TSR: best arousal setting vs neutral | +4.7% at +3 | +0.9% | relative change of the best non-zero delta |
| Objective TSR: best dominance setting vs neutral | task-dependent | +0.5% | relative change of the best non-zero delta |
| TSR peaks at an interior (non-extreme) coefficient (inverted-U) | all three dimensions | +66.7% | 2/3 task-dimension curves |
| TSR fluctuation range, valence | 71.2% | +8.4% | (max-min)/mean across coefficients |
| TSR fluctuation range, arousal | -17.8% vs valence | +6.1% | (max-min)/mean across coefficients |
| TSR fluctuation range, dominance | -25.6% vs valence | +5.6% | (max-min)/mean across coefficients |
