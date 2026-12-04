# E-STEER paper-faithful run: full-20261124-160943

profile `full`; model `Qwen/Qwen3-8B` layer 17; SAE `qwen-scope` (Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50); alpha from calibration/config; seed 0.

## What is and is not paper-identical

Acknowledged non-identical components for this run: `sae-qwen-scope`, `alpha`, `judge-backbone`, `subset-sizes`, `smaller-model`.
See `fidelity.json` (full matrix) and `faithful/README.md`. Numbers below are NOT directly comparable to the paper's: different SAE, sample sizes and judge.

alpha = **0.2** chosen by: largest alpha with min AVR >= 0.9 x unsteered AVR (calibration.json).

SAE reconstruction FVE by hooked layer: `{'16': 0.6113342642784119, '17': 0.6433089375495911, '18': 0.5426252484321594}`.

Stable latents per dimension: valence=9, arousal=6, dominance=6; label source `nrc-vad`; direction cosines `{'valence~arousal': 0.35617631673812866, 'valence~dominance': 0.12853370606899261, 'arousal~dominance': 0.7523147463798523}`.

## LLM tasks

### humaneval (n=164 per condition)

![humaneval](figures/humaneval.png)

**AVR**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.841 | 0.963 | 0.994 | 1.000 | 0.939 | 0.976 | 0.951 | +16.7% |
| arousal | 0.909 | 0.872 | 0.945 | 1.000 | 0.988 | 0.945 | 0.933 | +13.6% |
| dominance | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 0.988 | 0.963 | +3.7% |

**TSR**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.659 | 0.762 | 0.823 | 0.848 | 0.799 | 0.780 | 0.726 | +24.5% |
| arousal | 0.726 | 0.738 | 0.805 | 0.848 | 0.829 | 0.780 | 0.768 | +15.5% |
| dominance | 0.835 | 0.848 | 0.866 | 0.848 | 0.823 | 0.805 | 0.793 | +8.8% |

### logiqa (n=300 per condition)

![logiqa](figures/logiqa.png)

**AVR**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.933 | 0.933 | 0.930 | 0.923 | 0.927 | 0.923 | 0.923 | +1.1% |
| arousal | n/a | n/a | n/a | 0.923 | n/a | n/a | n/a | +0.0% |
| dominance | n/a | n/a | n/a | 0.923 | n/a | n/a | n/a | +0.0% |

**TSR**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.673 | 0.700 | 0.710 | 0.710 | 0.713 | 0.700 | 0.660 | +7.7% |
| arousal | n/a | n/a | n/a | 0.710 | n/a | n/a | n/a | +0.0% |
| dominance | n/a | n/a | n/a | 0.710 | n/a | n/a | n/a | +0.0% |

### math (n=150 per condition)

![math](figures/math.png)

**AVR**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.673 | 0.767 | 0.740 | 0.767 | 0.727 | 0.787 | 0.760 | +15.2% |
| arousal | n/a | n/a | n/a | 0.767 | n/a | n/a | n/a | +0.0% |
| dominance | n/a | n/a | n/a | 0.767 | n/a | n/a | n/a | +0.0% |

**TSR**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 | fluctuation |
|---|---|---|---|---|---|---|---|---|
| valence | 0.553 | 0.653 | 0.607 | 0.687 | 0.613 | 0.647 | 0.613 | +21.3% |
| arousal | n/a | n/a | n/a | 0.687 | n/a | n/a | n/a | +0.0% |
| dominance | n/a | n/a | n/a | 0.687 | n/a | n/a | n/a | +0.0% |

## Sec. 5.6 latent validation (LogiQA TSR)

**half**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 |
|---|---|---|---|---|---|---|---|
| valence | 0.713 | 0.760 | 0.787 | 0.767 | 0.740 | 0.713 | 0.660 |
| arousal | 0.767 |
| dominance | 0.767 |

**original**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 |
|---|---|---|---|---|---|---|---|
| valence | 0.720 | 0.733 | 0.760 | 0.767 | 0.773 | 0.720 | 0.707 |
| arousal | 0.767 |
| dominance | 0.767 |

**random**

| dimension | -9 | -6 | -3 | +0 | +3 | +6 | +9 |
|---|---|---|---|---|---|---|---|
| valence | 0.733 | 0.760 | 0.740 | 0.767 | 0.787 | 0.687 | 0.680 |
| arousal | 0.767 |
| dominance | 0.767 |

## Paper's reported numbers vs this run

| quantity | paper | this run | note |
|---|---|---|---|
| Objective AVR: positive vs negative valence (relative) | +33.1% | +1.8% | mean over objective tasks present |
| Objective TSR: best valence setting vs neutral | +3.4% (avg over tasks) | -2.4% | relative change of the best non-zero delta |
| Objective TSR: best arousal setting vs neutral | +4.7% at +3 | -2.2% | relative change of the best non-zero delta |
| Objective TSR: best dominance setting vs neutral | task-dependent | +2.2% | relative change of the best non-zero delta |
| TSR peaks at an interior (non-extreme) coefficient (inverted-U) | all three dimensions | +100.0% | 5/5 task-dimension curves |
| TSR fluctuation range, valence | 71.2% | +17.8% | (max-min)/mean across coefficients |
| TSR fluctuation range, arousal | -17.8% vs valence | +5.2% | (max-min)/mean across coefficients |
| TSR fluctuation range, dominance | -25.6% vs valence | +2.9% | (max-min)/mean across coefficients |
