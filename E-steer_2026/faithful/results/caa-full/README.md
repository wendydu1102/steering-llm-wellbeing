# SAE and contrastive residual steering on LogiQA

## Research question

Does replacing SAE feature selection with a difference-in-means residual direction reproduce the changes in logical reasoning observed in our E-STEER replication?

We compare the completed SAE replication with a CAA direction estimator and a control that reverses half the high/low label pairs. The model is Qwen3-8B. The full extension finished on December 3, 2026 at 00:19:59 Pacific, after approximately 9 hours 32 minutes on an NVIDIA L40S.

## Controlled comparison

All methods use the same 300 LogiQA questions, layer-17 block output, greedy decoding, 1,024-token limit, VAD label pairs, and task-token pooling convention. The extension averages residual differences directly and normalizes each direction. It reuses the replication's token-norm scaling, intervention positions and alpha of 0.2. We therefore call it a CAA direction estimator under the E-STEER intervention schedule. This adaptation differs from the original CAA intervention protocol.

Alpha was selected for the SAE experiment on held-out questions. Keeping it fixed tests the replacement direction at matched nominal perturbation magnitude. Independently optimized steering strengths could produce different comparisons. Unit normalization matches the immediate update norm for a given hidden state. Hidden states can diverge during generation.

There are 19 SAE conditions and 37 unique extension conditions, including one shared unsteered baseline. The 300 question IDs and their ordering agree throughout. Every summary accuracy and validity rate was recomputed from per-question records. The entire saved neutral record list is identical across experiments. Alpha, feature pairs and run configuration also match. Input SHA-256 hashes are recorded in verification.json.

## Accuracy at strong positive steering

The unsteered model answered 219/300 questions correctly, with 95.3% answer validity. Accuracy counts invalid answers as wrong.

| Dimension at +9 | SAE | CAA | Shuffled control | CAA minus SAE, percentage points |
|---|---:|---:|---:|---:|
| Valence | 67.3% | 69.7% | 57.3% | +2.3 |
| Arousal | 69.3% | 57.7% | 48.7% | -11.7 |
| Dominance | 69.3% | 71.0% | 68.3% | +1.7 |

![Accuracy and validity sweeps](comparison.png)

CAA never exceeded the 73.0% neutral accuracy anywhere in the sweep. Dominance at +6 tied neutral. The best nonzero SAE conditions improved the total by only one or two questions. These maxima were selected after inspecting the sweep and do not establish improvements on new data.

The largest CAA-versus-SAE difference occurs at arousal +9. Relative to SAE, CAA gained 10 correct answers and lost 45, for a net loss of 35/300. The paired bootstrap 95% interval for this difference is -16.3 to -7.0 percentage points. Exact McNemar p is 0.00000206, with Holm-adjusted p of 0.000214. This supports greater SAE accuracy at this specific operating point in this sample.

For valence +9 and dominance +9, the CAA-versus-SAE intervals include zero. Their higher point estimates provide insufficient evidence of a benefit. A lack of significance also leaves equivalence unresolved.

## Answer validity and truncation

| Arousal +9 measure | SAE | CAA | Shuffled control |
|---|---:|---:|---:|
| Valid answers | 95.0% | 87.0% | 79.3% |
| Accuracy among valid answers | 73.0% | 66.3% | 61.3% |
| Answers reaching the generation limit | 16 | 39 | 61 |

The arousal accuracy loss accompanies lower answer validity and more truncation. On the same 260 questions with valid answers under both SAE and CAA, CAA accuracy is still 8.8 percentage points lower. Thus the observed gap includes changes in correctness among parseable answers. This subset is selected by the generated responses, so it is a descriptive diagnostic rather than an independent causal estimate. Validity measures parseability, and a response can contain a parseable answer even when generation reaches the token limit.

## What the shuffled control shows

The shuffled direction produces substantial losses at positive valence and arousal extremes. CAA outperforms shuffled valence at +9 by 12.3 percentage points, with Holm-adjusted p of 0.00387. At arousal +9, the CAA advantage over shuffled is 9.0 points, but the adjusted p is 0.321.

These controls demonstrate sensitivity to the chosen direction and to strong intervention. Accuracy loss alone cannot establish an emotion-specific mechanism. The control is a balanced sign reversal of four of eight pairs and retains structure from the original contrasts. There is one control seed per dimension, which cannot characterize a distribution of control effects. No independent behavioral validation of induced valence, arousal or dominance was performed.

## Statistical analysis

We compare outcomes by question ID. Exact two-sided McNemar tests use only the discordant correct/incorrect outcomes. One Holm correction family covers all 108 exploratory accuracy comparisons, consisting of three method-pair comparisons and three method-versus-neutral comparisons at each of 18 nonzero dimension/strength combinations. Six tests remain below adjusted p = 0.05. None demonstrates improvement over neutral.

The 10,000-replicate paired bootstrap intervals use seed 0. They are pointwise intervals and are not corrected for the sweep. Correction and bootstrap quantify uncertainty across these sampled questions. They do not account for model families, direction-estimation seeds or benchmark sampling bias. The sampled questions come from a public test split, which also supplied feature-identification task descriptions. The comparison is exploratory.

## Report structure and push preparation

1. Introduce the original SAE replication and the hypothesis that a direct residual contrast might reproduce its reasoning effects.
2. Describe the controlled replacement, alpha reuse, shuffled construction and scoring definitions. Cite the original methods and disclose AI assistance in accordance with mentor guidance.
3. Present the full accuracy and validity figure, then the +9 comparison table. Explain the small SAE best-case gains and the absence of CAA gains over neutral.
4. Develop the arousal result using paired outcomes, corrected tests, validity and truncation. Discuss valence and dominance without claiming equivalence.
5. Discuss control effects, the lack of direct emotion validation, fixed alpha, one seed and the single model/benchmark. Close with the bounded finding that direction estimation changes reasoning outcomes at matched intervention settings.
6. Review the archived inputs, generated tables and verification hashes. Run the analysis command below before committing these files. Keep the result archive and analysis together on the CAA branch for review.

## Reproduce the analysis

From E-steer_2026/faithful, using Python with NumPy installed, run

```bash
python analyze_caa.py results/caa-full
```

The script regenerates analysis_metrics.csv, paired_tests.csv, sweep_summary.csv and verification.json. comparison.csv and comparison.png are the outputs of the original DSMLP evaluation. reference_sae contains the exact prior run records used for the comparison. The reference environment.txt describes the previous SAE environment. The extension did not save a separate package freeze, so identical package versions across both runs have not been established.

## Sources

- [E-STEER paper](https://arxiv.org/abs/2604.00005)
- [Rimsky et al., Steering Llama 2 via Contrastive Activation Addition](https://aclanthology.org/2024.acl-long.828/)
- The team's archived SAE outputs in reference_sae and extension outputs in this directory.

Implementation, analysis code and this interpretation were prepared with ChatGPT/Codex assistance. The team should review the scientific claims and attribution before submission.
