# Qwen3-8B LogiQA replication

Completed on DSMLP on November 24, 2026. This analysis is based on the completed run's report and verified per-question records. It evaluates the LogiQA experiments in Sections 5.2 and 5.6 of [Sun et al. (2026), *How Emotion Shapes the Behavior of LLMs and Agents: A Mechanistic Study*](https://arxiv.org/html/2604.00005v1).

## Research question and method

Does activating features associated with valence, arousal, and dominance change logical reasoning accuracy, and do these features have stronger effects than randomly selected features?

- Model: `Qwen/Qwen3-8B`, greedy decoding in bfloat16, with the steering hook at layer 17.
- SAE: Qwen-Scope's `Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50`, layer 17.
- Feature identification: NRC VAD Lexicon v2.1, eight contrast pairs for each dimension. The procedure retained 9 valence, 6 arousal, and 6 dominance latents.
- Steering strength: alpha = 0.2, chosen using 64 held-out calibration questions. The selection rule required the worst answer validity at the six extreme conditions to retain at least 90% of the unsteered validity rate.
- Main sweep: 300 LogiQA questions for each of 19 unique conditions, including a shared neutral baseline.
- Feature controls: the same 150 questions per condition for the selected, random, and half-replaced latent sets, using the same 19 conditions. These questions are a subset of the 300 main-sweep questions; the 64 calibration questions are disjoint from both evaluation sets.
- Generation limit: 1,024 new tokens per answer, chosen after the initial eight-question pilot found that five neutral answers were truncated at 512 tokens. The 1,024-token neutral check produced seven scorable answers out of eight, up from three.
- Seed: 0. The run used an NVIDIA L40S and PyTorch 2.2.1+cu121 on DSMLP.

The [run profile](../../configs/logiqa-1024.json) records the LogiQA sample size and token limit. The run's [config.json](config.json) records the resolved configuration. AVR measures whether the generated answer can be parsed, and TSR measures accuracy across all questions, including any invalid answers.

## Main results (Figure 5a)

![Main LogiQA steering sweep](figures/logiqa.png)

The neutral condition achieved 73.0% TSR (219 correct answers out of 300) and 95.3% AVR. Answer validity stayed between 94.0% and 97.3% across the complete sweep.

| Dimension | Best nonzero coefficient | Best TSR | Additional correct answers vs. neutral | TSR fluctuation |
|---|---:|---:|---:|---:|
| Valence | +3 | 73.3% | 1 | 8.4% |
| Arousal | -6 | 73.7% | 2 | 6.1% |
| Dominance | -9 | 73.3% | 1 | 5.6% |

Valence has the clearest qualitative agreement with the paper's moderate-positive optimum. Accuracy falls at both endpoints and peaks at +3, although the gain over the neutral baseline is small. Arousal peaks on the negative side in our main sweep. Dominance peaks at the negative endpoint, so its curve does not reproduce a general interior optimum. Valence also induces the largest accuracy fluctuation of the three dimensions in this run, consistent with the sensitivity ordering reported for objective tasks in the paper. The paper's aggregate comparisons across multiple objective tasks have a broader scope than our LogiQA-only sweep.

The observed gains amount to one or two more correct answers than the neutral baseline. Establishing whether these changes are statistically reliable requires paired comparisons using the per-question outcomes and accounting for the selection of the best steering coefficient.

## Feature controls (Figure 8)

![LogiQA latent validation](figures/logiqa_latent_validation.png)

Fluctuation is defined as `(maximum TSR - minimum TSR) / mean TSR` across the seven levels of each emotion dimension. It measures variation in accuracy across a steering sweep.

| Dimension | Selected features | Half-replaced features | Random features |
|---|---:|---:|---:|
| Valence | 7.0% | 8.7% | 10.5% |
| Arousal | 13.7% | 10.3% | 8.7% |
| Dominance | 7.7% | 22.1% | 7.6% |

The published LogiQA validation reports valence fluctuations of 34.1%, 6.6%, and 3.4% for selected, half-replaced, and random features, respectively. Our valence result reverses that ordering. Arousal follows the reported ordering, while the dominance half-replacement control has the greatest fluctuation due to a particularly low accuracy of 62.0% at -9. Overall, the controls do not establish a consistent advantage in behavioral sensitivity for our selected features.

## Interpretation and limitations

This is a partial replication: the steering experiment ran successfully with the paper's model size and layer, and some qualitative patterns were reproduced. The small improvements and inconsistent controls mean the stronger claims about feature specificity remain unconfirmed by this reconstruction.

The authors' exact SAE checkpoint, steering calibration, sample selection, and generation limit were unavailable to us, so these were reconstructed choices. The extracted arousal and dominance directions have cosine similarity 0.752, indicating substantial overlap that could complicate interpretation. The SAE explained the largest fraction of variance at the intended layer (64.3%, compared with 61.1% at layer 16 and 54.3% at layer 18). This provides a check of the hook location. It does not independently establish the emotional meaning of the features. The current control results reflect one fixed random seed and one draw of each random-feature control.

## Run files

This folder contains the verified DSMLP snapshot for `logiqa-8b-full-1024`, along with this interpretation.

| Artifact | Purpose |
|---|---|
| [REPORT.md](REPORT.md) | Original generated tables and paper comparison |
| [results_long.csv](results_long.csv) | Numerical results for plotting and analysis |
| [figures/logiqa.png](figures/logiqa.png) | Main steering curves |
| [figures/logiqa_latent_validation.png](figures/logiqa_latent_validation.png) | Selected, half-replaced, and random-feature comparison |
| [config.json](config.json), [fidelity.json](fidelity.json), [hardware.json](hardware.json), [environment.txt](environment.txt) | Experiment settings, reconstruction differences, and environment |
| [calibration.json](calibration.json), [calibration/](calibration/), [features/](features/) | Steering-strength selection and identified latents |
| [llm/logiqa/](llm/logiqa/), [validation/](validation/) | Per-question responses and scoring records for paired analysis |
| [verification.json](verification.json) | Transfer checksum, individual file hashes, and verification findings |

## Verification

The downloaded archive's SHA-256 checksum matches the DSMLP checksum. All 125 archived result files were retained unchanged, excluding only the empty runtime lock file. Verification covered all 19 main conditions, 57 validation conditions, and 31 calibration conditions (16,234 individual response records). The saved responses were checked against the answer parser, the reported metrics against the saved scores, and all 304 rows of the CSV against the condition records. Regenerating the report and CSV from the saved data produced identical contents after normalizing line endings, and both PNG files decoded successfully. The calibration examples do not overlap the evaluation examples. See [verification.json](verification.json) for the recorded checks and per-file hashes.

This verifies the integrity and internal scoring consistency of the transferred experiment, not the paper's original results. The benchmark's gold labels were not independently downloaded for this check.
