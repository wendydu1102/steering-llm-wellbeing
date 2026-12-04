# steering-llm-wellbeing

## Repository organization

| Folder | Contents |
|---|---|
| [`E-steer_2026/faithful/`](E-steer_2026/faithful/README.md) | **Q1 project.** Paper-faithful replication of E-STEER (Sun et al. 2026) on Qwen3-8B: the `esteer` package, notebook, tests and archived results. |
| `E-steer_2026/dsmlp/` | Scripts for running jobs on UCSD's DSMLP GPU cluster. |
| [`E-steer_2026/initial_experiment/`](E-steer_2026/initial_experiment/README.md) | Earlier proof of concept on a 0.5B model without an SAE (preliminary experiment in the report's appendix). Not a reproduction of the paper. |
| [`Advice-steering_experiment/`](Advice-steering_experiment/README.md) | Contrastive-steering pilot for decision advice on Qwen2.5-0.5B (preliminary experiment for Q2). |

## Q1 results

All runs used Qwen3-8B with the Qwen-Scope layer-17 SAE on DSMLP.

| Experiment | Results |
|---|---|
| LogiQA SAE sweep, all three axes (300 questions, 1,024 tokens), and feature controls | [`results/logiqa-8b-full-1024`](E-steer_2026/faithful/results/logiqa-8b-full-1024/README.md) |
| SAE vs. CAA vs. shuffled CAA on LogiQA | [`results/caa-full`](E-steer_2026/faithful/results/caa-full/README.md) |
| HumanEval (all three axes), MATH (valence), LogiQA valence at 768 tokens, HumanEval feature controls | [`results/humaneval-math-8b`](E-steer_2026/faithful/results/humaneval-math-8b/README.md) |

Not yet run: TinyStories, HarmBench and the agent tasks.

## How to reproduce the results

There are two ways to reproduce the report:

- **A. Recompute every number and figure from the archived outputs.** No GPU is needed, and it takes about a minute.
- **B. Rerun the experiments.** This needs a GPU with at least 24 GB of memory.

All commands below run from the `E-steer_2026/faithful` folder.

### A. Recompute the report from archived outputs (no GPU)

Every run's per-question outputs (model responses, parsed answers, scores and token counts) are stored as JSON under `E-steer_2026/faithful/results/`, so no data download is needed. You need Python 3 (tested with 3.11 and 3.12), NumPy and Matplotlib.

```bash
git clone https://github.com/wendydu1102/steering-llm-wellbeing.git
cd steering-llm-wellbeing/E-steer_2026/faithful
python -m pip install numpy matplotlib
python reproduce_report.py
python analyze_caa.py results/caa-full
```

- **`reproduce_report.py`** writes three outputs to `report_outputs/`:
  - `summary.md`: every table in the report, including accuracy, mean change, fluctuation, significance tests, validity gaps, feature controls, response length, alpha calibration and per-strength values;
  - `numbers.json`: the same values in machine-readable form;
  - `figures/`: Figures 1 to 4.
- **`analyze_caa.py`** prints the CAA paired tests (exact McNemar with Holm correction over 108 comparisons) and the bootstrap intervals in Table 2. It also rewrites the CSV and JSON summaries in `results/caa-full/`. Run `git checkout results/caa-full` afterwards to restore the archived copies.

### B. Rerun the experiments (GPU)

**Data.** Most inputs download automatically from Hugging Face on the first run and are cached in `HF_HOME` (about 20 GB):
- the model `Qwen/Qwen3-8B`;
- the SAE `Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50` (`layer17.sae.pt`);
- the datasets `datatune/LogiQA2.0`, `openai/openai_humaneval` and `EleutherAI/hendrycks_math`.

The NRC VAD Lexicon v2.1 is licensed for research and cannot be redistributed. Download it from <https://saifmohammad.com/WebPages/nrc-vad.html>, unzip it, and pass the path to `NRC-VAD-Lexicon-v2.1.txt` as shown below.

**Software.** Our runs used one NVIDIA L40S (48 GB) on UCSD's DSMLP, with Python 3.11 and PyTorch 2.2.1+cu121 from DSMLP's `scipy-ml-notebook` image. Install a CUDA build of PyTorch first, then the pinned dependencies:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
```

**Commands.** Set the lexicon path and the substitutions we made relative to the paper. Our substitutions are the public SAE, our own alpha rule, and smaller sample sizes; the [fidelity matrix](E-steer_2026/faithful/README.md#1-fidelity-matrix) lists every change.

```bash
export NRC=/path/to/NRC-VAD-Lexicon-v2.1.txt
export ACK=sae-qwen-scope,alpha,subset-sizes
export COMMON="--model-tier qwen3-8b --nrc-vad-path $NRC --ack $ACK"
```

Each experiment maps to one config in `configs/`. Outputs go to `results_faithful/<run-id>/`.

| Report results | Command |
|---|---|
| LogiQA, all three axes, 1,024 tokens; feature controls; alpha calibration | `python -m esteer.run_experiment --profile logiqa-1024 --run-id logiqa-8b-full-1024 $COMMON --stages preflight,features,calibrate,llm,validation,report` |
| CAA and shuffled CAA on LogiQA (needs the run above) | `python -m esteer.caa --baseline results_faithful/logiqa-8b-full-1024 --out results_faithful/caa-full` |
| HumanEval, all three axes, 768 tokens | `python -m esteer.run_experiment --profile humaneval-768 --run-id humaneval-math-8b $COMMON --stages preflight,features,llm,report` |
| HumanEval feature controls, valence | `ESTEER_VALIDATION_TASK=humaneval ESTEER_VALIDATION_VARIANTS=random,half python -m esteer.run_experiment --profile humaneval-768 --run-id humaneval-math-8b $COMMON --set 'dims=["valence"]' --stages validation` |
| MATH, valence, 150 problems | `python -m esteer.run_experiment --profile math-valence --run-id humaneval-math-8b $COMMON --stages llm,report` |
| LogiQA valence at 768 tokens, with feature controls | `python -m esteer.run_experiment --profile logiqa-768-valence --run-id humaneval-math-8b $COMMON --stages llm,validation,report` |

How the runs fit together:
- **Run order.** Alpha = 0.2 comes from the first run's calibration. The other configs fix it at that value. The last four commands share one run folder, so they reuse the features selected by the HumanEval run.
- **Resuming.** Every stage resumes from where it stopped. If a job is interrupted (DSMLP jobs end after 12 hours), rerun the same command.
- **DSMLP batch jobs.** To use them instead of an interactive session, see [Running on DSMLP](E-steer_2026/faithful/README.md#4-running-on-dsmlp) and set `FAITHFUL_PROFILE` to the config name.

To recompute the report from your own runs, first copy the LogiQA records into the CAA folder (the archived `caa-full` stores them as `reference_sae`):

```bash
mkdir -p results_faithful/caa-full/reference_sae && cp -r results_faithful/logiqa-8b-full-1024/llm results_faithful/caa-full/reference_sae/
python reproduce_report.py --results results_faithful --out report_outputs_rerun
```

Greedy decoding with a fixed seed should give the same records. Small differences are possible on other GPUs or library versions.

## AI and Human Contributions

- **AI:** Claude Code, using Claude Opus 5.5 and Sonnet 5.5, wrote nearly all code under `E-steer_2026`, including the baseline proof of concept, the paper-faithful `faithful/` package and notebook, and unit tests. It also drafted the `SCOPE_Q1.md`, and the Q1 checkpoint report and LaTeX files; looked up datasets and citation records; and proposed labeled fallbacks when paper resources were unavailable.
- **Humans:** Chose the paper, research question, and reduced scope; decided on substitutions, including the public Qwen-Scope SAE and NRC-VAD labels instead of hand-picked words; ran the GPU experiments on DSMLP; reviewed the results and logs; and are responsible for the topics, sources, and contents of the report.
- **Testing and status:** Checks included unit tests, a short end-to-end pipeline run, a test of the steering hook on the actual model, and an alpha-calibration run. The Q1 experiments listed above were completed with Qwen3-8B.

Important prompts are listed in [`AI_USE.md`](AI_USE.md).
