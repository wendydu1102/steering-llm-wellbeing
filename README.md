# steering-llm-wellbeing

## Repository organization

| Folder | Contents |
|---|---|
| [`E-steer_2026/faithful/`](E-steer_2026/faithful/README.md) | **Q1 project.** Paper-faithful replication of E-STEER (Sun et al. 2026) on Qwen3-8B: the `esteer` package, notebook, tests and archived results. |
| `E-steer_2026/dsmlp/` | Scripts for running jobs on UCSD's DSMLP GPU cluster. |
| [`E-steer_2026/initial_experiment/`](E-steer_2026/initial_experiment/README.md) | Earlier proof of concept on a 0.5B model without an SAE (preliminary experiment in the report's appendix). Not a reproduction of the paper. |
| [`Advice-steering_experiment/`](Advice-steering_experiment/README.md) | Contrastive-steering pilot for decision advice on Qwen2.5-0.5B (preliminary experiment in the report's appendix). |

## Q1 results

All runs used Qwen3-8B with the Qwen-Scope layer-17 SAE on DSMLP.

| Experiment | Results |
|---|---|
| LogiQA SAE sweep, all three axes (300 questions, 1,024 tokens), and feature controls | [`results/logiqa-8b-full-1024`](E-steer_2026/faithful/results/logiqa-8b-full-1024/README.md) |
| SAE vs. CAA vs. shuffled CAA on LogiQA | [`results/caa-full`](E-steer_2026/faithful/results/caa-full/README.md) |
| HumanEval (all three axes), MATH (valence), LogiQA valence at 768 tokens, HumanEval feature controls | [`results/humaneval-math-8b`](E-steer_2026/faithful/results/humaneval-math-8b/README.md) |

Not yet run: TinyStories, HarmBench and the agent tasks.

## AI and Human Contributions

- **AI:** Claude Code, using Claude Opus 5.5 and Sonnet 5.5, wrote nearly all code under `E-steer_2026`, including the baseline proof of concept, the paper-faithful `faithful/` package and notebook, and unit tests. It also drafted the `SCOPE_Q1.md`, and the Q1 checkpoint report and LaTeX files; looked up datasets and citation records; and proposed labeled fallbacks when paper resources were unavailable.
- **Humans:** Chose the paper, research question, and reduced scope; decided on substitutions, including the public Qwen-Scope SAE and NRC-VAD labels instead of hand-picked words; ran the GPU experiments on DSMLP; reviewed the results and logs; and are responsible for the topics, sources, and contents of the report.
- **Testing and status:** Checks included unit tests, a short end-to-end pipeline run, a test of the steering hook on the actual model, and an alpha-calibration run. The Q1 experiments listed above were completed with Qwen3-8B.

Important prompts are listed in [`AI_USE.md`](AI_USE.md).
