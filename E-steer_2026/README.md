# E-STEER

| Folder | What it is |
|---|---|
| [`faithful/`](faithful/README.md) | **Main Q1 work.** Paper-faithful replication on Qwen3-8B with the Qwen-Scope layer-17 SAE: code, notebook, tests and archived results for LogiQA, HumanEval, MATH and the CAA comparison. |
| [`initial_experiment/`](initial_experiment/README.md) | Earlier proof of concept for Q2 work: Qwen2.5-0.5B-Instruct, regression-based VAD directions, five logic questions. Kept as a pipeline baseline; not a reproduction of the paper and not comparable with `faithful/`. |
| `dsmlp/` | DSMLP job scripts. `submit_faithful.sh` runs `faithful/`; `submit_dsmlp.sh` runs `initial_experiment/`. Copy `dsmlp.env.example` to `dsmlp.env` (git-ignored) first. |
| `requirements-dsmlp.txt` | DSMLP dependencies (no PyTorch; the DSMLP image provides a CUDA-matched build). |
