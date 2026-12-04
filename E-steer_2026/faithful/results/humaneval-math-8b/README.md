# Qwen3-8B HumanEval, MATH and LogiQA (768-token) runs

DSMLP run `full-20261124-160943`, completed November 24, 2026. The run was resumed several times with different axes and tasks; this folder is the final snapshot. It uses the same model, SAE, selected features (9 valence, 6 arousal, 6 dominance) and steering strength (alpha = 0.2) as [`logiqa-8b-full-1024`](../logiqa-8b-full-1024/README.md).

## Contents

| Folder | Experiment | Items | Token limit |
|---|---|---:|---:|
| `llm/humaneval/` | SAE sweep, all three axes (19 conditions) | 164 | 768 |
| `llm/math/` | SAE sweep, valence only | 150 | 1,024 |
| `llm/logiqa/` | SAE sweep, valence only | 300 | 768 |
| `validation/{random,half}/humaneval/` | Feature controls, valence (the selected-feature sweep is `llm/humaneval/`) | 164 | 768 |
| `validation/{original,random,half}/logiqa/` | Feature controls, valence | 150 | 768 |
| `calibration/` | Alpha grid at valence +/-9 on 64 held-out LogiQA questions | 64 | 768 |

Each JSON file in `llm/` and `validation/` holds the per-item records for one condition (`neutral.json` is the shared unsteered baseline). These records are the source for every number below.

**Caution:** `REPORT.md`, `figures/`, `results_long.csv` and `config.json` were rewritten by the last resumed stage. For example, `config.json` shows `dims: ["dominance"]` and `tasks: {"humaneval": 164}`. They do not describe the whole run; use the per-item records.

HumanEval controls were run with `ESTEER_VALIDATION_TASK=humaneval ESTEER_VALIDATION_VARIANTS=random,half` (see `esteer/calibrate.py`). Single-axis sweeps use the `dims` config option (`AXES` in the notebook).

## Main results

Mean change averages each item's change from baseline over the six nonzero settings (percentage points, +/- half-width of the 95% interval). Significance uses exact McNemar tests with Holm correction within each task.

| Task | Axis | Baseline | Mean change | Fluctuation | Settings below baseline |
|---|---|---:|---:|---:|---:|
| HumanEval | Valence | 84.8% | -8.9 +/- 4.1 | 24.5% | 6/6 |
| HumanEval | Arousal | 84.8% | -7.3 +/- 4.4 | 15.5% | 6/6 |
| HumanEval | Dominance | 84.8% | -1.9 +/- 2.7 | 8.8% | 4/6 |
| MATH | Valence | 68.7% | -7.2 +/- 3.9 | 21.3% | 6/6 |

- HumanEval: 4 of 18 settings were significantly worse than baseline (valence -9 and +9, arousal -9 and -6). None was better.
- MATH: valence -9 (55.3%) was significantly worse than baseline.
- HumanEval feature controls (valence): fluctuation 24.5% selected, 24.7% half-replaced, 23.1% random; mean change -8.9, -9.5 and -9.8 points. Random features degraded accuracy as much as the selected ones.
- LogiQA valence at 768 tokens: baseline 71.0% accuracy and 92.3% answer validity, against 73.0% and 95.3% at 1,024 tokens.
