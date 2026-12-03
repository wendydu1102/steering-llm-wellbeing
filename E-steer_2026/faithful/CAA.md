# Comparing SAE and difference-in-means steering on LogiQA

Does changing how we estimate the steering direction change which reasoning questions Qwen3-8B answers correctly? The reference is the team's layer-17 SAE replication. This extension borrows the direction estimator from [Rimsky et al.](https://aclanthology.org/2024.acl-long.828/) and the intervention schedule from [E-STEER](https://arxiv.org/abs/2604.00005).

## Experiment

Use the archived NRC label pairs and regenerate the same eight task descriptions. For each label, average the layer-17 residual activations over the task tokens and then over tasks. For each dimension, average the high-minus-low differences across label pairs. Normalize each direction to unit length. A fixed-seed control reverses half the pairs before averaging and normalization. One shuffled direction per dimension provides a descriptive control. More shuffle seeds would be needed to estimate a null distribution.

Apply the replication's token-norm-scaled hook at the same positions and use its calibrated alpha (0.2 for the saved 8B run). This matches the intervention magnitude at a given hidden state and tests the direction estimator. Independent tuning would answer a different question about the best performance attainable with each method. The full experiment tests 300 questions, seven strength levels and three dimensions, with one shared neutral generation. Pilot mode uses the first eight of those questions and the two endpoints per dimension. Use the pilot for execution checks only.

## Reproduce

Use the working DSMLP GPU environment from the SAE replication, the dependencies in requirements.txt, cached Qwen3-8B weights and the datatune/LogiQA2.0 test split. The replication README covers installation and cache setup. The archived run directory must contain config.json, calibration.json, features/features.json and llm/logiqa with the prompts and scored condition files. Reuse the completed DSMLP run or generate it using the replication instructions. The archived label pairs suffice for this extension. No SAE weights are loaded.

From E-steer_2026/faithful inside the GPU allocation, run:

```bash
BASE="$HOME/e-steer-assets/results/logiqa-8b-full-1024"
python -m esteer.caa --baseline "$BASE" --out "$HOME/e-steer-assets/results/caa-pilot" --pilot
python -m esteer.caa --baseline "$BASE" --out "$HOME/e-steer-assets/results/caa-full"
```

Use a separate output directory for each experiment and one writer per directory. Rerun the same command to resume after interruption. The runner verifies archived question IDs and prompts, saves both sets of directions, and writes per-question scores, comparison.csv and comparison.png.

Review neutral agreement first. Differences between neutral runs can indicate a change in environment or generation batches, especially in the pilot. The figure compares accuracy and answer validity across steering levels. The CSV pairs outcomes by question ID and reports gains, losses, accuracy differences (percentage points) and pointwise paired bootstrap intervals against the matching SAE condition. Treat comparisons across levels as exploratory. Similar accuracy can hide different answers, so inspect gains and losses together. Accuracy changes alone do not establish that the model experiences an emotion.

## Local checks

```bash
python -m unittest discover -s tests -p test_caa.py -v
CAA_TEST_MODEL=/path/to/local/Qwen2.5-0.5B-Instruct python -m unittest discover -s tests -p test_caa.py -v
```

The optional small-model check builds all three directions from short prompts, applies both signs, checks unit norms and compares zero-steering output with ordinary generation. Use the DSMLP comparison for claims about LogiQA accuracy on Qwen3-8B.
