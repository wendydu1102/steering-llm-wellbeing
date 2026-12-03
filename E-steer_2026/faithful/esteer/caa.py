"""Matched-magnitude CAA extension. See CAA.md for inputs and interpretation."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from .config import RunConfig
from .evaluate import conditions, cond_key, evaluate_condition
from .caa_features import task_activation_means
from .model import ModelBundle
from .steering import DIMS, EmotionSteering
from .tasks import REGISTRY


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unit(vector):
    norm = vector.norm()
    if not torch.isfinite(norm) or norm <= 1e-10:
        raise ValueError("Contrast produced a zero or nonfinite direction")
    return vector / norm


def directions(bundle, tasks, pairs, seed):
    labels = sorted({p[key] for group in pairs.values() for p in group for key in ("pos", "neg")})
    means = {word: task_activation_means(bundle, word, tasks, bundle.cfg.feature_batch_size).mean(0)
             for word in labels}
    real, shuffled = {}, {}
    rng = torch.Generator().manual_seed(seed)
    for dim, group in pairs.items():
        diffs = torch.stack([means[p["pos"]] - means[p["neg"]] for p in group])
        real[dim] = unit(diffs.mean(0))
        # Reverse half of the label pairs, consistently across their task prompts.
        signs = torch.ones(len(group))
        signs[torch.randperm(len(group), generator=rng)[:len(group) // 2]] = -1
        shuffled[dim] = unit((diffs * signs[:, None]).mean(0))
    return {"caa": real, "shuffled": shuffled}


def paired(reference, observed):
    base = {r["id"]: r for r in reference}
    ids = [r["id"] for r in observed]
    if len(base) != len(reference) or len(set(ids)) != len(ids) or set(ids) != base.keys() or not ids:
        raise ValueError("Missing or duplicate paired question IDs")
    delta = np.array([int(r["correct"]) - int(base[r["id"]]["correct"]) for r in observed])
    boot = np.random.default_rng(0).choice(delta, (4000, len(delta))).mean(axis=1)
    low, high = np.quantile(boot, [.025, .975])
    return dict(n=len(ids), gains=int(sum(delta == 1)), losses=int(sum(delta == -1)),
                difference_pp=100 * delta.mean(), ci_low_pp=100 * low, ci_high_pp=100 * high)


def run(args):
    source, out = args.baseline, args.out
    cfg = RunConfig(**read(source / "config.json"))
    if set(cfg.tasks) != {"logiqa"}:
        raise ValueError("Expected a LogiQA-only reference run")
    alpha = read(source / "calibration.json")["chosen_alpha"]
    task = REGISTRY["logiqa"]
    examples = task.load(cfg.tasks["logiqa"], cfg.seed)
    ref = source / "llm" / "logiqa"
    if read(ref / "examples.json") != [{"id": e.id, "prompt": e.prompt} for e in examples]:
        raise ValueError("Reference prompts or IDs differ from the loaded dataset")
    features = read(source / "features" / "features.json")
    pairs = {d: features["dims"][d]["pairs"] for d in DIMS}
    tasks = task.descriptions(cfg.n_feature_tasks, cfg.seed + 1000)
    if args.pilot:
        examples = examples[:8]
        cfg.deltas = [-9, 0, 9]
    manifest = dict(config=vars(cfg), alpha=alpha, pairs=pairs, feature_prompts=tasks,
                    evaluation_ids=[e.id for e in examples], pilot=args.pilot, version=1)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError("Output directory contains a different experiment")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    bundle = ModelBundle(cfg)
    vector_path = out / "directions.pt"
    if vector_path.exists():
        vectors = torch.load(vector_path, map_location="cpu", weights_only=True)
    else:
        vectors = directions(bundle, tasks, pairs, cfg.seed)
        torch.save(vectors, out / "directions.tmp")
        os.replace(out / "directions.tmp", vector_path)
    summaries = []
    for method, axes in vectors.items():
        bundle.steering = EmotionSteering(axes, alpha, cfg.delta_max, cfg.eq6_variant)
        for dim, strength in conditions(cfg):
            key = cond_key(dim, strength)
            path = out / ("neutral.json" if dim == "neutral" else f"{method}_{key}.json")
            if not path.exists():
                result = evaluate_condition(bundle, task, examples, dim, strength, cfg)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result), encoding="utf-8")
                os.replace(tmp, path)
            result = read(path)
            baseline = read(ref / (key + ".json"))
            ids = set(manifest["evaluation_ids"])
            sae = [r for r in baseline["records"] if r["id"] in ids]
            row = dict(method=method, dimension=dim, strength=strength,
                       sae_accuracy=np.mean([r["correct"] for r in sae]),
                       sae_validity=np.mean([r["valid"] for r in sae]),
                       accuracy=result["summary"]["TSR"], validity=result["summary"]["AVR"],
                       **paired(sae, result["records"]))
            summaries.append(row)
            print(method, key, row["accuracy"], flush=True)
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    plot_comparison(summaries, out)


def plot_comparison(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey="row")
    for column, dim in enumerate(DIMS):
        for method, color in [("SAE", "#303740"), ("caa", "#007c83"), ("shuffled", "#ac5930")]:
            source = "caa" if method == "SAE" else method
            series = sorted((r for r in rows if r["method"] == source and
                             r["dimension"] in ("neutral", dim)), key=lambda r: r["strength"])
            for index, metric in enumerate(("accuracy", "validity")):
                key = "sae_" + metric if method == "SAE" else metric
                panels[index, column].plot([r["strength"] for r in series],
                                           [100 * r[key] for r in series],
                                           color=color, marker="o", label=method)
        panels[0, column].set_title(dim.capitalize())
        panels[1, column].set_xlabel("Steering level")
    panels[0, 0].set_ylabel("Correct answers (%)")
    panels[1, 0].set_ylabel("Valid answers (%)")
    panels[0, -1].legend()
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args())
