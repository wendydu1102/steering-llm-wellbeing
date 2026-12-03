"""Recompute the archived CAA versus SAE comparison without loading a model."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(left, right):
    difference = np.array([int(a["correct"]) - int(b["correct"]) for a, b in zip(left, right)])
    gains, losses = int(sum(difference == 1)), int(sum(difference == -1))
    discordant = gains + losses
    p = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(gains, losses) + 1)) / 2 ** discordant)
    bootstrap = np.random.default_rng(0).choice(difference, (10000, len(left))).mean(axis=1) * 100
    low, high = np.quantile(bootstrap, [.025, .975])
    common = [(a, b) for a, b in zip(left, right) if a["valid"] and b["valid"]]
    return dict(gains=gains, losses=losses, difference_pp=float(difference.mean() * 100),
                ci_low_pp=float(low), ci_high_pp=float(high), p_exact=p,
                common_valid_n=len(common),
                common_valid_difference_pp=(100 * sum(int(a["correct"]) - int(b["correct"])
                                                        for a, b in common) / len(common) if common else None))


def analyze(root):
    manifest = read(root / "manifest.json")
    reference = root / "reference_sae"
    ids = manifest["evaluation_ids"]
    assert len(ids) == len(set(ids)) == 300
    assert manifest["pilot"] is False
    cfg = read(reference / "config.json")
    assert cfg == manifest["config"], "Reference and extension settings differ"
    features = read(reference / "features/features.json")
    assert manifest["pairs"] == {dim: value["pairs"] for dim, value in features["dims"].items()}
    assert manifest["alpha"] == read(reference / "calibration.json")["chosen_alpha"]
    examples = read(reference / "llm/logiqa/examples.json")
    assert [e["id"] for e in examples] == ids
    methods = ("sae", "caa", "shuffled")
    dims = ("valence", "arousal", "dominance")
    cache, metrics, fingerprints = {}, [], {}

    def condition(method, dim, strength):
        key = "neutral" if strength == 0 else f"{dim}_{strength:+g}"
        if method == "sae":
            path = reference / "llm/logiqa" / (key + ".json")
        else:
            path = root / ("neutral.json" if strength == 0 else f"{method}_{key}.json")
        data = read(path)
        records = data["records"]
        assert len(records) == 300 and [r["id"] for r in records] == ids, path
        assert data["alpha"] == manifest["alpha"], path
        assert all(not r["correct"] or r["valid"] for r in records), path
        accuracy = sum(r["correct"] for r in records) / 300
        validity = sum(r["valid"] for r in records) / 300
        assert abs(accuracy - data["summary"]["TSR"]) < 1e-10, path
        assert abs(validity - data["summary"]["AVR"]) < 1e-10, path
        fingerprints[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return records, dict(method=method, dimension=dim, strength=strength,
                             correct=sum(r["correct"] for r in records), accuracy=accuracy,
                             validity=validity, accuracy_given_valid=accuracy / validity,
                             truncated=sum(not r["finished"] for r in records),
                             mean_tokens=sum(r["n_new_tokens"] for r in records) / 300)

    for method in methods:
        for dim in dims:
            for strength in (-9, -6, -3, 0, 3, 6, 9):
                records, row = condition(method, dim, strength)
                cache[method, dim, strength] = records
                metrics.append(row)
    for dim in dims:
        assert cache["sae", dim, 0] == cache["caa", dim, 0], "Neutral records changed"
    comparisons = []
    for dim in dims:
        for strength in (-9, -6, -3, 3, 6, 9):
            for left, right in (("caa", "sae"), ("shuffled", "sae"), ("caa", "shuffled")):
                comparisons.append(dict(comparison=f"{left}_vs_{right}", dimension=dim,
                                        strength=strength, **compare(cache[left, dim, strength], cache[right, dim, strength])))
            for method in methods:
                comparisons.append(dict(comparison=f"{method}_vs_neutral", dimension=dim,
                                        strength=strength, **compare(cache[method, dim, strength], cache[method, dim, 0])))
    # One Holm family includes all 108 exploratory accuracy comparisons.
    maximum = 0.
    for rank, row in enumerate(sorted(comparisons, key=lambda r: r["p_exact"])):
        maximum = max(maximum, min(1., row["p_exact"] * (len(comparisons) - rank)))
        row["p_holm"] = maximum
    write_csv(root / "analysis_metrics.csv", metrics)
    write_csv(root / "paired_tests.csv", comparisons)
    summary = []
    for method in methods:
        for dim in dims:
            rows = [r for r in metrics if r["method"] == method and r["dimension"] == dim]
            best = max(r["accuracy"] for r in rows)
            summary.append(dict(method=method, dimension=dim, best_accuracy=best,
                                best_levels=",".join(str(r["strength"]) for r in rows if r["accuracy"] == best),
                                fluctuation= (max(r["accuracy"] for r in rows) - min(r["accuracy"] for r in rows)) /
                                np.mean([r["accuracy"] for r in rows])))
    write_csv(root / "sweep_summary.csv", summary)
    for path in [root / "manifest.json", reference / "config.json", reference / "features/features.json",
                 reference / "calibration.json", reference / "llm/logiqa/examples.json", root / "directions.pt"]:
        fingerprints[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "verification.json").write_text(json.dumps(dict(n_questions=300, unique_extension_conditions=37,
        neutral_records_identical=True, comparisons=len(comparisons), bootstrap_replicates=10000,
        bootstrap_seed=0, sha256=fingerprints), indent=2), encoding="utf-8")
    for row in comparisons:
        if row["p_holm"] < .05:
            print(row["comparison"], row["dimension"], row["strength"],
                  round(row["difference_pp"], 2), "Holm", round(row["p_holm"], 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
