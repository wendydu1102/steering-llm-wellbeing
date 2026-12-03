"""Run with python -m unittest discover -s tests -p test_caa.py."""
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch

from esteer.caa import directions, paired, run, unit
from esteer.config import RunConfig
from esteer.model import GenOut, ModelBundle
from esteer.tasks.common import Example
from esteer.tasks.objective import LogiQA
from esteer.steering import EmotionSteering, DIMS


class TestCAA(unittest.TestCase):
    def test_pair_by_id(self):
        ref = [dict(id="a", correct=True), dict(id="b", correct=False)]
        result = paired(ref, [dict(id="b", correct=True), dict(id="a", correct=False)])
        self.assertEqual((result["gains"], result["losses"], result["difference_pp"]), (1, 1, 0))
        with self.assertRaises(ValueError):
            paired(ref, ref + ref)

    def test_pilot_outputs(self):
        class LocalTask(LogiQA):
            def load(self, n, seed):
                return [Example("q1", "Choose A.", {"gold": "A"})]

        class LocalModel:
            def generate(self, prompts, max_tokens, deltas):
                return [GenOut("Answer: A", 3, True) for _ in prompts]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "reference"
            out = Path(tmp) / "pilot"
            ref = base / "llm" / "logiqa"
            ref.mkdir(parents=True)
            (base / "features").mkdir()
            def save(path, value):
                path.write_text(json.dumps(value), encoding="utf-8")
            save(base / "config.json", asdict(RunConfig(tasks={"logiqa": 1})))
            save(base / "calibration.json", {"chosen_alpha": 0.2})
            save(base / "features/features.json", {"dims": {d: {"pairs": []} for d in DIMS}})
            save(ref / "examples.json", [{"id": "q1", "prompt": "Choose A."}])
            record = {"id": "q1", "correct": True, "valid": True}
            for key in ["neutral"] + [f"{d}_{s}" for d in DIMS for s in ("-9", "+9")]:
                save(ref / (key + ".json"), {"records": [record]})
            axes = {d: torch.ones(1) for d in DIMS}
            with (
                patch.dict("esteer.caa.REGISTRY", {"logiqa": LocalTask()}),
                patch("esteer.caa.ModelBundle", return_value=LocalModel()),
                patch("esteer.caa.directions", return_value={"caa": axes, "shuffled": axes}) as build,
            ):
                args = SimpleNamespace(baseline=base, out=out, pilot=True)
                run(args)
                run(args)
                build.assert_called_once()
            self.assertEqual(len((out / "comparison.csv").read_text().splitlines()), 15)
            self.assertGreater((out / "comparison.png").stat().st_size, 0)

    def test_unit(self):
        torch.testing.assert_close(unit(torch.tensor([3., 4.])), torch.tensor([.6, .8]))
        with self.assertRaises(ValueError):
            unit(torch.zeros(3))

    @unittest.skipUnless(os.getenv("CAA_TEST_MODEL"), "set CAA_TEST_MODEL to a local Qwen snapshot")
    def test_real_model(self):
        torch.set_num_threads(2)
        cfg = RunConfig(model_name=os.environ["CAA_TEST_MODEL"], model_dtype="float32", layer=17)
        bundle = ModelBundle(cfg)
        pairs = {
            "valence": [("happy", "sad"), ("joyful", "unhappy")],
            "arousal": [("excited", "calm"), ("alert", "sleepy")],
            "dominance": [("powerful", "helpless"), ("confident", "submissive")],
        }
        pairs = {d: [dict(pos=p, neg=n) for p, n in group] for d, group in pairs.items()}
        axes = directions(bundle, ["Read the passage.", "Choose the correct answer."], pairs, 0)
        prompts = ["Which number is larger, two or five?"]
        neutral = bundle.generate(prompts, 4)[0].text
        for method in axes.values():
            bundle.steering = EmotionSteering(method, 0.2)
            self.assertEqual(bundle.generate(prompts, 4, {"valence": 0})[0].text, neutral)
            for dim in DIMS:
                self.assertAlmostEqual(method[dim].norm().item(), 1., places=5)
                for sign in [-9, 9]:
                    outputs = bundle.generate(prompts, 4, {dim: sign})
                    self.assertEqual(len(outputs), 1)


if __name__ == "__main__":
    unittest.main()
