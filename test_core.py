"""Fast CPU checks with no external checkpoints or training images."""

import tempfile
import unittest
from pathlib import Path

import torch

from acb.codebook import MODELS, Codebook, load_bank
from acb.detectors import scores
from evaluate import evaluate


class CoreTests(unittest.TestCase):
    def test_codebooks(self):
        expected = {"yolov3": 6, "yolov5": 8, "yolov8": 8, "faster_rcnn": 7, "detr": 11}
        self.assertEqual(set(expected), set(MODELS))
        for name, n in expected.items():
            keys, values = load_bank(name)
            self.assertEqual(keys.shape, (n, 8192))
            self.assertEqual(values.shape, (n, 256, 32))

    def test_update_and_export(self):
        bank = Codebook("yolov5", 123)
        query = torch.eye(2, 8192)
        value = bank.route(query[0])
        before = value.detach().clone()
        value.square().mean().backward()
        bank.step(value)
        self.assertFalse(torch.equal(before, value))
        self.assertIs(bank.route(query[0]), value)
        bank.route(query[1])
        self.assertEqual(len(bank.entries), 2)
        bank.entries[0].count = 1000
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "test.npz"
            bank.export(file)
            keys, values = load_bank(file)
            torch.testing.assert_close(keys[1], query[1] / 2)
            torch.testing.assert_close(values[0], value.detach())

    def test_scaled_entry_reuse(self):
        q, rare = torch.eye(2, 8192)
        bank = Codebook("faster_rcnn", 123)
        for _ in range(1498):
            bank.route(q)
        for _ in range(3):
            value = bank.route(rare)
            value.square().mean().backward()
            bank.step(value)
        self.assertEqual(len(bank.optimizer.param_groups), 2)
        self.assertEqual(int(bank.optimizer.state[value]["step"]), 2)

    def test_scores(self):
        raw = torch.zeros((1, 2, 85))
        raw[0, :, 4:6] = torch.tensor([[0.9, 0.1], [0.6, 0.8]])
        for name in ["yolov3", "yolov5"]:
            _, value = scores(name, lambda x: raw, None)
            self.assertAlmostEqual(float(value), 1.14, places=6)
        v8 = torch.zeros((1, 84, 2))
        v8[0, 4, 1] = 0.75
        self.assertEqual(float(scores("yolov8", lambda x: v8, None)[1]), 0.75)
        logits = {"pred_logits": torch.zeros((1, 2, 4))}
        self.assertEqual(float(scores("detr", lambda x: logits, None)[1]), 0.25)

        def detector(images):
            return [{"scores": torch.tensor([0.5, 0.9]), "labels": torch.tensor([1, 2])}]

        self.assertEqual(float(scores("faster_rcnn", detector, torch.zeros(1))[1]), 0.5)

    def test_metrics(self):
        b = [0, 0, 10, 10]
        c = [15, 15, 25, 25]
        result = evaluate(
            {"a": [b, c], "b": [b]}, {"a": [b + [0.9], b + [0.8], c + [0.5]], "b": [b + [0.49]]}
        )
        self.assertEqual(result["ASR_pct"], 50)
        self.assertAlmostEqual(result["AP50"], (1 + 2 / 3) / 3)
        self.assertEqual(evaluate({"a": [b]}, {"a": []})["AP50"], 0)


if __name__ == "__main__":
    unittest.main()
