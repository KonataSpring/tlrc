"""CPU-only call-contract checks; real-model cache equivalence needs GPU validation."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_adapter


class Cache:
    def __init__(self):
        self.length = 0

    def get_seq_length(self):
        return self.length


class Model:
    def __init__(self, bidirectional=None):
        self.config = SimpleNamespace(to_dict=lambda: {"use_bidirectional_attention": bidirectional})
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        cache = kwargs["past_key_values"]
        if cache is None:
            cache = Cache()
        cache.length += kwargs["input_ids"].shape[1]
        return SimpleNamespace(past_key_values=cache)


class PrefillTests(unittest.TestCase):
    @patch("importlib.metadata.version", return_value="5.12.1")
    def test_chunks_keep_positions_mask_and_cache(self, _version):
        model = Model()
        ids = torch.arange(5).unsqueeze(0)
        cache = model_adapter.prefill_cache(model, ids, 2)
        self.assertEqual(cache.length, 5)
        self.assertEqual([call["input_ids"].shape[1] for call in model.calls], [2, 2, 1])
        self.assertEqual([call["attention_mask"].shape[1] for call in model.calls], [2, 4, 5])
        self.assertEqual([call["position_ids"].tolist() for call in model.calls], [[[0, 1]], [[2, 3]], [[4]]])
        self.assertIsNone(model.calls[0]["past_key_values"])
        self.assertTrue(all(call["past_key_values"] is cache for call in model.calls[1:]))
        self.assertTrue(all(call["use_cache"] and call["logits_to_keep"] == 1 for call in model.calls))
        model.calls.clear()
        self.assertIsNot(model_adapter.prefill_cache(model, ids, 2), cache)
        self.assertIsNone(model.calls[0]["past_key_values"])

    def test_zero_chunk_size_is_one_shot(self):
        model = Model()
        cache = model_adapter.prefill_cache(model, torch.arange(5).unsqueeze(0), 0)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(cache.length, 5)

    @patch("importlib.metadata.version", return_value="5.10.4")
    def test_old_runtime_does_not_silently_use_chunked_continuation(self, _version):
        model = Model()
        with self.assertRaisesRegex(RuntimeError, "transformers>=5.12.1"):
            model_adapter.prefill_cache(model, torch.arange(5).unsqueeze(0), 2)
        self.assertEqual(model.calls, [])

    @patch("importlib.metadata.version", return_value="5.12.1")
    def test_bidirectional_text_rejects_chunking(self, _version):
        with self.assertRaisesRegex(ValueError, "bidirectional"):
            model_adapter.prefill_cache(Model("all"), torch.arange(5).unsqueeze(0), 2)

    def test_missing_cache_fails(self):
        model = Model()
        with patch.object(Model, "__call__", return_value=SimpleNamespace(past_key_values=None)):
            with self.assertRaisesRegex(RuntimeError, "did not return a cache"):
                model_adapter.prefill_cache(model, torch.arange(5).unsqueeze(0), 0)


if __name__ == "__main__":
    unittest.main()
