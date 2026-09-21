"""CPU-only preparation regressions; no datasets, models, torch or serving."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_lmcache_bftc_common as inputs


class Tokenizer:
    def encode(self, text, **kwargs):
        ids = [ord(char) for char in text]
        return ids[:kwargs["max_length"]] if kwargs.get("truncation") else ids

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, *, return_dict=True, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages) + "<assistant>"
        ids = self.encode(text)
        if kwargs.get("truncation"):
            ids = ids[:kwargs["max_length"]]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)} if return_dict else ids


def options(**overrides):
    values = dict(max_input_tokens=512, min_input_tokens=100, data_source="scbench",
                  ldqa_query_per_document=2, ldqa_max_queries_per_document=4,
                  ldqa_document_length=0, ldqa_question_token_reserve=512,
                  ldqa_shuffle_policy="tile", dataset_split="test", seed=42,
                  mrc_min_history_turns=1, mrc_rounds=3, mrc_shared_prompt_length=16,
                  longbench_target_tokens=200,
                  scbench_overflow_body_tokens=0,
                  mrc_user_input_length=8, mrc_schedule_policy="round_robin",
                  lmcache_chunk_size=16, sharegpt_min_turns=2)
    return argparse.Namespace(**(values | overrides))


def document(name, length):
    return inputs.SourceText(name, 0, "x" * length, question="question A", queries=("question A", "question B"))


class SourcePreparationTests(unittest.TestCase):
    def test_template_counts_ids_not_mapping_fields(self):
        messages = [{"role": "user", "content": "hello"}]
        self.assertEqual(len(Tokenizer().apply_chat_template(messages)), 2)
        self.assertGreater(inputs.count_messages_tokens(Tokenizer(), messages), 2)

    def test_shortest_original_sources_skip_oversized_candidate(self):
        selected = inputs.select_document_sources(
            options(), Tokenizer(), [document("long", 1000), document("a", 180), document("b", 190)], 2, "test")
        self.assertEqual([source.source_id for source in selected], ["a", "b"])
        self.assertTrue(all(s.original_text_tokens == s.retained_text_tokens for s in selected))

    def test_oversized_real_document_is_not_cropped_to_fill_quota(self):
        with self.assertRaisesRegex(RuntimeError, "overflow-body budget"):
            inputs.select_document_sources(
                options(), Tokenizer(), [document("long", 1000), document("short", 180)], 2, "test")

    def test_scbench_ranks_original_length_before_overflow_crop(self):
        args = options(scbench_overflow_body_tokens=200)
        selected = inputs.select_document_sources(
            args, Tokenizer(), [document("a", 1100), document("b", 1000)], 1, "test")
        source = selected[0]
        self.assertEqual(source.source_id, "b")
        self.assertEqual((source.original_text_tokens, source.retained_text_tokens), (1000, 200))
        fill = inputs.document_record(args, Tokenizer(), source, None)
        for index, question in enumerate(source.queries):
            query = inputs.document_record(args, Tokenizer(), source, index)
            self.assertTrue(query.prompt.startswith(fill.prompt))
            self.assertIn(question, query.prompt)
            self.assertLessEqual(query.input_tokens, args.max_input_tokens)

    def test_scbench_keeps_fitting_body_even_above_crop_target(self):
        source = inputs.prepare_ldqa_source(options(scbench_overflow_body_tokens=200), Tokenizer(), document("a", 250))
        self.assertEqual((source.original_text_tokens, source.retained_text_tokens), (250, 250))

    def test_longbench_does_not_use_scbench_overflow_policy(self):
        self.assertIsNone(inputs.prepare_ldqa_source(
            options(data_source="longbench", scbench_overflow_body_tokens=200), Tokenizer(), document("a", 1000)))

    def test_original_preserves_questions_and_shared_document(self):
        selected = inputs.select_document_sources(
            options(), Tokenizer(), [document("a", 180)], 1, "test")
        source = selected[0]
        self.assertEqual(source.retained_text_tokens, source.original_text_tokens)
        fill = inputs.document_record(options(), Tokenizer(), source, None)
        for index in range(2):
            query = inputs.document_record(options(), Tokenizer(), source, index)
            self.assertTrue(query.prompt.startswith(fill.prompt))
            self.assertIn(source.queries[index], query.prompt)
            self.assertLessEqual(query.input_tokens, 512)

    def test_longbench_ranks_original_bodies_nearest_target(self):
        selected = inputs.select_document_sources(
            options(data_source="longbench"), Tokenizer(),
            [document("a", 130), document("b", 210), document("c", 190)], 2, "test")
        self.assertEqual([s.source_id for s in selected], ["c", "b"])

    def test_sharegpt_uses_all_history_before_last_three_rounds(self):
        conversation = tuple({"role": role, "content": f"{role} {i}"}
                             for i in range(8) for role in ("user", "assistant"))
        requests = inputs.sharegpt_tail_requests(options(), conversation)
        self.assertEqual([len(messages) for messages in requests], [11, 13, 15])
        self.assertEqual(requests[0][:-1], list(conversation[:10]))
        self.assertEqual(requests[-1][-1]["content"], "user 7")

    def test_options_preserved_without_answers_or_task_labels(self):
        result = inputs.extract_scbench_queries({"task": "NOT_A_QUERY", "answer": "SECRET",
            "multi_turns": [{"input": "Choose", "options": ["yes", "no"], "answer": "SECRET"}]})
        self.assertEqual(result, ("Choose\nChoices:\nA. yes\nB. no",))

    def test_synthetic_history_is_fitted_once_for_all_rounds(self):
        args = options(data_source="synthetic")
        records = inputs.prepare_mrc_session(args, Tokenizer(), document("s", 1000), 0)
        self.assertEqual(len(records), 3)
        self.assertEqual(len({r.retained_text_tokens for r in records}), 1)
        for previous, current in zip(records, records[1:]):
            self.assertEqual(current.messages[:len(previous.messages)], previous.messages)
            self.assertGreater(current.previous_request_shared_tokens, 0)
            self.assertGreater(current.input_tokens, previous.input_tokens)
        self.assertTrue(all(args.min_input_tokens <= r.input_tokens <= args.max_input_tokens for r in records))

    def test_sharegpt_never_cycles_short_conversations(self):
        conversation = tuple({"role": role, "content": f"{role} {i}"}
                             for i in range(2) for role in ("user", "assistant"))
        source = inputs.SourceText("chat", 0, "", conversation=conversation)
        with self.assertRaisesRegex(ValueError, "too few original turns"):
            inputs.prepare_mrc_session(options(data_source="sharegpt", min_input_tokens=0), Tokenizer(), source, 0)


class TokenizerFingerprintTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model_dir = self.root / "toy"
        self.model_dir.mkdir()
        self.template = self.model_dir / "chat_template.jinja"
        self.template.write_bytes(b"template-a")
        self.tokenizer = Tokenizer()
        source = inputs.prepare_ldqa_source(options(), self.tokenizer, document("a", 180))
        self.manifest = {
            "schema_version": 2, "selection_spec": {}, "tokenizer_class": "Tokenizer",
            "tokenizer_identity": inputs.tokenizer_identity(self.model_dir, self.tokenizer),
            "sources": [asdict(source)],
        }
        self.path = self.root / "sources.json"
        self.args = options(source_manifest=str(self.path), model_dir=self.root, model_name="toy",
                            workload="long-doc-qa", sample_limit=1, scbench_source_ids=[])

    def load(self):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with patch.object(inputs, "source_selection_spec", return_value={}):
            return inputs.load_selected_sources(self.args, self.tokenizer)

    def test_matching_manifest_is_accepted(self):
        self.assertEqual([source.source_id for source in self.load()], ["a"])

    def test_same_size_template_edit_is_rejected(self):
        self.template.write_bytes(b"template-b")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            self.load()

    def test_missing_fingerprint_is_rejected(self):
        self.manifest.pop("tokenizer_identity")
        with self.assertRaisesRegex(ValueError, "no tokenizer/template fingerprint"):
            self.load()

    def test_added_and_removed_assets_are_rejected(self):
        with self.subTest("removed"):
            self.template.unlink()
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                self.load()
        self.template.write_bytes(b"template-a")
        with self.subTest("added"):
            (self.model_dir / "special_tokens_map.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                self.load()

    def test_streaming_hash_preserves_existing_manifest_format(self):
        (self.model_dir / "tokenizer.json").write_bytes(b"x" * (1024 * 1024 + 3))
        expected = hashlib.sha256(type(self.tokenizer).__name__.encode())
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                     "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt"):
            path = self.model_dir / name
            expected.update(name.encode())
            if path.is_file():
                expected.update(path.read_bytes())
        self.assertEqual(inputs.tokenizer_identity(self.model_dir, self.tokenizer), expected.hexdigest())


if __name__ == "__main__":
    unittest.main()
