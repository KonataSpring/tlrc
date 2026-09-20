#!/usr/bin/env python3
"""Freeze real-data E2E samples using local tokenizers; no model inference or CUDA."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import hashlib
from importlib.metadata import version
from pathlib import Path
import sys

BENCHMARKS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS))
sys.path.insert(0, str(BENCHMARKS / "LMCache_e2e"))
from common.experiment_utils import workspace_path, write_json
from common.run_matrix import expand, e2e_command
import benchmark_lmcache_bftc_common as serving


def tokenizer_identity(model_dir: Path, tokenizer: object) -> str:
    # Once per tokenizer at the preparation boundary, never model weights or
    # timed requests. Identical tokenizer assets can reuse an expensive scan.
    digest = hashlib.sha256(type(tokenizer).__name__.encode())
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt"):
        path = model_dir / name
        digest.update(name.encode())
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="benchmarks/configs/matrix_config.json")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--sources", nargs="+", choices=("scbench", "longbench", "sharegpt"),
                        default=["scbench", "longbench", "sharegpt"])
    args = parser.parse_args()
    config = json.loads(workspace_path(args.config).read_text(encoding="utf-8"))
    config["gpu"] = 0  # Case identity only; this command never initializes CUDA.
    command_parser = argparse.ArgumentParser()
    serving.add_common_args(command_parser)
    command_parser.add_argument("--scenarios", nargs="+")
    seen, tokenizers, identities, selections = set(), {}, {}, {}
    for case in expand(config, ["e2e"], args.models):
        key = (case["model"], case["source"])
        if case["source"] not in args.sources or key in seen:
            continue
        seen.add(key)
        output = workspace_path(case["source_manifest"])
        options = serving.normalize_args(command_parser.parse_args(
            e2e_command(case, output.parent, sys.executable)[2:]))
        model_dir = serving.resolve_model_dir(options.model_dir, options.model_name)
        options = serving.make_token_pair_args(options, options.token_pairs[0])
        if case["model"] not in tokenizers:
            tokenizers[case["model"]] = serving.load_tokenizer_for_counting(model_dir, options.trust_remote_code)
            identities[case["model"]] = tokenizer_identity(model_dir, tokenizers[case["model"]])
        tokenizer = tokenizers[case["model"]]
        spec = serving.source_selection_spec(options)
        scan_key = (identities[case["model"]], json.dumps({k: v for k, v in spec.items() if k != "model"}, sort_keys=True))
        if output.exists():
            sources = serving.load_selected_sources(options, tokenizer)
            selections[scan_key] = (case["model"], sources)
            print(f"[skip] Valid fixed sample manifest exists: {output}", flush=True)
            continue
        options.source_manifest = None
        print(f"[prepare] model={case['model']} source={case['source']}", flush=True)
        reused_from = None
        if scan_key in selections:
            reused_from, sources = selections[scan_key]
            print(f"[reuse] Identical tokenizer and selection settings: {reused_from}", flush=True)
        else:
            sources = serving.load_source_texts(options, tokenizer)
            selections[scan_key] = (case["model"], sources)
        records = (serving.make_ldqa_fill_prompt_records(options, tokenizer, sources)
                   + serving.make_long_doc_qa_prompt_records(options, tokenizer, sources)
                   if options.workload == "long-doc-qa" else
                   [r for batch in serving.build_mrc_batches(options, tokenizer, sources) for r in batch])
        window = argparse.Namespace(**vars(options))
        serving.resolve_prepared_length_budget(window, model_dir, records)
        report = {"schema_version": 2, "selection_spec": serving.source_selection_spec(options),
                  "selection_policy": "shortest original per SCBench task, prefix-crop only overflow; nearest original LongBench body; longest complete ShareGPT tail trace",
                  "resolved_input_tokens": window.max_input_tokens,
                  "resolved_max_model_len": window.max_model_len,
                  "sources": [asdict(source) for source in sources],
                  "request_lengths": [record.input_tokens for record in records],
                  "requests": [serving.prompt_record_for_manifest(record) for record in records],
                  "tokenizer_class": type(tokenizer).__name__,
                  "tokenizer_identity": identities[case["model"]],
                  "selection_reused_from_model": reused_from,
                  "tokenizer_versions": {name: version(name) for name in ("transformers", "tokenizers")},
                  "source_ids": [source.source_id for source in sources]}
        write_json(output, report)
        print(f"[saved] {output}; requests={len(records)}, "
              f"min_tokens={min(r.input_tokens for r in records)}, max_tokens={max(r.input_tokens for r in records)}, "
              f"max_model_len={window.max_model_len}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
