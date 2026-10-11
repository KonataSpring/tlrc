#!/usr/bin/env python3
"""Freeze real-data E2E samples using local tokenizers; no model inference or CUDA."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from importlib.metadata import version
from pathlib import Path
import sys

BENCHMARKS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARKS))
sys.path.insert(0, str(BENCHMARKS / "LMCache_e2e"))
from common.experiment_utils import workspace_path, write_json
from common.run_matrix import expand, e2e_command
import benchmark_lmcache_tlrc_common as serving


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
    seen, tokenizers = set(), {}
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
        tokenizer = tokenizers[case["model"]]
        if output.exists():
            sources = serving.load_selected_sources(options, tokenizer)
            print(f"[skip] Valid fixed sample manifest exists: {output}", flush=True)
            continue
        options.source_manifest = None
        print(f"[prepare] model={case['model']} source={case['source']}", flush=True)
        sources = serving.load_source_texts(options, tokenizer, prepare_sources=True)
        records = (serving.make_ldqa_fill_prompt_records(options, tokenizer, sources)
                   + serving.make_long_doc_qa_prompt_records(options, tokenizer, sources)
                   if options.workload == "long-doc-qa" else
                   [r for batch in serving.build_mrc_batches(options, tokenizer, sources) for r in batch])
        window = argparse.Namespace(**vars(options))
        serving.resolve_prepared_length_budget(window, model_dir, records)
        workset = serving.source_workset_evidence(options, tokenizer, sources, records=records)
        report = {"schema_version": 4, "selection_spec": serving.source_selection_spec(options),
                  "selection_policy": "bounded single-scan ranking; balanced shortest SCBench sources, prefix-crop only overflow; nearest original LongBench body; longest complete ShareGPT tail trace; minimum distinct source and token budgets",
                  "resolved_input_tokens": window.max_input_tokens,
                  "resolved_max_model_len": window.max_model_len,
                  "sources": [asdict(source) for source in sources],
                  "request_lengths": [record.input_tokens for record in records],
                  "requests": [serving.prompt_record_for_manifest(record) for record in records],
                  "tokenizer_class": type(tokenizer).__name__,
                  "tokenizer_versions": {name: version(name) for name in ("transformers", "tokenizers")},
                  "source_ids": [source.source_id for source in sources],
                  "workset": workset}
        write_json(output, report)
        print(f"[saved] {output}; sources={len(sources)}, "
              f"workset_tokens={workset['reusable_tokens']}, requests={len(records)}, "
              f"min_tokens={min(r.input_tokens for r in records)}, max_tokens={max(r.input_tokens for r in records)}, "
              f"max_model_len={window.max_model_len}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
