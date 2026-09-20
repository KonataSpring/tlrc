# BFTC Serving Experiments

The matrix uses LMCache 0.5.5, vLLM 0.29.0 (primary), and SGLang 0.5.20
(optional). Models, datasets, and results are resolved relative to the workspace.
The configuration is [../matrix_config.json](../matrix_config.json); the shared
standard-library scheduler is [../run_matrix.py](../run_matrix.py).

## Run and Inspect

```bash
cd <workspace>
export PYTHON_BIN=${PYTHON_BIN:-/opt/venvs/vllm/bin/python}

# Preview only: no CUDA, model imports, servers, or result directories.
"$PYTHON_BIN" benchmarks/run_matrix.py --groups e2e --dry-run

# First paired SCBench run: one model, raw/BFTC, one clean restart per variant.
"$PYTHON_BIN" benchmarks/run_matrix.py --groups e2e --sources scbench \
  --models Qwen/Qwen3.5-4B --run-repeats 1 --run-id scbench_initial

# Main matrix. Resume requires the identical manifest.
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --run-id serving_main
bash benchmarks/LMCache_e2e/run_e2e_matrix.sh --run-id serving_main --resume

# Optional sensitivity groups; overlapping cases are deduplicated.
"$PYTHON_BIN" benchmarks/run_matrix.py \
  --groups e2e-context e2e-concurrency --run-id serving_sensitivity
"$PYTHON_BIN" benchmarks/run_matrix.py \
  --groups e2e-prefix e2e-tier --run-id serving_controlled

# Supply calibrated absolute CPU-L1 budgets, not a workload-size multiplier.
"$PYTHON_BIN" benchmarks/run_matrix.py --groups e2e-retention \
  --l1-budgets-gib 8 16 32 --run-id serving_capacity
```

The last budget list is an example, not a measured working set for these models.
Calibrate with a baseline fill at a sufficiently large L1 budget first. Use its
committed L1 bytes only when eviction and admission-rejection counters are zero;
choose the final absolute budgets around that working set. The same synthetic
source count, token limit, seed, and trace are then reused at every budget.
There is no tokens-per-GiB architecture estimate or working-set-ratio argument.

## Matrix

All four configured models participate in the main group:
Qwen3.5-4B/9B, Gemma-4-E4B-it/12B-it. Sensitivity groups use Qwen3.5-4B and
Gemma-4-E4B-it. The default engine is vLLM. BFTC uses EXP, ANS, 64 KiB,
LOW_LEVEL + SINGLE_STREAM, workspace reuse, and no core report collection.

| Group | Default design | Cases including 3 independent repeats |
| --- | --- | ---: |
| e2e | Four models; SCBench + LongBench-v2 + ShareGPT; raw/BFTC | 120 |
| e2e-context | Two models; input caps 4K/16K/32K; concurrency 4 | 180 |
| e2e-concurrency | Two models; concurrency 1/2/4; input cap 16K | 180 |
| e2e-prefix | Synthetic; offered prefix fractions 0/0.5/0.9 | 36 |
| e2e-tier | Synthetic; cold/L1/L2 probes | 36 |
| e2e-retention | Three explicit budgets; raw/BFTC x temporary/retain | 72 |

ShareGPT retains round_robin, session_burst, and zipf schedules. These explain
why the main group has more than a single two-workload comparison.
Groups are opt-in, not one giant Cartesian product; selecting all non-capacity
E2E groups together yields 432 unique cases, not the sum of table rows.
Use --sources and --models to narrow a group. --run-repeats changes independent
server restarts; --iters belongs to the direct runner and means measured passes,
not independent repetitions.

The vLLM GPU KV budget is explicitly 8 GiB per paired case by default; adjust
gpu_kv_cache_gib in the config for the hardware, keeping raw/BFTC equal.
No automatic shortening, precision change, or concurrency reduction occurs on OOM.
Text-only serving uses --language-model-only. Full-checkpoint weight benchmarks
are a different scope and include all supported checkpoint tensors.

## Protocol and Metrics

- Long-document QA is quiescent: a document-fill pass followed by reuse passes,
  draining store work after each pass. Multi-round chat is continuous: only the
  complete window gets a final drain. Foreground and committed throughput differ.
- Chat history is replayed from reference turns (or a fixed synthetic response),
  not generated answers, so variants see identical inputs. Thinking is disabled.
  Successful request records include an input-message digest for pair auditing.
- Streaming reads server usage. Missing completion counts stay null, never
  retokenized estimates. TTFT is first content/reasoning output; visible TTFT is
  separate. TPOT is a client request-level first-to-last-output mean divided by
  completion_tokens - 1. It is not token-level ITL; SSE chunks can contain many tokens.
- Request records permit P50/P95 recomputation. Per-pass P99 is emitted only with
  at least 1,000 valid samples. This threshold alone does not establish a reliable
  tail estimate; final inference must account for session/run dependence.
- Native LMCache metrics are enabled symmetrically for both variants, with logging
  subscribers disabled. Core generate_report remains off. Lookup token counters
  distinguish L1 from L2; missing counters or dropped events invalidate token
  deltas. Existing object-hit, eviction, admission, FS I/O, and backlog metrics remain.
- A prefix experiment has exactly two passes: truncated-prefix prime and probe.
  The manifest records actual chat-template token overlap and chunk-aligned overlap.
  Offered reuse is not the measured cache hit rate.
- Tier probes use vLLM with local prefix caching disabled. Cold has one fresh pass.
  L1/L2 have prime + probe; L2 clears L1 only after draining, preserving FS data.
  Counter evidence must show hits in the requested tier and none in the other tier;
  otherwise the case fails. This confirms hit location, not 100% hit coverage.
- Raw and BFTC use the same native --prefetch-policy default/retain option.
  BFTC's retain_prefetched is derived from that option. No eviction-policy rewrite.

## Results and Safety

Matrix output is BM_results/<run_id>/manifest.json, cases/<case_id>/, and logs/.
Cases contain the exact config, runs.csv, requests.jsonl, telemetry.jsonl,
native runner manifests, server logs, and status.json. Failed cases are not
successful zero-latency rows; failures.jsonl records worker failures.
Worker logs also include 200-ms device-memory samples and their sampled peak,
including native allocations. This is not an exact peak or process attribution;
request and telemetry timestamps distinguish serving from startup/cleanup.
Standalone runners retain their existing BM_results/LMCache_e2e defaults.

The scheduler waits for GPU idle at experiment boundaries, records temperature
and utilization, and stops on fatal CUDA/native crashes. Ctrl-C allows worker
finally blocks to terminate servers before temporary FS cleanup.
Resume skips only complete cases with an identical manifest, benchmark source
identity and input-file metadata. It does not hash large input payloads.

Model/connector support still requires server-side verification. The benchmark
does not claim that mixed recurrent/attention state is fully supported merely
because the model starts; missing required status/counter data is an error.
SGLang remains available via --engine sglang and SGLANG_PYTHON, but controlled
tier probes are vLLM-only. No Llama/Mistral or datacenter-GPU evidence is implied.

The old model-named matrices and environment-variable sweeps were removed.
Small workload shell scripts now forward to the same scheduler; pass CLI options
rather than obsolete STAGES/ENGINES/RETAIN_PREFETCHED_SWEEP variables.
