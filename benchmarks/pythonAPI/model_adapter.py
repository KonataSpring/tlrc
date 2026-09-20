"""Text-prefill snapshots without imposing a homogeneous attention-cache layout."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import torch


def text_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("text_config") or config


def model_class(config: Any) -> Any:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    # Dispatch by the registered config, not a guessed model-name substring.
    if type(config) in AutoModelForImageTextToText._model_mapping:
        return AutoModelForImageTextToText
    if type(config) in AutoModelForCausalLM._model_mapping:
        return AutoModelForCausalLM
    raise ValueError(f"No supported text-prefill loader for {type(config).__name__}; update transformers")


def prefill_cache(model: Any, input_ids: torch.Tensor, chunk_tokens: int) -> Any:
    """Materialize one native cache through consecutive, unpadded text chunks."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("Text prefill requires one nonempty, unpadded token sequence")
    if chunk_tokens < 0:
        raise ValueError("prefill chunk size must be nonnegative")
    length = input_ids.shape[1]
    step = chunk_tokens or length
    config = text_config(model.config.to_dict())
    if step < length:
        from importlib.metadata import version
        from packaging.version import Version

        # This baseline contains the cached multi-token convolution/recurrent
        # continuation used by Qwen3.5, not just its single-token decode path.
        if Version(version("transformers")) < Version("5.12.1"):
            raise RuntimeError("Chunked KV prefill requires transformers>=5.12.1; use --prefill-chunk-tokens 0 for one-shot")
        if config.get("use_bidirectional_attention") == "all":
            raise ValueError("Chunked prefill cannot preserve bidirectional text attention")
    mask = torch.ones_like(input_ids)
    positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
    cache = None
    with torch.inference_mode():
        for begin in range(0, length, step):
            end = min(begin + step, length)
            outputs = model(
                input_ids=input_ids[:, begin:end], attention_mask=mask[:, :end],
                position_ids=positions[:, begin:end], past_key_values=cache,
                use_cache=True, logits_to_keep=1, return_dict=True,
            )
            cache = outputs.past_key_values
            if cache is None:
                raise RuntimeError("Model did not return a cache during prefill")
            # Do not retain logits, hidden states or per-call shared KV views
            # while allocating the next chunk's activations.
            del outputs
            if not hasattr(cache, "get_seq_length") or int(cache.get_seq_length()) != end:
                raise RuntimeError(f"Native cache did not advance to the expected {end} tokens")
    return cache


def cache_entries(cache: Any) -> list[tuple[int, str, torch.Tensor]]:
    if cache is None:
        raise ValueError("Prefill returned no cache")
    entries: list[tuple[int, str, torch.Tensor]] = []
    fields = {"keys": "key", "values": "value", "conv_states": "conv_state",
              "recurrent_states": "recurrent_state"}
    if hasattr(cache, "layers"):
        for index, layer in enumerate(cache.layers):
            found = False
            for attribute, kind in fields.items():
                value = getattr(layer, attribute, None)
                states = value if isinstance(value, Mapping) else dict(enumerate(value if isinstance(value, (tuple, list)) else [value]))
                for slot, tensor in states.items():
                    if isinstance(tensor, torch.Tensor) and tensor.numel():
                        state_kind = f"{kind}_{slot}" if len(states) > 1 else kind
                        entries.append((index, state_kind, tensor))
                        found = True
            initialized = bool(getattr(layer, "is_initialized", False))
            for name in ("is_conv_states_initialized", "is_recurrent_states_initialized"):
                flags = getattr(layer, name, {})
                initialized |= any(flags.values()) if isinstance(flags, Mapping) else bool(flags)
            if not found and initialized:
                raise ValueError(f"Initialized cache layer {index} ({type(layer).__name__}) has no known state")
    elif hasattr(cache, "key_cache"):
        for attribute, kind in {"key_cache": "key", "value_cache": "value",
                                "conv_states": "conv_state", "recurrent_states": "recurrent_state"}.items():
            value = getattr(cache, attribute, [])
            values = value.items() if isinstance(value, Mapping) else enumerate(value)
            for index, tensor in values:
                if isinstance(tensor, torch.Tensor) and tensor.numel():
                    entries.append((index, kind, tensor))
    elif isinstance(cache, (list, tuple)):
        for index, pair in enumerate(cache):
            if len(pair) != 2:
                raise ValueError("Only explicit (key, value) legacy cache pairs are supported")
            for kind, tensor in zip(("key", "value"), pair):
                if isinstance(tensor, torch.Tensor) and tensor.numel():
                    entries.append((index, kind, tensor))
    else:
        raise ValueError(f"Unsupported cache type: {type(cache).__name__}")
    if not entries:
        raise ValueError("No nonempty cache tensors")
    return entries


def materialize(cache: Any, chunk_tokens: int) -> tuple[OrderedDict, dict[str, Any]]:
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    tensors: OrderedDict[str, torch.Tensor] = OrderedDict()
    descriptors, aliases, seen = [], {}, {}
    attention_bytes = state_bytes = 0
    entries = cache_entries(cache)
    sequence_lengths = []
    for layer, kind, source in entries:
        name = f"layer_{layer:02d}.{kind}"
        identity = (str(source.device), source.data_ptr(), str(source.dtype),
                    tuple(source.shape), tuple(source.stride()))
        if identity in seen:
            aliases[name] = seen[identity]
            continue
        seen[identity] = name
        attention = kind in ("key", "value")
        if attention and source.ndim != 4:
            raise ValueError(f"{name}: expected [batch, heads, sequence, dim], got {tuple(source.shape)}")
        nbytes = source.numel() * source.element_size()
        descriptors.append({"name": name, "kind": kind, "shape": list(source.shape),
                            "dtype": str(source.dtype), "bytes": nbytes,
                            "token_axis": 2 if attention else None})
        if attention:
            attention_bytes += nbytes
            sequence_lengths.append(int(source.shape[2]))
            for part, begin in enumerate(range(0, source.shape[2], chunk_tokens)):
                tensors[f"{name}.chunk_{part:04d}"] = source[:, :, begin:begin + chunk_tokens, :].detach().cpu().contiguous()
        else:
            state_bytes += nbytes
            tensors[name] = source.detach().cpu().contiguous()
    seq = max(sequence_lengths, default=0)
    return tensors, {
        "layers": len({entry[0] for entry in entries}), "batch_size": int(entries[0][2].shape[0]),
        "kv_heads": 0, "head_dim": 0, "sequence_tokens": seq,
        "chunk_tokens": chunk_tokens, "chunk_count": (seq + chunk_tokens - 1) // chunk_tokens,
        "tensor_count": len(tensors), "original_kv_bytes": attention_bytes + state_bytes,
        "dtype": ",".join(sorted({str(t.dtype).removeprefix("torch.") for t in tensors.values()})),
        "attention_bytes": attention_bytes, "recurrent_state_bytes": state_bytes,
        "cache_type": type(cache).__name__,
        "empty_layer_indices": ([i for i in range(len(cache.layers)) if i not in {e[0] for e in entries}]
                                if hasattr(cache, "layers") else []),
        "descriptors": descriptors, "aliases": aliases,
        "coverage": "materialized cache state; aliases stored once; not a serving-connector coverage claim",
    }
