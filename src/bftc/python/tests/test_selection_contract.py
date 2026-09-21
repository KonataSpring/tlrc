from __future__ import annotations
import pytest
import torch
import bftc

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("mode", ["none", "exp", "sm", "both", "direct"])
def test_selection_union_order_and_reordered_outputs(mode):
    entries = [
        bftc.TensorEntry("z", torch.zeros(33, device="cuda", dtype=torch.bfloat16), "L0", 17),
        bftc.TensorEntry("a", torch.ones(33, device="cuda", dtype=torch.bfloat16), "L1", 3),
        bftc.TensorEntry("m", torch.full((33,), 2, device="cuda", dtype=torch.bfloat16), "L1", 8),
    ]
    package = bftc.tensors_split_compress(entries, compression_mode=mode).package
    selection = {"tensor_names": ["z", "z"], "layer_names": ["L1"],
                 "tensor_indices": [3], "decompress_all": False}
    restored = bftc.tensors_decompress_merge(package, selection=selection)
    assert [entry.tensor_index for entry in restored.entries] == [17, 3, 8]
    outputs = [bftc.TensorEntry(e.name, torch.empty_like(e.tensor), e.layer_name, e.tensor_index)
               for e in reversed(entries)]
    reused = bftc.tensors_decompress_merge(package, selection=selection, outputs=outputs)
    actual = {e.tensor_index: e.tensor for e in reused.entries}
    for entry in entries:
        assert torch.equal(actual[entry.tensor_index].view(torch.uint8), entry.tensor.view(torch.uint8))
    with pytest.raises(Exception, match="match|found|missing"):
        bftc.tensors_decompress_merge(package, selection={"tensor_names": ["absent"]})
