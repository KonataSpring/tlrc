from __future__ import annotations
import pytest
import torch
import bftc
from test_utils import assert_selected_equal, make_bit_tensor

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("mode", ["none", "exp", "sm", "both", "direct"])
def test_selection_union_order_and_reordered_outputs(mode):
    entries = [
        bftc.TensorEntry("z", make_bit_tensor(torch.float16, 33, "cuda"), "L0", 17),
        bftc.TensorEntry("a", make_bit_tensor(torch.float32, 7, "cuda"), "L1", 3),
        bftc.TensorEntry("m", make_bit_tensor(torch.bfloat16, 1, "cuda"), "L1", 8),
        bftc.TensorEntry("unused", make_bit_tensor(torch.float32, 7, "cuda"), "L2", 42),
    ]
    package = bftc.tensors_split_compress(entries, compression_mode=mode).package
    selection = {"tensor_names": ["z", "z"], "layer_names": ["L1"],
                 "tensor_indices": [3], "decompress_all": False}
    expected = {e.name: e.tensor for e in entries[:3]}
    restored = bftc.tensors_decompress_merge(package, selection=selection)
    assert [entry.tensor_index for entry in restored.entries] == [17, 3, 8]
    assert_selected_equal(expected, restored.entries)
    outputs = [bftc.TensorEntry(e.name, torch.empty_like(e.tensor), e.layer_name, e.tensor_index)
               for e in reversed(entries[:3])]
    reused = bftc.tensors_decompress_merge(package, selection=selection, outputs=outputs)
    assert_selected_equal(expected, reused.entries)
    with pytest.raises(Exception, match="match|found|missing"):
        bftc.tensors_decompress_merge(package, selection={"tensor_names": ["absent"]})
