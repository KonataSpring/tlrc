from __future__ import annotations

import pytest
import torch

import bftc
from test_utils import FLOAT_DTYPES, assert_selected_equal, logical_tensor_bytes, make_bit_tensor


def entry(tensor, name="x"):
    return bftc.TensorEntry(name=name, tensor=tensor)


def test_comparator_accepts_identical_nan_payloads_and_rejects_different_payloads():
    source = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    assert_selected_equal({"x": source}, [entry(source.clone())])
    different = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)
    with pytest.raises(AssertionError, match="Bitwise"):
        assert_selected_equal({"x": source}, [entry(different)])


def test_comparator_distinguishes_signed_zero_and_accepts_scalars():
    positive = torch.tensor(0.0)
    assert_selected_equal({"x": positive}, [entry(positive.clone())])
    with pytest.raises(AssertionError, match="Bitwise"):
        assert_selected_equal({"x": positive}, [entry(torch.tensor(-0.0))])


def test_comparator_rejects_missing_duplicate_and_unexpected_outputs():
    source = torch.zeros(3)
    with pytest.raises(AssertionError, match="Missing"):
        assert_selected_equal({"x": source}, [])
    with pytest.raises(AssertionError, match="Duplicate"):
        assert_selected_equal({"x": source}, [entry(source), entry(source)])
    with pytest.raises(AssertionError):
        assert_selected_equal({"x": source}, [entry(source, "unexpected")])


@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("layout", ["strided", "transpose", "singleton", "empty", "scalar", "broadcast"])
def test_logical_bytes_and_comparator_preserve_strided_encodings(dtype, layout):
    base = make_bit_tensor(dtype, 32)
    indices = torch.arange(base.numel())

    def select(tensor):
        if layout == "strided":
            return tensor[1:17:2]
        if layout == "transpose":
            return tensor.reshape(4, 8).t()
        if layout == "singleton":
            return tensor[1:2:2]
        if layout == "empty":
            return tensor[1:1:2]
        if layout == "scalar":
            return tensor[7]
        return tensor[1:2].expand(4)

    source = select(base)
    restored = select(base.clone())
    layout_before = (tuple(source.shape), tuple(source.stride()), source.storage_offset())
    # Independent byte oracle: select whole byte rows from the contiguous base,
    # never reinterpret a strided floating-point view.
    expected_bytes = base.view(torch.uint8).reshape(-1, base.element_size())[
        select(indices).reshape(-1)
    ].reshape(-1)
    assert torch.equal(logical_tensor_bytes(source), expected_bytes)
    assert_selected_equal({"x": source}, [entry(restored)])
    assert (tuple(source.shape), tuple(source.stride()), source.storage_offset()) == layout_before

    if source.numel():
        changed = base.clone()
        changed.view(torch.uint8)[int(select(indices).reshape(-1)[0]) * base.element_size()] ^= 1
        with pytest.raises(AssertionError, match="Bitwise"):
            assert_selected_equal({"x": source}, [entry(select(changed))])


def test_comparator_still_rejects_layout_mismatch():
    base = make_bit_tensor(torch.float16, 32)
    source = base[1:17:2]
    with pytest.raises(AssertionError):
        assert_selected_equal({"x": source}, [entry(source.clone())])
    other = torch.empty(32, dtype=source.dtype)[0:16:2]
    other.copy_(source)
    with pytest.raises(AssertionError):
        assert_selected_equal({"x": source}, [entry(other)])
