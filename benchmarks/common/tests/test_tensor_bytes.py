from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.tensor_bytes import assert_tensor_bitwise_equal, logical_tensor_bytes

DTYPES = [torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["scalar", "offset", "empty", "singleton", "slice", "transpose", "broadcast"])
def test_logical_byte_view_preserves_bits_and_input_layout(dtype, layout):
    width = torch.empty((), dtype=dtype).element_size()
    # Byte oracle contains all bit patterns without floating-point conversion.
    raw = torch.arange(32 * width, dtype=torch.uint8)
    base = raw.view(dtype)
    indices = torch.arange(32)
    def select(t):
        if layout == "scalar": return t[0]
        if layout == "offset": return t[7]
        if layout == "empty": return t[1:1:2]
        if layout == "singleton": return t[1:2:3]
        if layout == "slice": return t[1:17:2]
        if layout == "transpose": return t[:16].reshape(4, 4).t()
        return t[1:2].expand(4)
    tensor = select(base)
    original = (tensor.shape, tensor.stride(), tensor.storage_offset())
    expected = raw.reshape(-1, width)[select(indices).reshape(-1)].reshape(-1)
    assert torch.equal(logical_tensor_bytes(tensor), expected)
    assert (tensor.shape, tensor.stride(), tensor.storage_offset()) == original
    assert_tensor_bitwise_equal(tensor, select(base.clone()), name="example")


def test_bitwise_nan_signed_zero_and_layout_errors():
    nan = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)[0]
    assert_tensor_bitwise_equal(nan, nan.clone(), name="nan")
    other = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)[0]
    with pytest.raises(AssertionError, match="Bitwise.*nan"):
        assert_tensor_bitwise_equal(nan, other, name="nan")
    with pytest.raises(AssertionError, match="Bitwise"):
        assert_tensor_bitwise_equal(torch.tensor(0.), torch.tensor(-0.))
    with pytest.raises(AssertionError, match="shape mismatch"):
        assert_tensor_bitwise_equal(torch.tensor(1.), torch.tensor([1.]))
    base = torch.arange(4.)
    with pytest.raises(AssertionError, match="storage_offset mismatch"):
        assert_tensor_bitwise_equal(base[1], base[1].clone())
    sparse = torch.eye(2).to_sparse()
    with pytest.raises(ValueError, match="Cannot obtain logical bytes") as caught:
        logical_tensor_bytes(sparse, name="bad")
    assert caught.value.__cause__ is not None
