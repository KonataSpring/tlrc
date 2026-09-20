from __future__ import annotations

import pytest
import torch

import bftc
from test_utils import assert_selected_equal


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
