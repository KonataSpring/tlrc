from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addoption("--require-cuda", action="store_true", default=False,
                     help="Fail instead of accepting a GPU-less or CUDA-deselected validation run")


def pytest_configure(config):
    if config.getoption("--require-cuda"):
        import torch
        if not torch.cuda.is_available():
            raise pytest.UsageError("--require-cuda needs a working visible GPU; GPU tests were not validated")


def pytest_collection_finish(session):
    if session.config.getoption("--require-cuda") and not any(
        item.get_closest_marker("cuda") for item in session.items
    ):
        raise pytest.UsageError("--require-cuda selected no CUDA tests")
