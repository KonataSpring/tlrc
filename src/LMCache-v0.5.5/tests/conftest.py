# SPDX-License-Identifier: Apache-2.0
"""Focused fork tests: real native imports, no global allocator substitution."""
import os

os.environ.setdefault("LMCACHE_TRACK_USAGE", "false")
os.environ.setdefault("DO_NOT_TRACK", "1")

import pytest


def pytest_addoption(parser):
    parser.addoption("--require-cuda", action="store_true",
                     help="Require a usable CUDA device and selected CUDA tests")


def pytest_configure(config):
    # Missing native code is an environment failure, never a successful skip.
    import importlib
    importlib.import_module("lmcache.lmcache_native")
    if config.getoption("--require-cuda"):
        import torch
        if not torch.cuda.is_available():
            raise pytest.UsageError("--require-cuda needs a working visible GPU")


def pytest_collection_finish(session):
    if session.config.getoption("--require-cuda") and not any(
        item.get_closest_marker("cuda") for item in session.items
    ):
        raise pytest.UsageError("--require-cuda selected no CUDA tests")
