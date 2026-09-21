"""Shared pytest marker declarations; model download is never part of a unit test."""
def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: requires a working CUDA GPU")
