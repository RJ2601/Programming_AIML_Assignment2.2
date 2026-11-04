"""Smoke tests for the numcompute_stream package layout."""

import importlib

import pytest

import numcompute_stream

MODULES = ["tree", "preprocessing", "stats", "metrics", "pipeline", "stream", "visualise", "io"]


def test_version_string():
    assert numcompute_stream.__version__.count(".") == 2


@pytest.mark.parametrize("name", MODULES)
def test_every_module_imports(name):
    module = importlib.import_module(f"numcompute_stream.{name}")
    assert module.__doc__
