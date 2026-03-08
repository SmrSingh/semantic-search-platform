"""
conftest.py
-----------
Shared pytest configuration and fixtures.

Responsibilities:
  - Register the ``asyncio`` mode for async test functions.
  - Provide shared fixtures used across multiple test modules.

TODO (Step 8):
    Add any shared stub fixtures (StubEmbedder, StubVectorDB, etc.)
    that allow API tests to run without real artifacts.
"""

import pytest


# Enable pytest-asyncio for all async tests in this suite
# Requires: pip install pytest-asyncio
# The mode "auto" automatically handles async test functions without the
# @pytest.mark.asyncio decorator being strictly required.
# ---------------------------------------------------------------------------
# TODO (Step 8): add
#   pytest_plugins = ("pytest_asyncio",)
#   and configure asyncio_mode = "auto" in pytest.ini or pyproject.toml
# ---------------------------------------------------------------------------
