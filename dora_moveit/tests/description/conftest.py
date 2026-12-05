"""Fixtures for the description tests."""

import pytest


@pytest.fixture
def fresh_config_cache():
    """load_config() caches per process: clear it for the test and restore it afterwards."""
    import dora_moveit.config as config_module

    saved = config_module._cached_config
    config_module._cached_config = None
    yield config_module
    config_module._cached_config = saved
