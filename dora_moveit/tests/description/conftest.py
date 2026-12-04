"""Make the in-tree example packages importable for the description tests (only in tests)."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

for example in sorted((REPO / "examples").iterdir()):
    if (example / "pyproject.toml").is_file() and str(example) not in sys.path:
        sys.path.append(str(example))


@pytest.fixture
def fresh_config_cache():
    """load_config() caches per process: clear it for the test and restore it afterwards."""
    import dora_moveit.config as config_module

    saved = config_module._cached_config
    config_module._cached_config = None
    yield config_module
    config_module._cached_config = saved
