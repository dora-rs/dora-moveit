"""Forwards to dora_moveit.description.tools.from_config; the package command (python -m dora_moveit.description.tools.from_config) is the preferred form."""
import sys
from pathlib import Path

try:
    from dora_moveit.description.tools.from_config import main
except ImportError:  # a source checkout without the package installed
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dora_moveit"))
    from dora_moveit.description.tools.from_config import main

sys.exit(main(sys.argv[1:]))
