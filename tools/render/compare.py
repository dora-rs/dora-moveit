"""Forwards to dora_moveit.render.compare_cli; the package command (python -m dora_moveit.render.compare_cli) is the preferred form."""
import sys
from pathlib import Path

try:
    from dora_moveit.render.compare_cli import main
except ImportError:  # a source checkout without the package installed
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dora_moveit"))
    from dora_moveit.render.compare_cli import main

sys.exit(main(sys.argv[1:]))
