"""Forwards to dora_moveit.conformance.cli; the package command (dora-moveit-check) is the preferred form."""
import sys
from pathlib import Path

try:
    from dora_moveit.conformance.cli import main
except ImportError:  # a source checkout without the package installed
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dora_moveit"))
    from dora_moveit.conformance.cli import main

sys.exit(main(sys.argv[1:]))
