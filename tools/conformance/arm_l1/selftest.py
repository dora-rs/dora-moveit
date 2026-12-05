"""Forwards to dora_moveit.conformance.arm_l1.selftest; the package command (python -m dora_moveit.conformance.arm_l1.selftest) is the preferred form."""
import sys
from pathlib import Path

try:
    from dora_moveit.conformance.arm_l1.selftest import main
except ImportError:  # a source checkout without the package installed
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "dora_moveit"))
    from dora_moveit.conformance.arm_l1.selftest import main

sys.exit(main(sys.argv[1:]))
