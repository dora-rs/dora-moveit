import sys
from pathlib import Path

# the checks are imported as the package ``arm_l1`` (tools/conformance on sys.path), as the scripts do
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
