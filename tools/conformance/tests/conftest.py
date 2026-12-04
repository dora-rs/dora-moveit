import sys
from pathlib import Path

# ``arm_check`` and ``arm_l1`` are imported as packages (tools/conformance on sys.path), as run.py does
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
