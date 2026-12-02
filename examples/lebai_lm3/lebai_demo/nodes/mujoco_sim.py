"""Start the shared MuJoCo node with the bundled LM3 model."""

import os
from pathlib import Path

from dora_mujoco.main import main


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[2] / "models" / "lm3.xml"
    os.environ.setdefault("MODEL_NAME", str(model))
    main()
