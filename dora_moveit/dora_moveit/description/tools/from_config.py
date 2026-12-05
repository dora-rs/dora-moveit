#!/usr/bin/env python3
"""Write an arm description (YAML) from an existing RobotConfig class.

Usage: python -m dora_moveit.description.tools.from_config <config module> <arm name> <out.arm.yaml>
Example: python -m dora_moveit.description.tools.from_config my_robot.config.my_arm my_arm my_arm.arm.yaml

The module must be importable (a config module or package of your own, installed or on PYTHONPATH). The result is checked by loading it back;
simulation layout fields (ARM_QPOS_START, NUM_ACTUATORS, ...) are not part of a description and are dropped.
"""

import argparse
import importlib
import sys
from pathlib import Path

import yaml

from dora_moveit.description.arm import load_arm_description
from dora_moveit.description.legacy import from_config_class

HEADER = (
    "# Arm description (docs/ARM_DESCRIPTION.md), written by dora_moveit.description.tools.from_config from {module}.\n"
    "# The config class and this file must stay equal (dora_moveit/tests/description/test_legacy.py).\n"
    "# The simulation layout fields of the config class are not in here: with ROBOT_DESCRIPTION the arm's joints\n"
    "# start at qpos[0], one actuator per joint (docs/ARM_DESCRIPTION.md, Using a description).\n"
)


def find_config_class(module):
    for attr in dir(module):
        obj = getattr(module, attr)
        if isinstance(obj, type) and attr.endswith("Config") and attr not in ("JointConfig", "DHParams"):
            return obj
    raise SystemExit(f"no class ending with 'Config' in {module.__name__}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("module")
    ap.add_argument("name")
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    cls = find_config_class(importlib.import_module(args.module))
    data = from_config_class(cls, args.name)
    args.out.write_text(HEADER.format(module=args.module) + yaml.safe_dump(data, sort_keys=False, width=120))
    load_arm_description(args.out)
    print(f"wrote {args.out} from {args.module}.{cls.__name__}")


if __name__ == "__main__":
    sys.exit(main())
