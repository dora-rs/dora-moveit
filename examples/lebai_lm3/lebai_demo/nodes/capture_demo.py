"""Run the LM3 multi-view inspection sequence with optional camera capture."""

from datetime import datetime
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
from dora import Node

from dora_moveit.workflow.move_group import MoveGroup


# Legacy inspection viewpoints. XYZ is in meters, and RPY is in degrees.
VIEWS = {
    "view1": (-0.299, -0.130, 0.710, 16, -85, 28),
    "view2": (-0.304, -0.169, 0.776, 175, -71, -127),
    "view3": (-0.530, 0.037, 0.549, -97, -21, 179),
}


def main():
    node = Node()
    group = MoveGroup("lm3", node=node)
    camera = None
    try:
        camera_index = os.getenv("CAPTURE_CAMERA_INDEX")
        if camera_index is not None:
            import cv2

            camera = cv2.VideoCapture(int(camera_index))
            if not camera.isOpened():
                raise RuntimeError(f"Could not open camera {camera_index}")
            capture_dir = Path(os.getenv("CAPTURE_OUTPUT_DIR", "result_captures"))
            capture_dir.mkdir(parents=True, exist_ok=True)

        for name, view in VIEWS.items():
            pose = np.array(view, dtype=float)
            pose[3:] = np.deg2rad(pose[3:])
            joints = group.compute_ik(pose, timeout=20.0)
            if group.is_stopped:
                return
            if joints is None:
                # Retry nearby positions if the original viewpoint is unreachable.
                for offset in ((0, 0, -0.03), (0.03, 0, 0), (-0.03, 0, 0), (0, 0.03, 0)):
                    nearby = pose.copy()
                    nearby[:3] += offset
                    joints = group.compute_ik(nearby, timeout=20.0)
                    if group.is_stopped:
                        return
                    if joints is not None:
                        break
                else:
                    raise RuntimeError(f"No reachable inspection pose for {name}")
            moved = group.go(joints, timeout=120.0)
            if group.is_stopped:
                return
            if not moved:
                raise RuntimeError(f"Could not complete motion to {name}")
            print(f"[LM3] Reached {name}", flush=True)

            if camera is not None:
                path = capture_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
                try:
                    captured, frame = camera.read()
                    if captured and cv2.imwrite(str(path), frame):
                        print(f"[LM3] Saved {path}", flush=True)
                    else:
                        print(f"[LM3] Could not save capture for {name} to {path}", flush=True)
                except cv2.error as exc:
                    print(f"[LM3] Camera error at {name}: {exc}", flush=True)

        group.set_named_target("home")
        moved = group.go(timeout=120.0)
        if group.is_stopped:
            return
        if not moved:
            raise RuntimeError("Could not return the LM3 to its home position")
        print("[LM3] Inspection complete. Returned home.", flush=True)
        node.send_output("done", pa.array([True], type=pa.bool_()))
    finally:
        if camera is not None:
            camera.release()
        group.shutdown()


if __name__ == "__main__":
    main()
