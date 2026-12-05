"""Default locations for prepared frames."""

import argparse
import json
from pathlib import Path


SELECTED_WORKBENCH = Path("results")
SELECTED_BY_FRAME = Path("frames")


def prepared_frame(*, fitted_bin=False):
    """Find a locally prepared frame."""
    for root in (SELECTED_WORKBENCH / "frames", SELECTED_BY_FRAME):
        for path in sorted(root.glob("*/*/mud_poses.json")):
            folder = path.parent
            if not (folder / "scene.npz").is_file():
                continue
            report = json.loads(path.read_text())
            if not any(row.get("pose") and row.get("corners_m") for row in report.get("instances", [])):
                continue
            if fitted_bin and (report.get("workspace") or {}).get("source") != "point_cloud":
                continue
            return folder
    raise ValueError("No prepared frame found. Supply a frame directory with scene.npz and mud_poses.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fitted-bin", action="store_true")
    args = parser.parse_args()
    try:
        print(prepared_frame(fitted_bin=args.fitted_bin))
    except ValueError as exc:
        parser.error(str(exc))
