"""Generate a wholly synthetic, prepared frame for the ranking quickstart."""

import argparse
import json
from pathlib import Path

import numpy as np


def cylinder(center, length, radius):
    angle, x = np.meshgrid(np.linspace(0, 2 * np.pi, 80, endpoint=False),
                           np.linspace(-length / 2, length / 2, 44))
    return np.column_stack((x.ravel(), radius * np.cos(angle.ravel()),
                            radius * np.sin(angle.ravel()))) + center


def write_demo(out):
    rng = np.random.default_rng(24)
    out.mkdir(parents=True, exist_ok=True)
    target = cylinder([0., 0., .079], .25, .075)
    neighbor = cylinder([.30, .22, .067], .19, .062)
    floor = np.column_stack((rng.uniform(-.45, .45, 1600), rng.uniform(-.4, .4, 1600), np.zeros(1600)))
    cloud = np.vstack((target, neighbor, floor))
    labels = np.repeat((1, 1, 0), (len(target), len(neighbor), len(floor)))
    ids = np.repeat((1, 2, 0), (len(target), len(neighbor), len(floor)))
    np.savez_compressed(out / "scene.npz", xyz_base_m=cloud, semantic=labels, instance=ids)
    planar = np.array([[.11, .12], [0., .12], [-.11, .12], [-.11, -.12], [0., -.12], [.11, -.12]])
    planar[:, 1] *= -1
    corners = np.vstack((np.column_stack((planar, np.repeat(.008, 6))),
                         np.column_stack((planar, np.repeat(.168, 6)))))
    report = {"coordinate_frame": "base", "position_unit": "mm", "angle_unit": "deg", "euler_order": "ZYX",
              "workspace": {"source": "point_cloud", "center_box_bottom": [0, 0, 0],
                            "box_size": [.9, .8, .9, .8, .5], "box_rotation_angle": 0., "open_side": "x_minus"},
              "instances": [{"instance": 1, "status": "available", "rank": 1, "corners_m": corners.tolist(),
                             "pose": {"x": 0., "y": 0., "z": 8., "rx": 180., "ry": 0., "rz": 0.}}]}
    (out / "mud_poses.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    write_demo(parser.parse_args().out)
