"""Gripper frame and local pose correction shared by the simulator and offline pipeline."""

import numpy as np
from scipy.spatial.transform import Rotation


def grasp_frame(corners):
    corners = np.asarray(corners, dtype=float)
    origin = corners[:6].mean(axis=0)
    x = corners[0] - corners[2]
    x /= np.linalg.norm(x)
    y = corners[0] - corners[5]
    y -= x * np.dot(x, y)
    y /= np.linalg.norm(y)
    offset = (corners[6:12].mean(axis=0) - origin) / 2
    return origin, np.column_stack((x, y, np.cross(x, y))), offset


DEFAULT_APPROACH_MM = 20.
ACTION_FLAGS = ("dx-mm", "dy-mm", "yaw-deg", "dz-mm", "approach-mm", "roll-deg", "pitch-deg")


def action_parameters(action):
    """Expand legacy planar actions to X/Y/yaw/Z/approach/roll/pitch."""
    defaults = (0., 0., 0., 0., DEFAULT_APPROACH_MM, 0., 0.)
    if not 3 <= len(action) <= len(defaults):
        raise ValueError("Expected three to seven grasp action parameters")
    return (*action, *defaults[len(action):])


def action_args(action):
    return [f"--{name}={value}" for name, value in zip(ACTION_FLAGS, action_parameters(action))]


def apply_action(axes, action):
    dx, dy, yaw, dz, _, roll, pitch = action_parameters(action)
    local_rotation = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()
    corrected_axes = axes @ local_rotation
    shift = corrected_axes @ np.array([dx, dy, 0.]) / 1000
    shift[2] += dz / 1000
    return corrected_axes, shift, corrected_axes @ axes.T


WORKSPACE_KEYS = ("center_box_bottom", "box_size", "box_rotation_angle")
ALIGNMENT_TOLERANCE_M = 0.03


def outside_workspace(points, workspace):
    """Identify points outside the calibrated bin with a 30 mm observation tolerance."""
    center = np.asarray(workspace["center_box_bottom"])
    rotation = Rotation.from_euler("z", workspace["box_rotation_angle"], degrees=True)
    local = rotation.inv().apply(points - center)
    base_x, base_y, top_x, top_y, height = workspace["box_size"]
    height_fraction = np.clip(local[:, 2] / height, 0, 1)
    half_sizes = (np.array([base_x, base_y])
                  + height_fraction[:, None] * np.array([top_x - base_x, top_y - base_y])) / 2
    return ((local[:, 2] < -ALIGNMENT_TOLERANCE_M)
            | (local[:, 2] > height + ALIGNMENT_TOLERANCE_M)
            | (np.abs(local[:, :2]) > half_sizes + ALIGNMENT_TOLERANCE_M).any(axis=1))


def grasp_overlap(points, corners):
    """Count target points inside the planner's tapered grasp envelope."""
    corners = np.asarray(corners)
    origin, axes, _ = grasp_frame(corners)
    geometry = (corners[:12] - origin) @ axes
    local = (points - origin) @ axes
    depth = -float(geometry[6:, 2].mean())
    fraction = np.clip(-local[:, 2] / depth, 0, 1)
    width_top = np.ptp(geometry[:6, 1])
    width_bottom = np.ptp(geometry[6:, 1])
    width = width_top + (width_bottom - width_top) * fraction
    # Leave two voxels for differences between sampled points and envelope surfaces.
    margin = .012
    return int(np.count_nonzero((np.abs(local[:, 0]) <= np.ptp(geometry[:, 0]) / 2 + margin)
                               & (np.abs(local[:, 1]) <= width / 2 + margin)
                               & (local[:, 2] >= -depth - margin) & (local[:, 2] <= margin)))


def check_alignment(report, scene):
    """Check frame calibration and association of each planned pose with its target."""
    xyz, labels, ids = scene
    workspace = report.get("workspace")
    if not workspace:
        raise ValueError("Include the fitted workspace geometry in mud_poses.json")
    if workspace.get("source") == "unresolved":
        report["alignment"] = {"workspace_mismatch": False, "workspace_unresolved": True,
                               "outside_fraction": None}
        return report
    mud_mask = labels == 1
    outside = np.zeros(len(xyz), dtype=bool)
    outside[mud_mask] = outside_workspace(xyz[mud_mask], workspace)
    outside_fraction = float(outside[mud_mask].mean()) if mud_mask.any() else 0.0
    report["workspace"] = workspace
    report["alignment"] = {"workspace_mismatch": outside_fraction > .5,
                           "outside_fraction": outside_fraction}
    for row in report["instances"]:
        mask = mud_mask & (ids == row["instance"])
        points = xyz[mask]
        corners = row.get("corners_m")
        if not len(points) or corners is None or not len(corners) or not row.get("pose"):
            continue
        target_outside_fraction = float(outside[mask].mean())
        inside = grasp_overlap(points, corners)
        origin = np.asarray(corners[:6]).mean(axis=0)
        delta_xy = np.linalg.norm(origin[:2] - points[:, :2].mean(axis=0)) * 1000
        reason = None
        if report["alignment"]["workspace_mismatch"] or target_outside_fraction > .5:
            reason = "workspace_mismatch"
        elif inside < 10:
            reason = "grasp_misses_target"
        row["alignment"] = {"status": reason or "ok", "target_points_in_grasp": inside,
                            "target_outside_fraction": target_outside_fraction,
                            "grasp_to_target_xy_mm": float(delta_xy)}
    return report
