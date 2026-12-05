"""Fit the floor and visible U-shaped bin rim in a historical point cloud."""

import numpy as np


class BinFitError(ValueError):
    """The visible point cloud does not constrain the complete bin model."""


def fit_floor(points):
    rng = np.random.default_rng(82)
    sample = points[rng.choice(len(points), min(4500, len(points)), replace=False)]
    triplets = sample[rng.integers(len(sample), size=(900, 3))]
    normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    flat = (areas > .015) & (np.abs(normals[:, 2]) > .985 * areas)
    if not flat.any():
        return None
    normals = normals[flat] / normals[flat, 2, None]
    levels = (triplets[flat, 0] * normals).sum(axis=1)
    counts = np.count_nonzero(np.abs(sample @ normals.T - levels) < .012, axis=0)
    index = counts.argmax()
    if counts[index] < max(180, .24 * len(sample)):
        return None
    floor = sample[np.abs(sample @ normals[index] - levels[index]) < .012]
    design = np.column_stack((floor[:, :2], np.ones(len(floor))))
    sx, sy, height = np.linalg.lstsq(design, floor[:, 2], rcond=None)[0]
    return np.array([-sx, -sy, 1.]), float(height), int(counts[index])


def rail(cross, along, outer):
    """Find a narrow band backed by many different positions along the rim."""
    best = None
    for center in outer + np.arange(-.10, .101, .008):
        hits = along[np.abs(cross - center) < .014]
        if len(hits) < 30:
            continue
        span = float(np.diff(np.quantile(hits, [.05, .95]))[0])
        _, counts = np.unique(np.floor(hits / .08), return_counts=True)
        coverage = np.count_nonzero(counts >= 3)
        if coverage < 6 or span < .45:
            continue
        value = coverage + min(len(hits), 350) / 350
        if best is None or value > best[0]:
            best = value, float(center), len(hits)
    return best


def estimate_bin(points, nominal):
    if len(points) < 1500:
        raise BinFitError("insufficient_background_points")
    floor = fit_floor(points)
    if floor is None:
        raise BinFitError("floor_plane_not_supported")
    normal, level, floor_support = floor
    z_above_floor = points @ normal - level
    base_x, base_y, top_x, top_y, height = nominal["box_size"]
    rim = (z_above_floor >= height - .075) & (z_above_floor <= height + .065)
    rim_xy = points[rim, :2]
    if len(rim_xy) < 250:
        raise BinFitError("insufficient_rim_points")
    best = None
    for yaw in nominal["box_rotation_angle"] + np.arange(-8., 8.01, .5):
        rad = np.deg2rad(yaw)
        rotation = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        x, y = (rim_xy @ rotation).T
        low_y, high_y = np.quantile(y, [.035, .965])
        back = rail(x, y, np.quantile(x, .95))
        side_low = rail(y, x, low_y)
        side_high = rail(y, x, high_y)
        if back is None or side_low is None or side_high is None:
            continue
        width = side_high[1] - side_low[1]
        if not .85 * top_y <= width <= 1.18 * top_y:
            continue
        score = back[0] + side_low[0] + side_high[0] - .025 * abs(yaw - nominal["box_rotation_angle"])
        if best is None or score > best[0]:
            best = score, yaw, rotation, x, y, back, side_low, side_high
    if best is None:
        raise BinFitError("three_rim_edges_not_supported")
    _, yaw, rotation, x, y, back, side_low, side_high = best
    rear = back[1]
    lateral = (side_low[1] + side_high[1]) / 2
    width = side_high[1] - side_low[1]
    along_floor = points[np.abs(z_above_floor) < .015, :2] @ rotation
    floor_x = along_floor[np.abs(along_floor[:, 1] - lateral) < .35 * width, 0]
    if len(floor_x) < 100:
        raise BinFitError("opening_edge_not_supported")
    front = float(np.quantile(floor_x, .015))
    length = rear - front
    if not .80 * top_x <= length <= 1.20 * top_x:
        raise BinFitError("opening_to_back_length_out_of_range")
    line_mask = ((np.abs(x - rear) < .014) | (np.abs(y - side_low[1]) < .014)
                 | (np.abs(y - side_high[1]) < .014))
    measured_height = float(np.median(z_above_floor[rim][line_mask]))
    # The surveyed upper rails are exterior surfaces. Keep 25 mm on each
    # wall for the metal rim and fit uncertainty when modeling the interior.
    usable_width = width - .05
    usable_length = length - .025
    center_xy = rotation @ np.array([front + usable_length / 2, lateral])
    center_z = level - np.dot(normal[:2], center_xy)
    # Use the nominal taper when the lower wall sections are obscured by mud.
    lower_x = min(usable_length, usable_length * base_x / top_x)
    lower_y = min(usable_width, usable_width * base_y / top_y)
    return dict(center_box_bottom=[*center_xy.tolist(), float(center_z)],
                box_size=[lower_x, lower_y, usable_length, usable_width, measured_height],
                box_rotation_angle=float(yaw), source="point_cloud",
                open_side="x_minus", evidence={
                    "floor_inliers": floor_support, "rim_inliers": [back[2], side_low[2], side_high[2]],
                    "floor_normal": (normal / np.linalg.norm(normal)).tolist(),
                    "outside_width_m": width, "observed_length_m": length})
