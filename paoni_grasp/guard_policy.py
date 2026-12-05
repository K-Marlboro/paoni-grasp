"""Offline policy for comparing collision screening with grasp outcomes."""

GUARD_MODES = ("strict", "relaxed", "wide", "exploratory")
EXTRA_CLOUD_VOXELS = 25
EXTRA_CLOUD_DEPTH_M = .003


def cloud_excess(stats):
    return max(0., (stats["voxels"] - stats["voxel_limit"]) / EXTRA_CLOUD_VOXELS,
               (stats["max_depth_m"] - stats["depth_limit_m"]) / EXTRA_CLOUD_DEPTH_M)


def cloud_allowed(stats, mode):
    if mode == "exploratory" or stats["passed"]:
        return True
    return mode in ("relaxed", "wide") and cloud_excess(stats) <= (2. if mode == "wide" else 1.)


def interference_penalty(violations, mode="strict"):
    penalty = 0.
    for hit in violations:
        if hit["obstacle"] != "PointCloud":
            penalty += 2.5
        else:
            excess = cloud_excess(hit) / (2. if mode == "wide" else 1.)
            penalty += (.15 + .45 * excess) if excess <= 1. else 2.25 + .25 * excess
    return penalty
