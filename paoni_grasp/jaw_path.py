"""Conservative swept-volume checks for hinged STL jaw colliders."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection

from .jaw_geometry import OPEN_GAP_M, jaw_cells, extrude_polygon
from .jaw_motion import SIDES, angular_grid, hinge, hinge_center, rotation
from .pose_geometry import DEFAULT_APPROACH_MM


APPROACH_M = DEFAULT_APPROACH_MM / 1000
STATIC_PATH_MARGIN_M = .005
NEIGHBOR_PATH_MARGIN_M = .003

SUPPORT_DIRECTIONS = np.array([v for v in product((-1., 0., 1.), repeat=3) if any(v)])
SUPPORT_DIRECTIONS /= np.linalg.norm(SUPPORT_DIRECTIONS, axis=1)[:, None]


@dataclass(frozen=True)
class Obstacle:
    name: str
    normals: np.ndarray
    bounds: np.ndarray
    low: np.ndarray
    high: np.ndarray


def box(name, center, size, axes, margin):
    half = np.asarray(size) / 2 + margin
    normals = np.vstack((axes.T, -axes.T))
    bounds = normals @ center + np.tile(half, 2)
    extent = np.abs(axes) @ half
    return Obstacle(name, normals, bounds, center - extent, center + extent)


def cylinder(name, center, axes, length, radius, margin):
    # Use an outer polygon, so the check encloses the full USD cylinder.
    angles = np.arange(24) * (2 * np.pi / 24)
    normals = np.vstack((axes[:, 0], -axes[:, 0],
                         np.cos(angles)[:, None] * axes[:, 1] + np.sin(angles)[:, None] * axes[:, 2]))
    bounds = normals @ center + np.r_[np.repeat(length / 2 + margin, 2), np.repeat(radius + margin, 24)]
    extent = (length / 2 + margin) * np.abs(axes[:, 0])
    extent += (radius + margin) / np.cos(np.pi / 24) * np.linalg.norm(axes[:, 1:], axis=1)
    return Obstacle(name, normals, bounds, center - extent, center + extent)


def observed_neighbor(name, points, margin):
    """Enclose observed points, with a 20 mm allowance under the visible surface."""
    origin = points.mean(axis=0) - [0., 0., .01]
    normals = SUPPORT_DIRECTIONS
    bounds = ((points - origin) @ normals.T).max(axis=0)
    bounds += .002 + np.maximum(0., -.02 * normals[:, 2])
    vertices = HalfspaceIntersection(np.column_stack((normals, -bounds)), np.zeros(3)).intersections + origin
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    for index, (a, b, c) in enumerate(vertices[faces]):
        if np.dot(np.cross(b - a, c - a), hull.equations[index, :3]) < 0:
            faces[index] = faces[index, ::-1]
    # Axis-aligned support planes are present, so the inflated hull has this AABB.
    low = points.min(axis=0) - [.002, .002, .022] - margin
    high = points.max(axis=0) + .002 + margin
    obstacle = Obstacle(name, normals, bounds + normals @ origin + margin, low, high)
    return obstacle, vertices, faces


def check_path(center, axes, angles, width, height, inset, approach_m, lift_m, obstacles,
               *, open_gap=OPEN_GAP_M, stable=False, approach_direction=None):
    """Check linear approach/lift and enclose the swept arc of each convex strip."""
    vertical = np.array([0., 0., 1.])
    approach_offset = approach_m * (vertical if approach_direction is None else approach_direction)
    for index, (side, angle) in enumerate(zip(SIDES, angles)):
        pivot = hinge(side, height, inset)
        world_pivot = center + hinge_center(side, height, inset, open_gap) @ axes.T
        samples = angular_grid(angle, step=5.)
        poses = [rotation(side, value).T @ axes.T for value in samples]
        for section in jaw_cells(side, height, inset, stable=stable):
            local, _ = extrude_polygon(section, side, width)
            local -= pivot
            worlds = [local @ pose + world_pivot for pose in poses]
            radius = np.linalg.norm(local[:, 1:], axis=1).max()
            # Each vertex follows an arc. Inflate the endpoint hull by the
            # maximum distance from that arc to its chord.
            pad = radius * (1. - np.cos(np.deg2rad(samples[1] - samples[0]) / 2))
            phases = [("approach", worlds[0] + approach_offset, worlds[0], 0.),
                      *(("close", start, end, pad) for start, end in zip(worlds, worlds[1:])),
                      ("lift", worlds[-1], worlds[-1] + lift_m * vertical, 0.)]
            for phase, start, end, padding in phases:
                swept = np.vstack((start, end))
                low, high = swept.min(axis=0) - padding, swept.max(axis=0) + padding
                nearby = [obj for obj in obstacles if np.all(low <= obj.high) and np.all(high >= obj.low)]
                if not nearby:
                    continue
                equations = ConvexHull(swept).equations
                for obj in nearby:
                    # A separating face against the obstacle's bounding box
                    # rules out a collision before solving the intersection.
                    normals = equations[:, :3]
                    low_projection = np.sum(normals * np.where(normals >= 0, obj.low, obj.high), axis=1)
                    if np.any(low_projection + equations[:, 3] > padding + 1e-9):
                        continue
                    check = linprog(np.zeros(3), A_ub=np.vstack((equations[:, :3], obj.normals)),
                                    b_ub=np.r_[-equations[:, 3] + padding, obj.bounds],
                                    bounds=list(zip(low, high)), method="highs")
                    if check.status != 2:
                        return dict(phase=phase, jaw=index, obstacle=obj.name,
                                    witness_scene_m=check.x.tolist() if check.x is not None else None)
    return None
