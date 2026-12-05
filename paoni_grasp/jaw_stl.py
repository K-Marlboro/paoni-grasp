"""Read the two millimeter-scale, constant-section jaws in the supplied CAD."""
from pathlib import Path
import struct

import numpy as np


def read_sections(path):
    raw = path.read_bytes()
    count, = struct.unpack_from("<I", raw, 80)
    if len(raw) != 84 + 50 * count:
        raise ValueError("Expected a binary STL")
    records = np.frombuffer(raw, offset=84, dtype=[("normal", "<f4", 3),
                                                  ("vertices", "<f4", (3, 3)), ("flags", "<u2")])
    triangles = records["vertices"].astype(float) / 1000
    low = triangles.min(axis=(0, 1))
    high = triangles.max(axis=(0, 1))
    # In CAD, Y is extrusion width, X is the closing axis, and the lower
    # end on CAD Z is the inward-reaching toe.
    cap = triangles[(abs(triangles[:, :, 1] - low[1]) < 1e-8).all(axis=1)]
    mid = (low + high) / 2
    sections = {}
    for side in (-1, 1):
        faces = cap[(side * (cap[:, :, 0] - mid[0]) > 0).all(axis=1)]
        points, indices = np.unique(faces[:, :, [0, 2]].reshape(-1, 2), axis=0, return_inverse=True)
        faces = indices.reshape(-1, 3)
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        edges, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = points[edges[counts == 1]]
        if not len(boundary):
            raise ValueError(f"No STL section for jaw {side}")
        boundary = (boundary - mid[[0, 2]]) * [side, 1]
        z = np.unique(boundary[:, :, 1])
        # The outlines are single intervals in Y at each Z. Validate at
        # the midpoint of every strip so a different mesh cannot silently
        # be approximated by filling a hole or a concave recess.
        a, b = boundary.transpose(1, 0, 2)

        def intersections(level):
            varying = a[:, 1] != b[:, 1]
            crosses = varying & ((level >= np.minimum(a[:, 1], b[:, 1]))
                                 & (level <= np.maximum(a[:, 1], b[:, 1])))
            aa, bb = a[crosses], b[crosses]
            return aa[:, 0] + (bb[:, 0] - aa[:, 0]) * (level - aa[:, 1]) / (bb[:, 1] - aa[:, 1])

        for level in (z[:-1] + z[1:]) / 2:
            if len(intersections(level)) != 2:
                raise ValueError(f"STL jaw {side} is not a single strip at Z={level}")
        sections[side] = np.array([(level, hits.min(), hits.max())
                                   for level in z if len(hits := intersections(level))])
    return high[1] - low[1], high[2] - low[2], sections


WIDTH, HEIGHT, SECTIONS = read_sections(Path(__file__).with_name("assets") / "jaw_part1.stl")
# Keep the authored left/right difference, and place the assembly in the
# existing virtual actuator opening. STL does not specify actuator travel.
CAD_HALF_GAP = min(profile[:, 1].min() for profile in SECTIONS.values())
