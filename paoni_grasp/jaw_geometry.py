"""CAD jaw profiles shared by the viewer, point screening, and simulation."""

import numpy as np

from .jaw_stl import CAD_HALF_GAP, HEIGHT, SECTIONS, WIDTH


CRESCENT_PROFILE = "stl_part1"
EMBEDDING_MODEL = "measured_load_proxy_v8"
CONTACT_MODEL = "stl_part1_lower_hinge_v12"
DEFAULT_ARC_FRICTION = .8
TIP_BAND_RATIO = .12
JAW_WIDTH_M = WIDTH
JAW_HEIGHT_M = HEIGHT
LEGACY_JAW_WIDTH_M = .090
LEGACY_JAW_HEIGHT_M = .144
JAW_INSET_M = .024
LEGACY_OPEN_GAP_M = .290
PREVIOUS_OPEN_GAP_M = .270
OPEN_CLEARANCE_M = .130
ARC_SCALE = .85
ARC_SEGMENTS = 12
POINT_VOXEL_M = .006
POINT_MAX_VOXELS = 105
POINT_MAX_DEPTH_M = .013
POINT_CLOSE_MAX_VOXELS = 125
POINT_CLOSE_MAX_DEPTH_M = .0132


def arc_offset(z, half_height, sagitta):
    radius = (half_height**2 + sagitta**2) / (2 * sagitta)
    return np.sqrt(np.maximum(0, radius**2 - z**2)) - (radius - sagitta)


def legacy_section(height=LEGACY_JAW_HEIGHT_M, inset=JAW_INSET_M, *, arc_scale=ARC_SCALE):
    """Return inner and outer circular arcs as (outward Y, local Z) coordinates."""
    z = np.linspace(-height / 2, height / 2, ARC_SEGMENTS + 1)
    inner = np.column_stack((arc_offset(z, height / 2, height * .16 * arc_scale) - inset, z))
    outer = np.column_stack((arc_offset(z, height / 2, height * .38 * arc_scale) - inset, z))
    outer[[0, -1]] = inner[[0, -1]]
    return inner, outer


def jaw_section(side, height=JAW_HEIGHT_M, inset=JAW_INSET_M):
    """Return the exact piecewise-linear section as outward Y and height."""
    z, inner, outer = SECTIONS[side].T
    z = z * (height / JAW_HEIGHT_M)
    return (np.column_stack((inner - CAD_HALF_GAP - inset, z)),
            np.column_stack((outer - CAD_HALF_GAP - inset, z)))


def jaw_clearance(open_gap, height=JAW_HEIGHT_M, inset=JAW_INSET_M):
    """Minimum inside gap at the same height, across both CAD jaws."""
    left, right = (jaw_section(side, height, inset)[0] for side in (-1, 1))
    z = np.union1d(left[:, 1], right[:, 1])
    gap = open_gap + np.interp(z, left[:, 1], left[:, 0]) + np.interp(z, right[:, 1], right[:, 0])
    return float(gap.min())


OPEN_GAP_M = OPEN_CLEARANCE_M - jaw_clearance(0.)


# CAD section boundaries chosen to avoid sub-millimeter PhysX convex slivers.
# At nominal CAD dimensions the maximum cross-section deviation is 1.01 mm.
STABLE_BOUNDARIES = {
    -1: [0, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 18, 20, 22, 24, 25, 27, 30, 31, 34, 36, 37, 39, 41, 43, 47],
    1: [0, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 18, 20, 22, 24, 25, 27, 29, 32, 33, 36, 37, 39, 41, 43, 47],
}


def jaw_cells(side, height=JAW_HEIGHT_M, inset=JAW_INSET_M, *, stable=False):
    inner, outer = jaw_section(side, height, inset)
    if stable:
        inner, outer = inner[STABLE_BOUNDARIES[side]], outer[STABLE_BOUNDARIES[side]]
    for i in range(len(inner) - 1):
        cell = np.array([inner[i], outer[i], outer[i + 1], inner[i + 1]])
        # A CAD tip can terminate in a single vertex.
        yield cell[1:] if np.allclose(cell[0], cell[1], atol=1e-9) else (
            cell[:3] if np.allclose(cell[2], cell[3], atol=1e-9) else cell)


def extrude_polygon(section, side, width):
    mirrored = section * [side, 1]
    points = np.vstack([np.column_stack((np.full(len(section), x), mirrored))
                        for x in (-width / 2, width / 2)])
    n = len(section)
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, j + n, i + n))
    return points, [face[::-1] for face in faces] if side < 0 else faces


def jaw_mesh(side, width=JAW_WIDTH_M, height=JAW_HEIGHT_M, inset=JAW_INSET_M):
    """Build the closed visual mesh without interior faces between CAD strips."""
    inner, outer = jaw_section(side, height, inset)
    section, indices = np.unique(np.round(np.vstack((inner, outer)), 9), axis=0, return_inverse=True)
    inner_ids, outer_ids = np.split(indices, 2)
    n = len(section)
    faces = []
    for i in range(len(inner) - 1):
        a, b = inner_ids[i:i + 2]
        c, d = outer_ids[i:i + 2]
        cap = tuple(dict.fromkeys((a, c, d, b)))
        faces.extend((cap[::-1], tuple(v + n for v in cap),
                      (c, d, d + n, c + n), (b, a, a + n, b + n)))
    for a, c in ((inner_ids[0], outer_ids[0]), (outer_ids[-1], inner_ids[-1])):
        if a != c:
            faces.append((a, c, c + n, a + n))
    points = np.vstack([np.column_stack((np.full(n, x), section * [side, 1]))
                        for x in (-width / 2, width / 2)])
    return points, [face[::-1] for face in faces] if side < 0 else faces


def contact_coordinates(local, width=JAW_WIDTH_M, height=JAW_HEIGHT_M, inset=JAW_INSET_M):
    """Project target points to the side clearance measured at the jaw tips."""
    footprint = (np.abs(local[:, 0]) <= width / 2) & (np.abs(local[:, 2]) <= height / 2)
    projected = []
    for side in (-1, 1):
        y, z = local[footprint & (side * local[:, 1] >= 0), 1:].T
        inner, _ = jaw_section(side, height, inset)
        projected.append(y - side * (np.interp(z, inner[:, 1], inner[:, 0]) + inset))
    return np.concatenate(projected)


def first_contacts(local, width, height, inset):
    """Estimate which jaw region reaches the undeformed surface first on each side."""
    x, y, z = local.T
    footprint = (np.abs(x) <= width / 2) & (np.abs(z) <= height / 2)
    tip = z >= tip_band_bottom(height)
    contacts = []
    for side in (-1, 1):
        inner, _ = jaw_section(side, height, inset)
        surface_y = np.interp(z, inner[:, 1], inner[:, 0])
        supported = footprint & (side * y >= 0)
        first_gap = {}
        for mode, region in (("tip", tip), ("arc", ~tip)):
            hit = supported & region
            gaps = 2 * (side * y[hit] - surface_y[hit])
            if len(gaps) >= 3:
                gap = float(np.quantile(gaps, .98))
                nearest = abs(gaps - gap).argmin()
                first_gap[mode] = (gap, float(z[hit][nearest]))
        if not first_gap:
            raise ValueError("No supported contact region on one jaw")
        mode = max(first_gap, key=lambda key: first_gap[key][0])
        gap, contact_z = first_gap[mode]
        contacts.append({"mode": mode, "first_gap_m": gap, "contact_z_m": contact_z})
    return contacts


def tip_band_bottom(height):
    return height * (.5 - TIP_BAND_RATIO)


def legacy_inside_open_jaws(local, *, open_gap, arc_scale):
    inner, outer = legacy_section(arc_scale=arc_scale)
    y = np.abs(local[:, 1]) - open_gap / 2
    z = local[:, 2]
    return ((np.abs(local[:, 0]) <= LEGACY_JAW_WIDTH_M / 2) & (np.abs(z) <= LEGACY_JAW_HEIGHT_M / 2)
            & (y >= np.interp(z, inner[:, 1], inner[:, 0]))
            & (y <= np.interp(z, outer[:, 1], outer[:, 0])))


def point_interference(local, *, width=JAW_WIDTH_M, height=JAW_HEIGHT_M,
                       inset=JAW_INSET_M, open_gap=OPEN_GAP_M):
    """Measure occupancy of either open jaw in grasp coordinates."""
    depth = np.full(len(local), -np.inf)
    for side in (-1, 1):
        points = local - [0., side * open_gap / 2, 0.]
        np.maximum(depth, jaw_point_depth(points, side, width, height, inset), out=depth)
    return interference_stats(local, depth)


def jaw_point_depth(points, side, width, height, inset, *, section=None):
    inner, outer = jaw_section(side, height, inset) if section is None else section
    x, y, z = points.T
    inner_y = np.interp(z, inner[:, 1], inner[:, 0])
    outer_y = np.interp(z, outer[:, 1], outer[:, 0])
    return np.minimum.reduce((width / 2 - np.abs(x), z - inner[0, 1], inner[-1, 1] - z,
                              side * y - inner_y, outer_y - side * y))


def interference_stats(local, depth, *, closing=False):
    hit = depth >= 0.
    voxels = len(np.unique(np.floor(local[hit] / POINT_VOXEL_M), axis=0))
    max_depth = float(depth[hit].max()) if hit.any() else 0.
    max_voxels, depth_limit = ((POINT_CLOSE_MAX_VOXELS, POINT_CLOSE_MAX_DEPTH_M) if closing
                               else (POINT_MAX_VOXELS, POINT_MAX_DEPTH_M))
    return hit, dict(points=int(hit.sum()), voxels=voxels, max_depth_m=max_depth,
                     voxel_limit=max_voxels, depth_limit_m=depth_limit,
                     passed=bool(voxels <= max_voxels and max_depth <= depth_limit))


def open_jaw_lines(origin, axes, offset, *, open_gap=OPEN_GAP_M, arc_scale=None):
    """Yield both CAD outlines in the viewing frame, or an archived outline."""
    width = JAW_WIDTH_M if arc_scale is None else LEGACY_JAW_WIDTH_M
    for side in (-1, 1):
        inner, outer = jaw_section(side) if arc_scale is None else legacy_section(arc_scale=arc_scale)

        def transform(x, arc):
            x, y, z = np.broadcast_arrays(x, side * (arc[:, 0] + open_gap / 2), arc[:, 1])
            return np.column_stack((x, y, z)) @ axes.T + origin + offset

        for x in (-width / 2, width / 2):
            yield transform(x, inner)
            yield transform(x, outer)
            for end in (0, -1):
                yield transform(x, np.array([inner[end], outer[end]]))
        for endpoint in (inner[0], outer[0], inner[-1], outer[-1]):
            yield transform([-width / 2, width / 2], endpoint[None, :])
