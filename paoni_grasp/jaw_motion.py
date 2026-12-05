"""Hinge kinematics and contact estimates for the two STL jaws."""

import numpy as np

from .jaw_geometry import interference_stats, jaw_point_depth, jaw_section, tip_band_bottom


SIDES = (-1, 1)
MAX_ANGLE_DEG = 35.
ANGLE_STEP_DEG = .5


def hinge(side, height, inset):
    inner, _ = jaw_section(side, height, inset)
    return np.array([0., side * inner[0, 0], inner[0, 1]])


def rotation(side, angle_deg):
    angle = np.deg2rad(side * angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def hinge_center(side, height, inset, open_gap):
    return hinge(side, height, inset) + [0., side * open_gap / 2, 0.]


def angular_grid(angle, step=ANGLE_STEP_DEG):
    return np.linspace(0., angle, max(1, int(np.ceil(angle / step))) + 1)


def max_angle(side, height, inset, open_gap):
    """Stop before the jaw reaches the grasp midplane, independent of the other jaw."""
    inner, outer = jaw_section(side, height, inset)
    section = np.vstack((inner, outer))
    vertices = np.column_stack((np.zeros(len(section)), side * section[:, 0], section[:, 1]))
    axis = hinge(side, height, inset)
    center = hinge_center(side, height, inset, open_gap)
    for angle in angular_grid(MAX_ANGLE_DEG):
        points = (vertices - axis) @ rotation(side, angle).T + center
        if np.min(side * points[:, 1]) < .001:
            return max(0., angle - ANGLE_STEP_DEG)
    return MAX_ANGLE_DEG


def inward_travel(side, angles, z, height, inset):
    inner, _ = jaw_section(side, height, inset)
    delta_y = np.interp(z, inner[:, 1], inner[:, 0]) - inner[0, 0]
    delta_z = z - inner[0, 1]
    radians = np.deg2rad(angles)
    return delta_y * (1. - np.cos(radians)) + delta_z * np.sin(radians)


def closing_angles(surface, width, height, inset, open_gap, advances, closed_gap=None):
    """Find the first supported contact on each rotating jaw and advance past contact."""
    contacts = []
    limits = np.array([max_angle(side, height, inset, open_gap) for side in SIDES])
    for side, limit in zip(SIDES, limits):
        inner, _ = jaw_section(side, height, inset)
        points = surface[(np.abs(surface[:, 0]) <= width / 2) & (side * surface[:, 1] >= 0.)]
        anchor = hinge_center(side, height, inset, open_gap)
        origin = hinge(side, height, inset)
        target = None
        for angle in angular_grid(limit):
            local = (points - anchor) @ rotation(side, angle) + origin
            z = local[:, 2]
            clearance = np.interp(z, inner[:, 1], inner[:, 0]) - side * local[:, 1]
            footprint = (z >= inner[0, 1]) & (z <= inner[-1, 1])
            tip = z >= tip_band_bottom(height)
            hits = []
            for mode, region in (("tip", tip), ("arc", ~tip)):
                indices = np.flatnonzero(footprint & region)
                if len(indices) >= 3:
                    distances = clearance[indices]
                    first = float(np.quantile(distances, .02))
                    if first <= 0.:
                        hits.append((first, mode, float(z[indices[np.argmin(np.abs(distances - first))]])))
            if hits:
                _, mode, z = min(hits)
                target = dict(mode=mode, first_angle_deg=float(angle), contact_z_m=z)
                break
        if target is None:
            raise ValueError(f"Jaw {side} cannot reach a supported target patch by rotating inward")
        samples = angular_grid(limit)
        travel = inward_travel(side, samples, z, height, inset)
        initial = inward_travel(side, target["first_angle_deg"], z, height, inset)
        # Use the first angle delivering the requested inward movement.
        # Around the hinge, some CAD points can initially move outward.
        advance = travel - initial
        reached = np.flatnonzero((samples >= target["first_angle_deg"]) & (advance >= advances[mode]))
        if len(reached):
            index = reached[0]
            final = (np.interp(advances[mode], advance[index - 1:index + 1], samples[index - 1:index + 1])
                     if index else samples[index])
        else:
            final = samples[np.argmax(np.where(samples >= target["first_angle_deg"], advance, -np.inf))]
        target["closed_angle_deg"] = float(final)
        contacts.append(target)

    angles = np.array([contact["closed_angle_deg"] for contact in contacts])
    if closed_gap is not None:
        # Preserve the diagnostic override in terms of the equivalent
        # closing distance measured at the free upper ends.
        def gap(angles):
            return open_gap - sum(inward_travel(side, angle, height / 2, height, inset)
                                  for side, angle in zip(SIDES, angles))

        if not gap(limits) <= closed_gap < open_gap:
            raise ValueError("Requested closing gap exceeds the hinge travel")
        low, high = -MAX_ANGLE_DEG, MAX_ANGLE_DEG
        for _ in range(35):
            middle = (low + high) / 2
            if gap(np.clip(angles + middle, 0., limits)) > closed_gap:
                low = middle
            else:
                high = middle
        angles = np.clip(angles + (low + high) / 2, 0., limits)

    if not np.any(angles > 0.):
        raise ValueError("The jaws have no supported closing rotation")
    for side, angle, contact in zip(SIDES, angles, contacts):
        z = contact["contact_z_m"]
        travel = inward_travel(side, angle, z, height, inset)
        initial = inward_travel(side, contact["first_angle_deg"], z, height, inset)
        contact.update(closed_angle_deg=float(angle), nominal_advance_m=max(0., float(travel - initial)))
    return angles, contacts


def closing_interference(local, angles, width, height, inset, open_gap):
    """Test the cloud against the rotating jaws throughout their closure."""
    depth = np.full(len(local), -np.inf)
    for side, final in zip(SIDES, angles):
        axis = hinge(side, height, inset)
        anchor = hinge_center(side, height, inset, open_gap)
        section = jaw_section(side, height, inset)
        for angle in angular_grid(final):
            points = (local - anchor) @ rotation(side, angle) + axis
            np.maximum(depth, jaw_point_depth(points, side, width, height, inset, section=section), out=depth)
    return interference_stats(local, depth, closing=True)
