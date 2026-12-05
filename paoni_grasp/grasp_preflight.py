"""Point-cloud geometry and collision checks before an Isaac grasp trial."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from .guard_policy import GUARD_MODES, cloud_allowed
from scipy.spatial.transform import Rotation

from .jaw_geometry import (JAW_HEIGHT_M, JAW_INSET_M, JAW_WIDTH_M, OPEN_CLEARANCE_M,
                          contact_coordinates, first_contacts, jaw_clearance, point_interference)
from .jaw_motion import SIDES, closing_angles, closing_interference, inward_travel
from .jaw_path import (NEIGHBOR_PATH_MARGIN_M, STATIC_PATH_MARGIN_M, box as path_box,
                      check_path, cylinder as path_cylinder, observed_neighbor)
from .pose_geometry import DEFAULT_APPROACH_MM, action_args, apply_action, check_alignment, grasp_frame, grasp_overlap


class InvalidGraspPose(ValueError):
    """The candidate cannot be reached within this jaw's geometry."""


class GuardRejection(ValueError):
    def __init__(self, status, collision):
        super().__init__(status)
        self.status = status
        self.collision = collision


@lru_cache(maxsize=4)
def read_cloud(path, revision):
    """Cache measured points until the preprocessing artifact changes."""
    with np.load(path) as scene:
        return tuple(scene[name] for name in ("xyz_base_m", "semantic", "instance"))


@lru_cache(maxsize=4)
def read_aligned_frame(report_path, report_revision, scene_path, scene_revision):
    report = json.loads(report_path.read_text())
    cloud = read_cloud(scene_path, scene_revision)
    check_alignment(report, cloud)
    return report, cloud


@lru_cache(maxsize=128)
def observed_proxy(scene_path, revision, instance, origin, margin):
    xyz, labels, ids = read_cloud(scene_path, revision)
    points = xyz[(labels == 1) & (ids == instance)] - origin
    return observed_neighbor(f"Neighbor{instance}", points, margin)


def scene_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--instance', type=int, default=10)
    parser.add_argument('--dx-mm', type=float, default=0)
    parser.add_argument('--dy-mm', type=float, default=0)
    parser.add_argument('--preserve-candidate-pose', action='store_true',
                        help='Keep the requested lateral position instead of recentering on the target')
    parser.add_argument('--yaw-deg', type=float, default=0)
    parser.add_argument('--dz-mm', type=float, default=0, help='Shift up along the world Z axis')
    parser.add_argument('--approach-mm', type=float, default=DEFAULT_APPROACH_MM,
                        help='Travel from pregrasp to the chosen closing pose')
    parser.add_argument('--approach-axis', choices=('vertical', 'tool'), default='vertical')
    parser.add_argument('--lift-mm', type=float, default=120.,
                        help='Vertical retraction distance after both jaws reach their endpoint')
    parser.add_argument('--lift-hold-steps', type=int, default=60,
                        help='Physics steps at the final lifted pose before evaluating retention')
    parser.add_argument('--roll-deg', type=float, default=0, help='Tilt about the local X axis')
    parser.add_argument('--pitch-deg', type=float, default=0, help='Tilt about the local Y axis')
    parser.add_argument('--youngs-modulus', type=float, default=1e5)
    parser.add_argument('--poissons-ratio', type=float, default=.45)
    parser.add_argument('--density', type=float, default=700.)
    parser.add_argument('--friction', type=float, default=.8)
    parser.add_argument('--finger-friction', type=float, default=1.2)
    parser.add_argument('--jaw-width-mm', type=float, default=1000 * JAW_WIDTH_M)
    parser.add_argument('--jaw-height-mm', type=float, default=1000 * JAW_HEIGHT_M)
    parser.add_argument('--jaw-inset-mm', type=float, default=1000 * JAW_INSET_M)
    parser.add_argument('--tip-penetration-mm', type=float, default=20.)
    parser.add_argument('--arc-compression-mm', type=float, default=5.,
                        help='Nominal per-side advance after an inner arc contacts the target')
    parser.add_argument('--embedded-edges', action='store_true', help='Approximate edge interlock by anchoring nearby mud nodes')
    parser.add_argument('--anchor-radius-mm', type=float, default=15)
    parser.add_argument('--min-anchor-nodes', type=int, default=2)
    parser.add_argument('--min-bite-mm', type=float, default=2.)
    parser.add_argument('--pullout-slip-mm', type=float, default=25.)
    parser.add_argument('--tip-pullout-kgf', type=float, default=7.)
    parser.add_argument('--arc-clamp-kgf', type=float, default=5.)
    parser.add_argument('--load-rating-scope', choices=('gripper', 'jaw'), default='gripper',
                        help='Interpret pullout and normal-force measurements as a gripper or individual jaw rating')
    parser.add_argument('--pair-load-cap-n', type=float,
                        help='Maximum combined holding load supported by the two jaws')
    parser.add_argument('--arc-effective-friction', type=float,
                        help='Equivalent arc traction/normal ratio, including grip from roughness and deformation')
    parser.add_argument('--tip-lag-limit-mm', type=float,
                        help='Override only the tip-lag release limit for diagnostic comparison')
    parser.add_argument('--embedding-drive', choices=('pinned', 'compliant'), default='compliant',
                        help='Use pinned only for comparison with the previous proxy')
    parser.add_argument('--close-dwell-steps', type=int, default=12,
                        help='Hold the final jaw gap before engaging the embedding proxy')
    parser.add_argument('--omit-neighbors', action='store_true', help='Isolate the target for diagnostics')
    parser.add_argument('--removed-instance', type=int, action='append', default=[],
                        help='Remove a specific previously lifted neighbor in an offline sequence')
    parser.add_argument('--omit-walls', action='store_true',
                        help='Remove bin side walls for diagnostics, keeping the floor and support')
    parser.add_argument('--shape', choices=('cylinder', 'elliptic-cylinder', 'cuboid'), default='cylinder')
    parser.add_argument('--radius-mm', type=float, help='Target mud cylinder radius in mm; defaults to point-cloud transverse envelope')
    parser.add_argument('--length-mm', type=float, help='Target mud cylinder length in mm; defaults to point-cloud long axis')
    parser.add_argument('--closed-gap', type=float, help='Override the equivalent closed gap calculated from tip travel (meters)')
    parser.add_argument('--max-overlap-mm', type=float, default=40, help='Limit nominal two-jaw contact advance')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--trace', type=Path, help='Write sampled Isaac Sim nodal and finger trajectories to JSON')
    parser.add_argument('--save-usd', type=Path)
    parser.add_argument('--scene-only', action='store_true')
    parser.add_argument('--require-detected-bin', action='store_true',
                        help='Require the frame to have a bin fitted from its own point cloud')
    parser.add_argument('--guard-jaw-path', action='store_true',
                        help='Check for modeled collisions and execute the open-jaw approach before closure')
    parser.add_argument("--open-mm", type=float, default=OPEN_CLEARANCE_M * 1000,
                        help="Minimum clearance between the open jaws")
    parser.add_argument("--static-margin-mm", type=float, default=STATIC_PATH_MARGIN_M * 1000)
    parser.add_argument("--neighbor-margin-mm", type=float, default=NEIGHBOR_PATH_MARGIN_M * 1000)
    parser.add_argument("--neighbor-proxy", choices=("cylinder", "observed"), default="cylinder",
                        help="Use fitted cylinders or a convex envelope of visible neighbor points")
    parser.add_argument("--deduplicate-bin-cloud", action="store_true",
                        help="Check points near fitted bin surfaces through their rigid collision bodies")
    parser.add_argument("--support-scale", type=float, default=1.,
                        help="Scale the fitted support proxy in X and Y")
    parser.add_argument("--jaw-collider", choices=("stl", "stable"), default="stl")
    parser.add_argument('--guard-mode', choices=GUARD_MODES, default='strict',
                        help='Offline treatment of predicted interference on the guarded path')
    parser.add_argument('--batch-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--interactive', action='store_true', help='Keep the Isaac Sim window open for inspection')
    parser.add_argument('--hold-seconds', type=float, default=0)
    parser.add_argument('--start-delay', type=float, default=0, help='GUI seconds to inspect the scene before the grasp starts')
    parser.add_argument('--step-delay', type=float, default=0, help='Wall-clock delay after each physics step for live viewing')
    return parser


def fit(points):
    center = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points-center, full_matrices=False)
    axes = vt.T
    if np.linalg.det(axes) < 0:
        axes[:,2] *= -1
    q = (points-center) @ axes
    low, high = q.min(axis=0),q.max(axis=0)
    return center + axes @ ((low+high)/2), axes, np.maximum(high-low,.025)


def modeled_bin_surface(points, workspace):
    """Identify returns covered by an existing side wall or floor collider."""
    rotation = Rotation.from_euler("z", workspace["box_rotation_angle"], degrees=True)
    x, y, z = rotation.inv().apply(points - workspace["center_box_bottom"]).T
    bx, by, tx, ty, height = workspace["box_size"]
    half_x, half_y = (bx + tx) / 4, (by + ty) / 4
    tolerance = .012
    within_height = (z >= -tolerance) & (z <= height + tolerance)
    x_surface = np.abs(x - half_x) <= tolerance
    if workspace.get("open_side") != "x_minus":
        x_surface |= np.abs(x + half_x) <= tolerance
    x_surface &= np.abs(y) <= by / 2
    y_surface = (np.abs(np.abs(y) - half_y) <= tolerance) & (np.abs(x) <= bx / 2)
    floor = (np.abs(z) <= tolerance) & (np.abs(x) <= bx / 2) & (np.abs(y) <= by / 2)
    return floor | (within_height & (x_surface | y_surface))


def plan_scene(args, *, verbose=False):
    if args.guard_jaw_path and (args.omit_walls or args.omit_neighbors):
        raise ValueError("Jaw path checks require the walls and neighboring mud blocks")
    if verbose:
        print('Loading segmented frame and constructing scene...', flush=True)
    report_file = args.folder / "mud_poses.json"
    scene_file = args.folder / "scene.npz"
    scene_revision = scene_file.stat().st_mtime_ns
    report, (xyz, cls, ids) = read_aligned_frame(report_file, report_file.stat().st_mtime_ns,
                                                scene_file, scene_revision)
    source = (report.get("workspace") or {}).get("source")
    if source == "unresolved" or (args.require_detected_bin and source != "point_cloud"):
        raise ValueError("Run per-frame bin detection before building this Isaac scene")
    selected=next(r for r in report['instances'] if r['instance']==args.instance)
    if 'corners_m' not in selected:
        raise ValueError('Generate per-instance poses first')
    removed = set(args.removed_instance)
    if args.instance in removed or not removed.issubset(set(ids[cls == 1])):
        raise ValueError("Removed instances must be existing neighbors of the selected target")
    if removed:
        keep = ~((cls == 1) & np.isin(ids, list(removed)))
        xyz, cls, ids = xyz[keep], cls[keep], ids[keep]
    alignment = selected.get('alignment', {})
    if alignment.get('status') != 'ok':
        raise ValueError(f"Instance {args.instance} cannot be simulated with this calibration: "
                         f"{alignment.get('status', 'missing pose alignment')}")
    points=xyz[(cls==1)&(ids==args.instance)]
    center,body_axes,size=fit(points)
    radius=float(args.radius_mm/1000 if args.radius_mm is not None else max(size[1:])/2)
    length=float(args.length_mm/1000 if args.length_mm is not None else size[0])
    radial_radii = np.asarray(size[1:]) / 2 if args.shape == "elliptic-cylinder" and args.radius_mm is None else np.repeat(radius, 2)
    if radius<=0 or length<=0:
        raise ValueError('Cylinder radius and length must be positive')
    if args.youngs_modulus<=0 or args.density<=0 or not (0<=args.poissons_ratio<.5) or args.friction<0 or args.finger_friction<0:
        raise ValueError('Require E>0, density>0, 0<=Poisson ratio<0.5, and friction>=0')
    target_low=float(points[:,2].min())
    pose,grasp_axes,finger_offset=grasp_frame(selected['corners_m'])
    action = (args.dx_mm, args.dy_mm, args.yaw_deg, args.dz_mm, args.approach_mm, args.roll_deg, args.pitch_deg)
    if not np.isfinite(action).all() or args.approach_mm < 0:
        raise InvalidGraspPose("Expected a finite pose and nonnegative approach travel")
    if not np.isfinite(args.lift_mm) or args.lift_mm <= 0:
        raise InvalidGraspPose("Expected a positive, finite retraction distance")
    if args.lift_hold_steps < 1:
        raise ValueError("The lift test requires a positive hold duration")
    if args.pair_load_cap_n is not None and (not np.isfinite(args.pair_load_cap_n) or args.pair_load_cap_n <= 0):
        raise ValueError("The paired holding limit must be positive and finite")
    lift_m = args.lift_mm / 1000
    grasp_axes, shift, world_rotation = apply_action(grasp_axes, action)
    # The exported jaw's +Z points from its hinge toward the tip.
    approach_direction = -grasp_axes[:, 2] if args.approach_axis == "tool" else np.array([0., 0., 1.])
    if approach_direction[2] <= 0:
        raise InvalidGraspPose("The pregrasp direction must point upward from the grasp pose")
    candidate_corners = (np.asarray(selected['corners_m']) - pose) @ world_rotation.T + pose + shift
    if grasp_overlap(points, candidate_corners) < 10:
        raise InvalidGraspPose("Candidate grasp envelope misses the measured target cloud")
    jaw_width, jaw_height, jaw_inset = (args.jaw_width_mm/1000, args.jaw_height_mm/1000, args.jaw_inset_mm/1000)
    if not all(np.isfinite(value) and value > 0 for value in (jaw_width, jaw_height, jaw_inset)):
        raise ValueError("STL jaw dimensions must be finite and positive")
    axial_alignment=abs(float(np.dot(body_axes[:,0],grasp_axes[:,1])))
    if args.shape == "cylinder":
        projected_width = length * axial_alignment + 2 * radius * np.sqrt(1 - axial_alignment**2)
    elif args.shape == "elliptic-cylinder":
        projected_width = length * axial_alignment + 2 * np.linalg.norm(radial_radii * (body_axes[:, 1:].T @ grasp_axes[:, 1]))
    else:
        projected_width = float(np.sum(size * np.abs(body_axes.T @ grasp_axes[:, 1])))
    pose=pose+shift
    workspace = report["workspace"]
    fitted_bin = workspace.get("source") == "point_cloud"
    origin = np.array(workspace["center_box_bottom"])
    if not fitted_bin:
        origin[2] = target_low - .005
    center,pose=center-origin,pose-origin
    if args.shape=='cylinder':
        vertical_alignment=abs(float(body_axes[2,0]))
        half_height=.5*length*vertical_alignment+radius*np.sqrt(1-vertical_alignment**2)
    elif args.shape == "elliptic-cylinder":
        half_height = .5 * length * abs(body_axes[2, 0]) + np.linalg.norm(radial_radii * body_axes[2, 1:])
    else:
        half_height=.5*float(np.sum(size*np.abs(body_axes[2,:])))
    support_top=float(target_low-origin[2]-.012+.01)
    floor_top=0.0
    initial_bottom=float(center[2]-half_height)
    alignment_shift=max(0.0,max(floor_top,support_top)+.003-initial_bottom)
    center[2]+=alignment_shift
    pose[2]+=alignment_shift
    finger_offset=world_rotation @ finger_offset
    contact_center_shift=0.0
    contact_width=projected_width
    if args.shape != "cuboid":
        axial=np.linspace(-length/2,length/2,81)[:,None,None]
        angle=np.linspace(0,2*np.pi,180,endpoint=False)[None,:,None]
        surface=(center+axial*body_axes[:,0]
                 +radial_radii[0]*np.cos(angle)*body_axes[:,1]
                 +radial_radii[1]*np.sin(angle)*body_axes[:,2])
        local=(surface-(pose+finger_offset)).reshape(-1,3)@grasp_axes
        contact_y = contact_coordinates(local, jaw_width, jaw_height, jaw_inset)
        if len(contact_y)<10:
            raise InvalidGraspPose('Finger patch misses the mud cylinder; adjust grasp pose')
        contact_width=float(np.ptp(contact_y))
    else:
        surface = points - origin + np.array([0., 0., alignment_shift])
    local_surface = (surface.reshape(-1,3) - (pose + finger_offset)) @ grasp_axes
    if not args.preserve_candidate_pose:
        try:
            estimates = first_contacts(local_surface, jaw_width, jaw_height, jaw_inset)
        except ValueError as exc:
            raise InvalidGraspPose(str(exc)) from exc
        contact_center_shift = (estimates[1]["first_gap_m"] - estimates[0]["first_gap_m"]) / 4
        pose += grasp_axes[:, 1] * contact_center_shift
        local_surface[:, 1] -= contact_center_shift
    edge_inset = jaw_inset
    if not all(np.isfinite(value) and value >= 0
               for value in (args.tip_penetration_mm, args.arc_compression_mm)):
        raise ValueError("Tip penetration and arc compression must be finite and nonnegative")
    if args.embedded_edges and (args.anchor_radius_mm <= 0 or args.min_anchor_nodes < 1):
        raise ValueError("Embedded edges require a positive anchor radius and node count")
    tip_lag_limit_mm = args.tip_lag_limit_mm
    arc_effective_friction = args.friction if args.arc_effective_friction is None else args.arc_effective_friction
    if not np.isfinite(arc_effective_friction) or arc_effective_friction < 0:
        raise ValueError("Arc effective friction must be finite and nonnegative")
    if args.embedded_edges and not (np.isfinite(args.min_bite_mm) and args.min_bite_mm >= 0
                                    and np.isfinite(args.pullout_slip_mm) and args.pullout_slip_mm > 0
                                    and (tip_lag_limit_mm is None
                                         or np.isfinite(tip_lag_limit_mm) and tip_lag_limit_mm > 0)
                                    and all(np.isfinite(value) and value > 0
                                            for value in (args.tip_pullout_kgf, args.arc_clamp_kgf))
                                    and args.close_dwell_steps >= 0):
        raise ValueError("Embedding requires a nonnegative bite depth and a positive pullout slip")
    advances = {"tip": args.tip_penetration_mm/1000, "arc": args.arc_compression_mm/1000}
    if (not np.isfinite([args.open_mm, args.static_margin_mm, args.neighbor_margin_mm, args.support_scale]).all()
            or min(args.open_mm, args.support_scale) <= 0
            or min(args.static_margin_mm, args.neighbor_margin_mm) < 0):
        raise InvalidGraspPose("Invalid opening or obstacle settings")
    open_gap = args.open_mm / 1000 - jaw_clearance(0., jaw_height, jaw_inset)
    try:
        angles, contacts = closing_angles(local_surface, jaw_width, jaw_height, jaw_inset, open_gap,
                                          advances, args.closed_gap)
    except ValueError as exc:
        raise InvalidGraspPose(str(exc)) from exc
    tip_travels = np.array([inward_travel(side, angle, jaw_height / 2, jaw_height, jaw_inset)
                            for side, angle in zip(SIDES, angles)])
    closed_distances = open_gap / 2 - tip_travels
    closed_gap = float(closed_distances.sum())
    geometric_compression = sum(contact["nominal_advance_m"] for contact in contacts)
    if verbose:
        print(f"Predicted initial jaw contact: {contacts}; closed_gap_m={closed_gap:.4f}", flush=True)
    if args.shape != "cuboid" and geometric_compression > args.max_overlap_mm / 1000 + 1e-6:
        raise InvalidGraspPose(f'Predicted {geometric_compression*1000:.1f} mm contact-patch overlap exceeds '
                               f'{args.max_overlap_mm:.1f} mm; increase --closed-gap or --max-overlap-mm')
    cloud_check = None
    guard_violations = []
    bin_cloud_duplicates = 0
    if args.guard_jaw_path:
        grip_center_in_base = pose + finger_offset + origin
        nearby = np.max(np.abs(xyz - grip_center_in_base), axis=1) < .30
        obstacle_mask = nearby & ~((cls == 1) & (ids == args.instance))
        if fitted_bin and args.deduplicate_bin_cloud:
            background = np.flatnonzero(obstacle_mask & (((cls == 0) & (ids == 0)) | (cls == 2)))
            duplicates = background[modeled_bin_surface(xyz[background], workspace)]
            obstacle_mask[duplicates] = False
            bin_cloud_duplicates = len(duplicates)
        local_obstacles = (xyz[obstacle_mask] - grip_center_in_base) @ grasp_axes
        open_hit, open_stats = point_interference(local_obstacles, width=jaw_width,
                                                 height=jaw_height, inset=jaw_inset, open_gap=open_gap)
        close_hit, close_stats = closing_interference(local_obstacles, angles, jaw_width, jaw_height, jaw_inset, open_gap)
        cloud_check = {"open": open_stats, "close": close_stats}
        for phase, hits in (("open", open_hit), ("close", close_hit)):
            stats = cloud_check[phase]
            if not stats["passed"]:
                sources = np.column_stack((cls[obstacle_mask][hits], ids[obstacle_mask][hits]))
                groups, counts = np.unique(sources, axis=0, return_counts=True)
                ranked = np.argsort(-counts, kind="stable")
                obstacles = [
                    dict(semantic=int(groups[i, 0]), instance=int(groups[i, 1]), points=int(counts[i]))
                    for i in ranked
                ]
                collision = dict(phase=phase, obstacle="PointCloud", sources=obstacles, **stats)
                if not cloud_allowed(stats, args.guard_mode):
                    raise GuardRejection("blocked_cloud_path", collision)
                guard_violations.append(collision)
        if verbose:
            print(f"JAW_CLOUD_CLEAR {json.dumps(cloud_check)}", flush=True)
    bin_length, bin_width, top_length, top_width, height = workspace["box_size"]
    bin_rotation = Rotation.from_euler("z", workspace["box_rotation_angle"] if fitted_bin else 0.,
                                      degrees=True)
    bin_orientation = tuple(float(x) for x in bin_rotation.as_quat()[[3, 0, 1, 2]])
    support_center=np.array([center[0],center[1],target_low-origin[2]-.012])
    floor_position = np.array([0., 0., -.025])
    floor_size = [bin_length, bin_width, .05]
    support_size = [.29 * args.support_scale, .25 * args.support_scale, .02]
    approach_m = args.approach_mm / 1000 if args.guard_jaw_path or args.scene_only else 0.
    path_margin_m = args.static_margin_mm / 1000
    obstacles = []
    if args.guard_jaw_path:
        obstacles.extend((path_box("BinFloor", floor_position, floor_size, bin_rotation.as_matrix(), path_margin_m),
                          path_box("LocalSupport", support_center, support_size, np.eye(3), path_margin_m)))
    wall_height = height if fitted_bin else .28
    x_half = (bin_length + top_length) / 4
    y_half = (bin_width + top_width) / 4
    walls = [
        ('WallXPlus',[x_half+.01,0,wall_height/2],[.02,bin_width,wall_height]),
        ('WallYPlus',[0,y_half+.01,wall_height/2],[bin_length,.02,wall_height]),
        ('WallYMinus',[0,-y_half-.01,wall_height/2],[bin_length,.02,wall_height]),
    ]
    if workspace.get("open_side") != "x_minus":
        walls.append(('WallXMinus',[-x_half-.01,0,wall_height/2],[.02,bin_width,wall_height]))
    scene_walls = [(name, bin_rotation.apply(position), size_wall)
                   for name, position, size_wall in ([] if args.omit_walls else walls)]
    if args.guard_jaw_path:
        obstacles.extend(path_box(name, position, size_wall, bin_rotation.as_matrix(), path_margin_m)
                         for name, position, size_wall in scene_walls)
    neighbors=[]
    scene_neighbors=[]
    scene_observed_neighbors = []
    for other in ([] if args.omit_neighbors else np.unique(ids[cls==1])):
        if other==args.instance:
            continue
        other_points=xyz[(cls==1)&(ids==other)]
        if len(other_points)<100:
            continue
        other_center,other_axes,other_size=fit(other_points)
        if np.linalg.norm(other_center[:2]-(center+origin)[:2])>.45:
            continue
        name = f"Neighbor{int(other)}"
        neighbors.append(int(other))
        if args.neighbor_proxy == "observed":
            obstacle, vertices, faces = observed_proxy(scene_file, scene_revision, int(other),
                                                       tuple(origin), args.neighbor_margin_mm / 1000)
            scene_observed_neighbors.append((name, vertices, faces))
            if args.guard_jaw_path:
                obstacles.append(obstacle)
        else:
            scene_neighbors.append((name, other_center - origin, other_axes, other_size))
        if args.guard_jaw_path and args.neighbor_proxy == "cylinder":
            obstacles.append(path_cylinder(name, other_center - origin, other_axes,
                                           other_size[0], max(other_size[1:]) / 2, args.neighbor_margin_mm / 1000))
    if args.guard_jaw_path:
        collision = check_path(pose + finger_offset, grasp_axes, angles, jaw_width, jaw_height,
                               edge_inset, approach_m, lift_m, obstacles, open_gap=open_gap,
                               stable=args.jaw_collider == "stable", approach_direction=approach_direction)
        if collision:
            witness = collision.get("witness_scene_m")
            if witness is not None:
                collision["witness_base_m"] = (origin + witness).tolist()
            if args.guard_mode != "exploratory":
                raise GuardRejection("blocked_path", collision)
            guard_violations.append(collision)
        if verbose:
            if guard_violations:
                print(f"JAW_GUARD_VIOLATIONS {json.dumps(guard_violations)}", flush=True)
            else:
                print("JAW_PATH_CLEAR", flush=True)
    return SimpleNamespace(
        guard_violations=guard_violations,
        alignment_shift=alignment_shift, angles=angles, approach_m=approach_m,
        approach_direction=approach_direction,
        arc_effective_friction=arc_effective_friction, bin_orientation=bin_orientation, body_axes=body_axes,
        center=center, closed_distances=closed_distances, closed_gap=closed_gap,
        bin_cloud_duplicates=bin_cloud_duplicates,
        cloud_check=cloud_check, contact_center_shift=contact_center_shift, contact_width=contact_width,
        contacts=contacts, edge_inset=edge_inset, finger_offset=finger_offset,
        floor_position=floor_position, floor_size=floor_size, floor_top=floor_top,
        geometric_compression=geometric_compression, grasp_axes=grasp_axes, initial_bottom=initial_bottom,
        jaw_height=jaw_height, jaw_inset=jaw_inset, jaw_width=jaw_width,
        length=length, neighbors=neighbors, open_gap=open_gap,
        lift_m=lift_m,
        path_margin_m=path_margin_m, pose=pose, projected_width=projected_width,
        radius=radius, radial_radii=radial_radii, scene_neighbors=scene_neighbors, scene_walls=scene_walls,
        scene_observed_neighbors=scene_observed_neighbors,
        size=size, support_center=support_center, support_size=support_size,
        support_top=support_top, tip_lag_limit_mm=tip_lag_limit_mm,
    )



@lru_cache(maxsize=1)
def evaluation_parser():
    return scene_parser()


def preflight(folder, instance, action, guard_mode="strict", options=()):
    """Return an analytic guard rejection, or allow the full simulator to run."""
    args = evaluation_parser().parse_args([str(folder), "--instance", str(instance), *action_args(action),
        "--guard-mode", guard_mode, *options,
        "--require-detected-bin", "--preserve-candidate-pose", "--guard-jaw-path", "--embedded-edges"])
    try:
        plan_scene(args)
    except GuardRejection as exc:
        return exc.status, exc.collision
    except InvalidGraspPose:
        return "blocked_geometry", None
    return None
