"""Isaac Lab deformable mud grasp trial from an offline segmented frame."""
from contextlib import redirect_stderr, redirect_stdout
import gc
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher
from .grasp_preflight import GuardRejection, InvalidGraspPose, plan_scene, scene_parser
from .jaw_geometry import (CONTACT_MODEL, CRESCENT_PROFILE, EMBEDDING_MODEL, extrude_polygon,
                          jaw_cells, jaw_clearance, jaw_mesh, jaw_section, tip_band_bottom)
from .jaw_motion import SIDES, hinge, hinge_center, rotation

parser = scene_parser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
print('Isaac Sim application launched; building mud scene...',flush=True)

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull, cKDTree
import isaaclab.sim as sim_utils
import isaacsim.core.utils.prims as prim_utils
from omni.physx import get_physx_interface
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, Vt
from isaaclab.assets import DeformableObject, DeformableObjectCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass


def shape_motion(reference, positions):
    """Separate rigid tilt from deformation for corresponding simulation nodes."""
    reference_centered = reference - reference.mean(axis=0)
    current_centered = positions - positions.mean(axis=0)
    left, _, right = np.linalg.svd(reference_centered.T @ current_centered)
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    rotation = left @ right
    residual = reference_centered @ rotation - current_centered
    return dict(tilt_deg=float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1., 1.)))),
                shape_rms_m=float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))))


def spawn_static(name, center, size, color, orientation=None):
    cfg=sim_utils.CuboidCfg(size=tuple(float(v) for v in size),
                            collision_props=sim_utils.CollisionPropertiesCfg(),
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
    cfg.func('/World/'+name,cfg,translation=tuple(float(v) for v in center),orientation=orientation)


def spawn_neighbor(name, center, axes, size):
    cfg=sim_utils.CylinderCfg(
        radius=float(max(size[1:])/2),height=float(size[0]),axis='X',
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.32,.48,.54)))
    quat=Rotation.from_matrix(axes).as_quat()[[3,0,1,2]]
    cfg.func('/World/'+name,cfg,translation=tuple(float(v) for v in center),
             orientation=tuple(float(v) for v in quat))


def spawn_observed_neighbor(name, vertices, faces):
    path = f"/World/{name}"
    mesh = prim_utils.create_prim(path, "Mesh", attributes={
        "points": vertices,
        "faceVertexCounts": [3] * len(faces),
        "faceVertexIndices": faces.ravel().tolist(),
        "subdivisionScheme": "none",
        "primvars:displayColor": [(0.32, 0.48, 0.54)],
    })
    UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexHull")
    sim_utils.define_collision_properties(path, sim_utils.CollisionPropertiesCfg(contact_offset=.0015))


def spawn_jaw(path, position, quat, side, width, height, inset, material_path, closed_gap,
                   closed_distance, overlap, open_gap, angle, approach, *, stable=False):
    root = prim_utils.create_prim(path, "Xform", translation=position, orientation=quat)

    pivot = hinge(side, height, inset)

    def create_mesh(mesh_path, vertices, faces):
        return prim_utils.create_prim(mesh_path, "Mesh", attributes={
            "points": vertices - pivot,
            "faceVertexCounts": [len(face) for face in faces],
            "faceVertexIndices": [int(index) for face in faces for index in face],
            "subdivisionScheme": "none",
            "primvars:displayColor": [(0.82, 0.79, 0.69)],
        })

    create_mesh(path + "/Crescent", *jaw_mesh(side, width, height, inset))
    # Each strip is convex, so the combined collider retains the concave face.
    for index, section in enumerate(jaw_cells(side, height, inset, stable=stable)):
        mesh_path = f"{path}/Collision{index:02d}"
        mesh = create_mesh(mesh_path, *extrude_polygon(section, side, width))
        UsdGeom.Imageable(mesh).MakeInvisible()
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexHull")
        sim_utils.define_collision_properties(mesh_path, sim_utils.CollisionPropertiesCfg(contact_offset=.0015))
        sim_utils.bind_physics_material(mesh_path, material_path)
    sim_utils.define_rigid_body_properties(path, sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True))
    root.CreateAttribute("paoni:closedGapM", Sdf.ValueTypeNames.Double).Set(closed_gap)
    root.CreateAttribute("paoni:closedDistanceM", Sdf.ValueTypeNames.Double).Set(closed_distance)
    root.CreateAttribute("paoni:edgeInsetM", Sdf.ValueTypeNames.Double).Set(inset)
    root.CreateAttribute("paoni:edgeOverlapM", Sdf.ValueTypeNames.Double).Set(overlap)
    root.CreateAttribute("paoni:openGapM", Sdf.ValueTypeNames.Double).Set(open_gap)
    root.CreateAttribute("paoni:closedAngleDeg", Sdf.ValueTypeNames.Double).Set(float(angle))
    root.CreateAttribute("paoni:hingeCloseSign", Sdf.ValueTypeNames.Int).Set(side)
    root.CreateAttribute("paoni:approachM", Sdf.ValueTypeNames.Double).Set(approach)
    root.CreateAttribute("paoni:jawProfile", Sdf.ValueTypeNames.String).Set(CRESCENT_PROFILE)


def main(prepare_stage=None):
    plan = plan_scene(args, verbose=True)
    alignment_shift, angles, approach_m = plan.alignment_shift, plan.angles, plan.approach_m
    arc_effective_friction, bin_orientation, body_axes = plan.arc_effective_friction, plan.bin_orientation, plan.body_axes
    center, closed_distances, closed_gap = plan.center, plan.closed_distances, plan.closed_gap
    cloud_check, contact_center_shift, contact_width = plan.cloud_check, plan.contact_center_shift, plan.contact_width
    contacts, edge_inset, finger_offset = plan.contacts, plan.edge_inset, plan.finger_offset
    floor_position, floor_size, floor_top = plan.floor_position, plan.floor_size, plan.floor_top
    geometric_compression, grasp_axes, initial_bottom = plan.geometric_compression, plan.grasp_axes, plan.initial_bottom
    jaw_height, jaw_inset, jaw_width = plan.jaw_height, plan.jaw_inset, plan.jaw_width
    length, neighbors, open_gap = plan.length, plan.neighbors, plan.open_gap
    path_margin_m, pose, projected_width = plan.path_margin_m, plan.pose, plan.projected_width
    radius, scene_neighbors, scene_walls = plan.radius, plan.scene_neighbors, plan.scene_walls
    size, support_center, support_size = plan.size, plan.support_center, plan.support_size
    support_top, tip_lag_limit_mm = plan.support_top, plan.tip_lag_limit_mm
    if prepare_stage is not None:
        prepare_stage()
    # A single target and the nearby bin bodies require fewer contact and
    # broad-phase slots than the default for thousands of environments.
    physx_cfg = sim_utils.PhysxCfg(gpu_max_rigid_contact_count=2**18,
                                  gpu_max_rigid_patch_count=2**15,
                                  gpu_found_lost_pairs_capacity=2**16,
                                  gpu_found_lost_aggregate_pairs_capacity=2**18,
                                  gpu_total_aggregate_pairs_capacity=2**16)
    sim = SimulationContext(sim_utils.SimulationCfg(dt=1/120, device=args.device, use_fabric=False,
                                                     physx=physx_cfg))
    sim.set_camera_view(eye=[.6,-.7,.5],target=[0,0,.09])
    sim_utils.DomeLightCfg(intensity=1800).func('/World/Light',sim_utils.DomeLightCfg(intensity=1800))
    spawn_static('BinFloor',floor_position,floor_size,(.32,.36,.4),bin_orientation)
    spawn_static('LocalSupport',support_center,support_size,(.37,.41,.43))
    for name, position, size_wall in scene_walls:
        spawn_static(name, position, size_wall, (.47,.48,.50), bin_orientation)
    for neighbor in scene_neighbors:
        spawn_neighbor(*neighbor)
    for neighbor in plan.scene_observed_neighbors:
        spawn_observed_neighbor(*neighbor)
    mud_mesh = (sim_utils.MeshCuboidCfg(size=tuple(float(v) for v in size)) if args.shape == "cuboid"
                else sim_utils.MeshCylinderCfg(radius=radius, height=length, axis="X"))
    mud_mesh.deformable_props=sim_utils.DeformableBodyPropertiesCfg(rest_offset=0,contact_offset=.002)
    mud_mesh.physics_material=sim_utils.DeformableBodyMaterialCfg(
        density=args.density,dynamic_friction=args.friction,
        youngs_modulus=args.youngs_modulus,poissons_ratio=args.poissons_ratio)
    mud_mesh.visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.10,.67,.59))
    mud_cfg=DeformableObjectCfg(
        prim_path='/World/Mud',
        spawn=mud_mesh,
        init_state=DeformableObjectCfg.InitialStateCfg(
            pos=tuple(float(v) for v in center),
            rot=tuple(float(v) for v in Rotation.from_matrix(body_axes).as_quat()[[3,0,1,2]])))
    mud=DeformableObject(mud_cfg)
    if args.shape == "elliptic-cylinder":
        mesh = UsdGeom.Mesh(prim_utils.get_prim_at_path("/World/Mud/geometry/mesh"))
        points = mesh.GetPointsAttr()
        vertices = np.asarray(points.Get()) * np.r_[1., plan.radial_radii / radius]
        points.Set(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    finger_material = sim_utils.RigidBodyMaterialCfg(
        static_friction=args.finger_friction,dynamic_friction=args.finger_friction,friction_combine_mode='max')
    material_path = '/World/CrescentMaterial'
    finger_material.func(material_path, finger_material)
    finger_translates = []
    finger_orients = []
    hinge_positions = np.array([pose + finger_offset + grasp_axes @ hinge_center(side, jaw_height, jaw_inset, open_gap)
                                for side in SIDES])
    quat = Rotation.from_matrix(grasp_axes).as_quat()[[3, 0, 1, 2]]
    for index, side in enumerate(SIDES):
        path = f"/World/Finger{index}"
        position = hinge_positions[index] + plan.approach_direction * approach_m
        spawn_jaw(path, position, quat, side, jaw_width, jaw_height, jaw_inset, material_path,
                  closed_gap, float(closed_distances[index]), geometric_compression, open_gap, angles[index], approach_m,
                  stable=args.jaw_collider == "stable")
        ops = {op.GetOpType(): op for op in UsdGeom.Xformable(prim_utils.get_prim_at_path(path)).GetOrderedXformOps()}
        finger_translates.append(ops[UsdGeom.XformOp.TypeTranslate])
        finger_orients.append(ops[UsdGeom.XformOp.TypeOrient])
    orient_types = [type(op.Get()) for op in finger_orients]
    # The spawners already authored the USD transforms and collision geometry.
    # Initializing deformable GPU tensors is only needed for an actual trial.
    if not args.scene_only:
        sim.reset()
    if args.save_usd:
        import omni.usd
        args.save_usd.parent.mkdir(parents=True,exist_ok=True)
        if not omni.usd.get_context().get_stage().GetRootLayer().Export(str(args.save_usd.resolve())):
            raise RuntimeError(f"USD export failed: {args.save_usd}")
        print(f'Saved scene: {args.save_usd}',flush=True)
    if args.scene_only:
        if args.interactive:
            print('Scene ready. Use the Isaac Sim viewport and Stage panel; close the window to exit.',flush=True)
            while app.is_running():
                app.update()
        return
    dt=sim.get_physics_dt()
    if args.start_delay>0:
        sim.pause()
        deadline=time.monotonic()+args.start_delay
        print(f'Grasp starts in {args.start_delay:g} seconds...',flush=True)
        while app.is_running() and time.monotonic()<deadline:
            app.update()
        sim.play()
    def span():
        projected=mud.data.nodal_pos_w[0] @ torch.tensor(grasp_axes[:,1],dtype=torch.float32,device=sim.device)
        return float((projected.max()-projected.min()).item())
    for _ in range(30):
        mud.write_data_to_sim()
        sim.step()
        mud.update(dt)
    start=float(mud.data.root_pos_w[0,2].item())
    initial_centroid_z=float(mud.data.nodal_pos_w[0,:,2].mean().item())
    initial_bottom_z=float(mud.data.nodal_pos_w[0,:,2].min().item())
    initial_span=span()
    trace=[]
    tick=0
    physx = get_physx_interface()
    finger_paths = [str(op.GetAttr().GetPrim().GetPath()) for op in finger_translates]
    anchor_targets=None
    anchor_indices=None
    anchor_base=None
    attached = False
    attached_at = None
    anchor_counts=[0,0]
    mesh_spacing=None
    bite_m = [0., 0.]
    release_step = None
    release_reason = None
    reference_hull = None
    anchor_neighbors = None
    initial_local_offsets = None
    max_slip_m = 0.
    max_tip_lag_m = 0.
    max_nodal_step_m = 0.
    previous_lift = 0.
    grip_center = pose + finger_offset
    load_limits = {
        'tip': args.tip_pullout_kgf * 9.80665,
        'arc': args.arc_clamp_kgf * 9.80665 * arc_effective_friction,
    }
    side_limits = np.array([load_limits[c["mode"]] for c in contacts])
    for side, contact in enumerate(contacts):
        if contact["mode"] == "tip":
            # The measured value refers to a nominal 20 mm bite.
            side_limits[side] *= min(1., contact["nominal_advance_m"] / .02)
    if args.load_rating_scope == "jaw":
        pooled_limit = float(side_limits.sum())
    else:
        # Let the load vary between jaws within the whole-gripper rating.
        pooled_limit = max(float(side_limits[[c["mode"] == mode for c in contacts]].mean())
                           for mode in {c["mode"] for c in contacts})
    if args.pair_load_cap_n is not None:
        pooled_limit = min(pooled_limit, args.pair_load_cap_n)
    volume = np.prod(size) if args.shape == "cuboid" else np.pi * np.prod(plan.radial_radii) * length
    mass_kg = float(volume * args.density)
    body_weight_n = mass_kg * 9.80665
    capacity_ok = args.pair_load_cap_n is None or body_weight_n <= args.pair_load_cap_n
    max_applied_load_n = [0., 0.]
    max_total_load_n = 0.
    max_pullout_m = [0., 0.]
    max_patch_lag_m = [0., 0.]
    proxy_load_n = [0., 0.]
    proxy_vertical_force_n = [0., 0.]
    drive_patches = []
    saturated_steps = [0, 0]
    previous_nodes = mud.data.nodal_pos_w[0].clone()
    closing_axis = previous_nodes.new_tensor(grasp_axes[:, 1])
    settled_nodes = previous_nodes.detach().cpu().numpy().copy()
    if args.embedded_edges:
        reference_hull = ConvexHull((settled_nodes - grip_center) @ grasp_axes)

    def finger_transforms():
        return [physx.get_rigidbody_transformation(path) for path in finger_paths]

    def orientations(values):
        return np.array([Rotation.from_matrix(grasp_axes @ rotation(side, angle)).as_quat()
                         for side, angle in zip(SIDES, values)])

    def require_finger_pose(values, lift_offset):
        transforms = finger_transforms()
        positions = np.array([tuple(transform["position"]) for transform in transforms])
        expected = hinge_positions + lift_offset
        physical = np.array([tuple(transform["rotation"]) for transform in transforms])
        expected_rotation = orientations(values)
        if (not np.allclose(positions, expected, atol=.0025, rtol=0.)
                or np.any(np.abs(np.sum(physical * expected_rotation, axis=1)) < .9998)):
            raise RuntimeError(f"PhysX jaws did not reach their commanded poses at step {tick}")

    def capture(phase):
        if args.trace is None or tick%5:
            return
        nodes=mud.data.nodal_pos_w[0].detach().cpu().numpy()
        sample=nodes[np.linspace(0,len(nodes)-1,min(120,len(nodes)),dtype=int)]
        transforms = finger_transforms()
        trace.append(dict(step=tick,phase=phase,edge_attachment=attached,
                          nodes_m=np.round(sample,4).tolist(),
                          proxy_load_n=proxy_load_n.copy(),
                          proxy_vertical_force_n=proxy_vertical_force_n.copy(),
                          fingers_m=[[float(v) for v in pose["position"]] for pose in transforms],
                          fingers_xyzw=[[float(v) for v in pose["rotation"]] for pose in transforms]))
    capture('open')
    def step(values,lift,phase=None):
        nonlocal tick, attached, release_step, release_reason
        nonlocal max_slip_m, max_tip_lag_m, max_nodal_step_m, max_total_load_n, previous_lift
        proxy_load_n[:] = [0., 0.]
        proxy_vertical_force_n[:] = [0., 0.]
        # Translating approach/lift move both hinges together. Closing only
        # changes each rigid body's orientation around its hinge.
        jaw_offset = lift * plan.approach_direction if phase == "approach" else np.array([0., 0., lift])
        for index, orient in enumerate(orientations(values)):
            position = hinge_positions[index] + jaw_offset
            finger_translates[index].Set(Gf.Vec3d(*map(float, position)))
            finger_orients[index].Set(orient_types[index](*map(float, orient[[3, 0, 1, 2]])))
        mud.write_data_to_sim()
        if attached and anchor_targets is not None:
            anchor_targets[0,anchor_indices,:3]=anchor_base+torch.tensor([0.,0.,lift],device=sim.device)
            mud.write_nodal_kinematic_target_to_sim(anchor_targets)
        elif attached:
            # Use each patch's displacement relative to its jaw at engagement.
            # Opposing forces within a patch can also resist body rotation.
            velocity = mud.data.nodal_vel_w.clone()
            ramp = min(1., (tick - attached_at + 1) / 12)
            jaw_translation = velocity.new_tensor([0., 0., lift])
            jaw_velocity = velocity.new_tensor([0., 0., (lift - previous_lift) / dt])
            patch_loads = []
            for side, indices, base, weight, mass in drive_patches:
                offset = base + jaw_translation - mud.data.nodal_pos_w[0, indices]
                relative_velocity = jaw_velocity - velocity[0, indices]
                limit = float(side_limits[side])
                stiffness_limit = limit if args.load_rating_scope == "jaw" else pooled_limit * .5
                force = stiffness_limit * weight[:, None] * (offset / .012 + relative_velocity * 1.5)
                demand = float(torch.linalg.vector_norm(force, dim=1).sum().item())
                patch_offset = (offset * weight[:, None]).sum(dim=0)
                patch_lag = float(torch.linalg.vector_norm(patch_offset).item())
                max_patch_lag_m[side] = max(max_patch_lag_m[side], patch_lag)
                # The 20 mm bite is along jaw closure. Only motion out of
                # the bite along that axis consumes this insertion depth.
                pullout = (2 * side - 1) * float(torch.dot(patch_offset, closing_axis).item())
                if contacts[side]["mode"] == "tip":
                    max_pullout_m[side] = max(max_pullout_m[side], pullout)
                patch_loads.append((side, indices, mass, force, demand, min(demand, limit), pullout))
            total_load = sum(allowed for _, _, _, _, _, allowed, _ in patch_loads)
            scale = ramp * (pooled_limit / total_load if total_load > pooled_limit else 1.)
            max_total_load_n = max(max_total_load_n, scale * total_load)
            for side, indices, mass, force, demand, allowed, pullout in patch_loads:
                applied = scale * allowed
                if demand > 0:
                    force = (applied / demand) * force
                    velocity[0, indices] += dt * force / mass[:, None]
                    if args.trace is not None and (tick + 1) % 5 == 0:
                        proxy_vertical_force_n[side] = float(force[:, 2].sum().item())
                proxy_load_n[side] = applied
                max_applied_load_n[side] = max(max_applied_load_n[side], applied)
                exhausted = (ramp == 1 and applied < demand and contacts[side]["mode"] == "tip"
                             and pullout >= max(.002, contacts[side]["nominal_advance_m"]))
                saturated_steps[side] = saturated_steps[side] + 1 if exhausted else 0
            mud.write_nodal_velocity_to_sim(velocity)
        previous_lift = lift
        sim.step()
        mud.update(dt)
        tick+=1
        if args.guard_jaw_path:
            require_finger_pose(values, jaw_offset)
        positions = mud.data.nodal_pos_w[0]
        largest_step = float(torch.linalg.vector_norm(positions - previous_nodes, dim=1).max().item())
        # A 100 mm single-step jump is over 12 m/s here, two orders of
        # magnitude faster than the jaws. Treat it as a solver diagnostic.
        if not np.isfinite(largest_step) or largest_step > .10:
            raise RuntimeError(f"NUMERICAL_INSTABILITY: step {tick}, max nodal motion {largest_step:.6g} m")
        max_nodal_step_m = max(max_nodal_step_m, largest_step)
        previous_nodes.copy_(positions)
        if attached:
            offsets = positions[anchor_indices] - positions[anchor_neighbors].mean(dim=1)
            slip = float(torch.linalg.vector_norm(offsets - initial_local_offsets, dim=1).median().item())
            tip_lag = max(0., float((anchor_base[:, 2] + lift - positions[anchor_indices, 2]).median().item()))
            max_slip_m = max(max_slip_m, slip)
            max_tip_lag_m = max(max_tip_lag_m, tip_lag)
            local_limit_reached = slip >= args.pullout_slip_mm / 1000
            lag_limit_reached = tip_lag_limit_mm is not None and tip_lag >= tip_lag_limit_mm / 1000
            overload = max(saturated_steps) >= 12
            if local_limit_reached or lag_limit_reached or overload:
                if anchor_targets is not None:
                    anchor_targets[0, :, -1] = 1.
                    mud.write_nodal_kinematic_target_to_sim(anchor_targets)
                attached = False
                release_step = tick
                release_reason = "local_slip" if local_limit_reached else "tip_pullout_capacity" if overload else "tip_lag"
        capture(phase or ('close' if lift==0 else 'lift'))
        if args.step_delay>0:
            time.sleep(args.step_delay)
    if approach_m:
        for index in range(60):
            step(np.zeros(2), approach_m * (1 - (index + 1) / 60), "approach")
    for i in range(60):
        # Both jaws rotate at the same rate until each reaches its endpoint.
        step(np.minimum(angles, angles.max() * (i + 1) / 60), 0.)
    if args.embedded_edges:
        for _ in range(args.close_dwell_steps):
            step(angles, 0.)
    require_finger_pose(angles, np.zeros(3))
    closed_span=span()
    if args.embedded_edges:
        nodes=mud.data.nodal_pos_w[0].detach().cpu().numpy()
        mesh_spacing=float(np.median(cKDTree(nodes).query(nodes,k=2)[0][:,1]))
        local=(nodes-grip_center)@grasp_axes
        selected_indices=[]
        side_nodes = []
        for index, sign in enumerate(SIDES):
            inner, _ = jaw_section(sign, jaw_height, jaw_inset)
            pivot = hinge(sign, jaw_height, jaw_inset)
            anchor = hinge_center(sign, jaw_height, jaw_inset, open_gap)
            turn = rotation(sign, angles[index])
            contact_z = contacts[index]["contact_z_m"]
            tip_y = sign * np.interp(contact_z, inner[:, 1], inner[:, 0])
            samples = np.column_stack((np.linspace(-jaw_width / 2, jaw_width / 2, 21),
                                       np.full(21, tip_y), np.full(21, contact_z)))
            samples = (samples - pivot) @ turn.T + anchor
            equations = reference_hull.equations
            clearance = (samples @ equations[:, :3].T + equations[:, 3]).max(axis=1)
            bite_m[index] = max(0., float(-clearance.min()))
            jaw_local = (local - anchor) @ turn + pivot
            dx = np.maximum(np.abs(jaw_local[:, 0]) - jaw_width / 2, 0)
            z = jaw_local[:, 2]
            if contacts[index]["mode"] == "arc":
                contact_z_values = np.clip(z, inner[0, 1], tip_band_bottom(jaw_height))
            else:
                contact_z_values = np.clip(z, tip_band_bottom(jaw_height), inner[-1, 1])
            surface_y = sign * np.interp(contact_z_values, inner[:, 1], inner[:, 0])
            dy = jaw_local[:, 1] - surface_y
            dz = z - contact_z_values
            same_side = sign * local[:, 1] > 0
            candidates = np.flatnonzero(same_side & (dx**2 + dy**2 + dz**2 <= (args.anchor_radius_mm/1000)**2))
            anchor_counts[index] = len(candidates)
            side_nodes.append(candidates)
            selected_indices.extend(candidates.tolist())
        retained = sorted(set(selected_indices))
        free = np.setdiff1d(np.arange(len(nodes)), retained)
        contact_supported = all(contact["nominal_advance_m"] > 0
                                and (contact["mode"] == "arc"
                                     or (bite_m[i] > 0 and bite_m[i] >= args.min_bite_mm / 1000))
                                for i, contact in enumerate(contacts))
        if min(anchor_counts) >= args.min_anchor_nodes and contact_supported and len(free) >= 4:
            _, neighbor_indices = cKDTree(nodes[free]).query(nodes[retained], k=4)
            anchor_indices=torch.tensor(retained,device=sim.device,dtype=torch.long)
            anchor_neighbors = torch.as_tensor(free[neighbor_indices], device=sim.device, dtype=torch.long)
            positions = mud.data.nodal_pos_w[0]
            initial_local_offsets = positions[anchor_indices] - positions[anchor_neighbors].mean(dim=1)
            anchor_base = positions[anchor_indices].clone()
            attached = True
            attached_at = tick
            if args.embedding_drive == 'pinned':
                anchor_targets=mud.data.nodal_kinematic_target.clone()
                anchor_targets[0,:,-1]=1.
                anchor_targets[0,:,:3]=positions
                anchor_targets[0,anchor_indices,-1]=0.
                mud.write_nodal_kinematic_target_to_sim(anchor_targets)
            else:
                # The tip acts on an embedded patch, so taper the correction
                # into the adjacent volume rather than loading isolated points.
                sigma = max(args.anchor_radius_mm / 1000, mesh_spacing)
                elements = mud.root_physx_view.get_sim_element_indices()[0].detach().cpu().numpy().astype(np.int64)
                valid = (elements >= 0).all(axis=1) & (elements < len(settled_nodes)).all(axis=1)
                elements = elements[valid]
                tetrahedra = settled_nodes[elements]
                volumes = np.abs(np.linalg.det(tetrahedra[:, 1:] - tetrahedra[:, :1])) / 6
                masses = np.bincount(elements.ravel(), np.repeat(volumes * args.density / 4, 4),
                                     minlength=len(nodes))
                distance_by_side = np.stack([cKDTree(nodes[group]).query(nodes)[0] for group in side_nodes])
                nearest_side = distance_by_side.argmin(axis=0)
                for side, distance in enumerate(distance_by_side):
                    indices = np.flatnonzero((distance <= 2 * sigma) & (nearest_side == side) & (masses > 0))
                    if not len(indices):
                        raise ValueError(f"No positive mesh masses in embedded patch {side}")
                    index_tensor = torch.as_tensor(indices, device=sim.device, dtype=torch.long)
                    weights = masses[indices] * np.exp(-.5 * (distance[indices] / sigma)**2)
                    weight = torch.as_tensor(weights / weights.sum(), device=sim.device, dtype=positions.dtype)
                    mass = torch.as_tensor(masses[indices], device=sim.device, dtype=positions.dtype)
                    drive_patches.append((side, index_tensor, positions[index_tensor].clone(), weight, mass))
        print(f'Embedded edge contact nodes: {anchor_counts}; bite_m={bite_m}; '
              f'active={attached}; drive={args.embedding_drive}',flush=True)
    engagement_at_close = attached
    lift_steps = max(1, int(np.ceil(args.lift_mm)))
    for i in range(lift_steps):
        step(angles, plan.lift_m * (i + 1) / lift_steps)
    for _ in range(args.lift_hold_steps):
        step(angles, plan.lift_m)
    require_finger_pose(angles, np.array([0., 0., plan.lift_m]))
    lift=float(mud.data.root_pos_w[0,2].item()-start)
    centroid_lift=float(mud.data.nodal_pos_w[0,:,2].mean().item()-initial_centroid_z)
    bottom_lift=float(mud.data.nodal_pos_w[0,:,2].min().item()-initial_bottom_z)
    final_nodes = mud.data.nodal_pos_w[0].detach().cpu().numpy()
    motion = shape_motion(settled_nodes, final_nodes)
    mechanical_lift = bool(lift > .07 and centroid_lift > .07 and bottom_lift > .05
                           and (not args.embedded_edges or attached))
    success = mechanical_lift and capacity_ok
    result=dict(frame=args.folder.name,instance=args.instance,dx_mm=args.dx_mm,dy_mm=args.dy_mm,
                contact_model=CONTACT_MODEL, first_contacts=contacts,
                yaw_deg=args.yaw_deg,dz_mm=args.dz_mm,roll_deg=args.roll_deg,pitch_deg=args.pitch_deg,
                approach_mm=approach_m * 1000,closed_gap_m=closed_gap,
                approach_axis=args.approach_axis, approach_direction=plan.approach_direction.tolist(),
                projected_width_m=projected_width,contact_width_m=contact_width,
                contact_center_shift_m=contact_center_shift,geometric_compression_m=geometric_compression,
                jaw_profile=CRESCENT_PROFILE, jaw_width_m=jaw_width,
                jaw_height_m=jaw_height, jaw_edge_inset_m=edge_inset,
                jaw_open_gap_m=open_gap, jaw_min_open_clearance_m=jaw_clearance(open_gap, jaw_height, jaw_inset), point_cloud_path_check=cloud_check,
                jaw_collider=args.jaw_collider, support_scale=args.support_scale,
                engagement_at_close=engagement_at_close,
                jaw_motion="hinged", jaw_hinge_end="lower_cad_end", closed_angles_deg=angles.tolist(),
                jaw_hinges_m=hinge_positions.tolist(),
                tip_penetration_m=args.tip_penetration_mm/1000,
                arc_compression_m=args.arc_compression_mm/1000,
                embedded_edges=args.embedded_edges,anchor_counts=anchor_counts,
                embedding_model=(EMBEDDING_MODEL if args.embedding_drive == 'compliant'
                                 else 'breakable_edge_v1') if args.embedded_edges else None,
                embedding_drive=args.embedding_drive if args.embedded_edges else None,
                close_dwell_steps=args.close_dwell_steps if args.embedded_edges else 0,
                max_nodal_step_m=max_nodal_step_m,
                estimated_bite_m=bite_m, min_bite_m=args.min_bite_mm/1000,
                pullout_slip_m=args.pullout_slip_mm/1000, max_local_slip_m=max_slip_m,
                max_tip_lag_m=max_tip_lag_m,
                tip_lag_limit_m=None if tip_lag_limit_mm is None else tip_lag_limit_mm/1000,
                tip_pullout_rated_n=args.tip_pullout_kgf * 9.80665,
                arc_normal_rated_n=args.arc_clamp_kgf * 9.80665,
                load_rating_scope=args.load_rating_scope,
                pair_load_cap_n=args.pair_load_cap_n, body_weight_n=body_weight_n,
                within_pair_load_rating=capacity_ok, mechanical_lift=mechanical_lift,
                arc_effective_friction=arc_effective_friction,
                arc_tangential_rated_n=load_limits["arc"],
                mixed_proxy_load_limit_n=pooled_limit,
                proxy_side_load_limits_n=side_limits.tolist(), max_proxy_applied_n=max_applied_load_n,
                max_proxy_total_load_n=max_total_load_n,
                max_tip_axial_pullout_m=max_pullout_m, max_patch_lag_m=max_patch_lag_m,
                attachment_release_step=release_step,
                attachment_release_reason=release_reason,
                attachment_active=attached,
                success_kind='embedded_edge_proxy' if args.embedded_edges else 'contact_only',
                calibrated=False,training_valid=False,
                soft_node_count=int(mud.data.nodal_pos_w.shape[1]),mesh_spacing_m=mesh_spacing,
                youngs_modulus=args.youngs_modulus,
                poissons_ratio=args.poissons_ratio,density_kg_m3=args.density,friction=args.friction,
                finger_friction=args.finger_friction,
                shape=args.shape,radius_m=radius if args.shape != 'cuboid' else None,
                radial_radii_m=plan.radial_radii.tolist() if args.shape != 'cuboid' else None,
                length_m=length if args.shape != 'cuboid' else None,
                estimated_mass_kg=mass_kg,
                initial_floor_penetration_m=max(0.0,max(floor_top,support_top)-initial_bottom),
                alignment_shift_m=alignment_shift,
                initial_span_m=initial_span,closed_span_m=closed_span,
                compression_m=initial_span-closed_span,lift_m=lift,
                commanded_lift_m=plan.lift_m,
                lift_hold_steps=args.lift_hold_steps,
                centroid_lift_m=centroid_lift,bottom_lift_m=bottom_lift,success=success,
                **motion,
                neighbors=neighbors,removed_instances=sorted(set(args.removed_instance)),
                neighbor_proxy=args.neighbor_proxy,
                deduplicate_bin_cloud=args.deduplicate_bin_cloud,
                bin_cloud_duplicates=plan.bin_cloud_duplicates,
                side_walls_enabled=not args.omit_walls,simulator='isaaclab_deformable',
                guard_mode=args.guard_mode, guard_violations=plan.guard_violations,
                jaw_path_check=dict(margin_m=path_margin_m, neighbor_margin_m=args.neighbor_margin_mm / 1000,
                                    approach_m=approach_m) if args.guard_jaw_path else None)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    print(encoded)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(encoded)
    if args.trace:
        args.trace.parent.mkdir(parents=True,exist_ok=True)
        args.trace.write_text(json.dumps(dict(frame=args.folder.name,instance=args.instance,
                                              dt=dt,frames=trace), allow_nan=False))
    if args.interactive:
        print('Trial finished. Close the Isaac Sim window to exit.',flush=True)
        while app.is_running():
            app.update()
    for _ in range(max(0,int(args.hold_seconds*30))):
        app.update()

def run_trial(prepare_stage=None):
    try:
        main(prepare_stage)
    except GuardRejection as exc:
        label = "JAW_CLOUD_REJECTED" if exc.status == "blocked_cloud_path" else "JAW_PATH_REJECTED"
        print(f"{label} {json.dumps(exc.collision)}", flush=True)
    except InvalidGraspPose as exc:
        if not args.guard_jaw_path:
            traceback.print_exc()
            raise
        print(f"JAW_POSE_REJECTED {exc}", flush=True)
    except Exception:
        traceback.print_exc()
        raise


def run_batch_worker():
    """Run independent USD/PhysX scenes while reusing the Kit application."""
    from isaacsim.core.utils.stage import create_new_stage, update_stage

    def prepare_stage():
        create_new_stage()
        update_stage()

    global args
    for line in sys.stdin:
        request = json.loads(line)
        args = parser.parse_args(request["argv"])
        response = Path(request["response"])
        status = 0
        with Path(request["log"]).open("w") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                run_trial(prepare_stage)
            except Exception:
                status = 1
            finally:
                sim = SimulationContext.instance()
                if sim is not None:
                    sim.clear_all_callbacks()
                    sim.clear_instance()
                    sim.stop()
                    gc.collect()
        temporary = response.with_suffix(".tmp")
        temporary.write_text(str(status))
        temporary.replace(response)


try:
    if args.batch_worker:
        run_batch_worker()
    else:
        run_trial()
finally:
    if args.headless:
        closing_with_error=sys.exc_info()[0] is not None
        sys.stdout.flush()
        sys.stderr.flush()
        watchdog=threading.Timer(12,lambda: os._exit(1 if closing_with_error else 0))
        watchdog.daemon=True
        watchdog.start()
    app.close()
