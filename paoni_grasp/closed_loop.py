"""Generate grasp proposals, evaluate in Isaac Sim, and learn from execution logs."""

import argparse
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from .pose_geometry import WORKSPACE_KEYS, action_args, apply_action, check_alignment, grasp_frame, grasp_overlap
from .dataset_paths import prepared_frame
from .jaw_geometry import (CONTACT_MODEL, CRESCENT_PROFILE, DEFAULT_ARC_FRICTION, EMBEDDING_MODEL,
                          contact_coordinates, point_interference)


DEFAULT_LOG = Path("results") / "execution_feedback.jsonl"
SIMULATION_REWARD = "stable_and_retained_lift_v1"
ACTIONS = [(0, 0, 0), (-10, 0, 0), (10, 0, 0), (0, -10, 0), (0, 10, 0),
           (0, 0, -5), (0, 0, 5)]


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_scene(folder):
    report = json.loads((folder / "mud_poses.json").read_text())
    if (report["coordinate_frame"], report["position_unit"], report["angle_unit"],
            report["euler_order"]) != ("base", "mm", "deg", "ZYX"):
        raise ValueError("Expected base coordinates, millimeters, degrees and ZYX Euler angles")
    with np.load(folder / "scene.npz") as scene:
        data = tuple(scene[key] for key in ("xyz_base_m", "semantic", "instance"))
    return check_alignment(report, data), data


def same_workspace(trial_report, frame_report):
    previous = trial_report.get("workspace")
    if not previous:
        return False
    current = frame_report["workspace"]
    if "unresolved" in (previous.get("source"), current.get("source")):
        return False
    if previous.get("open_side") != current.get("open_side"):
        return False
    return all(np.allclose(previous[key], current[key], rtol=0, atol=1e-5)
               for key in WORKSPACE_KEYS)


def workspace_source(report):
    return "point_cloud" if (report.get("workspace") or {}).get("source") == "point_cloud" else "fixed"


@lru_cache(maxsize=256)
def unstable_trace(path):
    frames = json.loads(Path(path).read_text())["frames"]
    if len(frames) < 2:
        return False
    nodes = np.array([frame["nodes_m"] for frame in frames])
    if not np.isfinite(nodes).all():
        return True
    # A recorded stride covers multiple physics steps. The same motion
    # bound scaled by the stride catches older runs with obvious explosions.
    strides = np.diff([frame["step"] for frame in frames])
    return bool((np.linalg.norm(np.diff(nodes, axis=0), axis=2).max(axis=1) > .10 * strides).any())


def trial_status(trial):
    status = trial["status"]
    result = trial.get("result")
    if status != "completed" or not result:
        return status
    metrics = [result.get(name) for name in ("centroid_lift_m", "bottom_lift_m")]
    if not all(isinstance(value, (int, float)) and np.isfinite(value) for value in metrics):
        return "unstable"
    trace = trial.get("trace")
    if trace and Path(trace).is_file() and unstable_trace(trace):
        return "unstable"
    return status


def generate(row, scene, actions=ACTIONS):
    xyz, labels, ids = scene
    mask = (labels == 1) & (ids == row["instance"])
    target = xyz[mask]
    if not len(target):
        raise ValueError(f"No target points for instance {row['instance']}")
    origin, axes, offset = grasp_frame(row["corners_m"])
    baseline = row["pose"]
    orientation = Rotation.from_euler("ZYX", [baseline[k] for k in ("rz", "ry", "rx")], degrees=True)
    position = np.array([baseline[k] for k in "xyz"])
    nearby = ~mask & (np.max(np.abs(xyz - origin), axis=1) < .30)
    points = xyz[nearby]
    sources = np.column_stack((labels[nearby], ids[nearby]))
    candidates = []
    for index, action in enumerate(actions):
        corrected_axes, shift, world_turn = apply_action(axes, action)
        grip_center = origin + shift + world_turn @ offset
        corners = (np.asarray(row["corners_m"]) - origin) @ world_turn.T + origin + shift
        local_target = (target - grip_center) @ corrected_axes
        patch = contact_coordinates(local_target)
        local_obstacles = (points - grip_center) @ corrected_axes
        # Inspect the observed cloud in the open CAD jaw volumes.
        # The approach, closing sweep and arm trajectory require a separate check.
        occupied, interference = point_interference(local_obstacles)
        kinds, points_per_kind = np.unique(sources[occupied], axis=0, return_counts=True)
        obstacle_sources = [{"semantic": int(kind[0]), "instance": int(kind[1]), "points": int(count)}
                            for kind, count in zip(kinds, points_per_kind)]
        overlap = grasp_overlap(target, corners)
        aligned = overlap >= 10
        allowed = bool(aligned and len(patch) >= 10 and interference["passed"])
        rz, ry, rx = (Rotation.from_matrix(world_turn) * orientation).as_euler("ZYX", degrees=True)
        proposed = dict(zip("xyz", (position + 1000 * shift).tolist()))
        proposed.update(rx=float(rx), ry=float(ry), rz=float(rz))
        candidates.append(dict(id=index, action_mm_deg=action, proposed_pose=proposed if any(action) else baseline,
                               corners_m=corners.tolist(), target_overlap_points=overlap,
                               pose_alignment_passed=aligned,
                               point_screen_passed=allowed, open_jaw_obstacle_points=interference["points"],
                               open_jaw_interference=interference,
                               open_jaw_obstacle_sources=obstacle_sources,
                               target_patch_points=len(patch),
                               patch_width_mm=float(1000 * np.ptp(patch)) if len(patch) else None))
    context = {"width_band": "wide" if np.ptp((target - origin) @ axes[:, 1]) >= .20 else "narrow",
               "neighbor_band": "near" if np.any((labels[~mask] == 1) &
                   (np.linalg.norm(xyz[~mask] - origin, axis=1) < .20)) else "clear"}
    return dict(instance=row["instance"], rank=row["rank"], baseline_pose=baseline,
                context=context, candidates=candidates)


def policy_stats(path):
    groups = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if (event.get("source") != "robot_operator" or event.get("reward") is None
                    or event.get("jaw_profile") != CRESCENT_PROFILE or event.get("contact_model") != CONTACT_MODEL):
                continue
            key = (event["context"]["width_band"], event["context"]["neighbor_band"],
                   event["candidate_id"])
            groups.setdefault(key, {})[event["attempt_id"]] = event["reward"]
    return [{"width_band": width, "neighbor_band": neighbor, "candidate_id": action,
             "attempts": len(rewards), "mean_reward": sum(rewards.values()) / len(rewards)}
            for (width, neighbor, action), rewards in sorted(groups.items())]


def simulation_action_values(path, mode, context, source, arc_friction):
    if path is None or not path.is_file():
        return {}
    model = json.loads(path.read_text())
    if model.get("reward_definition") != SIMULATION_REWARD:
        return {}
    return {row["candidate_id"]: row["mean_reward"] for row in model["actions"]
            if row["mode"] == mode and row["context"] == context
            and row.get("jaw_profile") == CRESCENT_PROFILE
            and row.get("contact_model") == CONTACT_MODEL
            and row.get("workspace_source") == source
            and (mode != "embedded" or (
                row.get("embedding_model") == EMBEDDING_MODEL
                and np.isclose(row.get("arc_effective_friction", DEFAULT_ARC_FRICTION),
                               arc_friction, atol=1e-10, rtol=0.)))}


def simulate_candidate(folder, instance, candidate, mode, arc_friction, out, *, guard_path=False,
                       launcher=None, guard_mode="strict", options=()):
    index = candidate["id"]
    prefix = out / f"candidate_{index}"
    result_path = prefix.with_suffix(".json")
    action = candidate["action_mm_deg"]
    cmd = [sys.executable, "-m", "paoni_grasp.scene", str(folder), "--headless", "--instance", str(instance),
           "--require-detected-bin", "--preserve-candidate-pose", *action_args(action),
           "--out", str(result_path),
           "--trace", str(prefix.with_suffix(".trace.json")),
           "--save-usd", str(prefix.with_suffix(".usd"))]
    if mode == "embedded":
        cmd.extend(["--embedded-edges", "--anchor-radius-mm", "15",
                    "--arc-effective-friction", str(arc_friction)])
    if guard_path:
        cmd.extend(["--guard-jaw-path", "--guard-mode", guard_mode])
    cmd.extend(options)
    print(f"Isaac Sim: instance {instance}, candidate {index}, {mode}", flush=True)
    log_path = prefix.with_suffix(".log")
    try:
        if launcher is None:
            with log_path.open("w") as log:
                exit_code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=120).returncode
        else:
            exit_code = launcher(cmd, log_path)
        status = "completed" if exit_code == 0 and result_path.is_file() else "error"
    except subprocess.TimeoutExpired:
        status = "timeout"
    collision = None
    if status == "error":
        log_text = log_path.read_text(errors="replace") if log_path.is_file() else ""
        if "NUMERICAL_INSTABILITY:" in log_text:
            status = "unstable"
        if "JAW_POSE_REJECTED " in log_text:
            status = "blocked_geometry"
        for label, blocked_status in (("JAW_PATH_REJECTED ", "blocked_path"),
                                      ("JAW_CLOUD_REJECTED ", "blocked_cloud_path")):
            _, marker, details = log_text.partition(label)
            if marker:
                status = blocked_status
                collision = json.JSONDecoder().raw_decode(details)[0]
                break
    result = json.loads(result_path.read_text()) if status == "completed" else None
    return dict(candidate_id=index, status=status, result=result, collision=collision,
                trace=str(prefix.with_suffix(".trace.json")) if result else None,
                scene=str(prefix.with_suffix(".usd")) if result else None)


def evaluate(args):
    if not np.isfinite(args.arc_effective_friction) or args.arc_effective_friction < 0:
        raise ValueError("Arc effective friction must be finite and nonnegative")
    arc_friction = round(args.arc_effective_friction, 10) if args.mode == "embedded" else None
    folder = args.frame.resolve()
    report, scene = load_scene(folder)
    if workspace_source(report) != "point_cloud":
        reason = report["workspace"].get("fit_status", "legacy_fixed_workspace")
        raise ValueError(f"A fitted bin is required before simulation ({reason}); "
                         "run generate_poses.py for this frame")
    if report["alignment"]["workspace_mismatch"]:
        outside = report["alignment"]["outside_fraction"]
        raise ValueError(f"{outside:.1%} of mud points are outside the calibrated bin; "
                         "check the recorded arm pose and frame calibration before simulating")
    rows = sorted(report["instances"], key=lambda row: (row["rank"] is None, row["rank"] or 0))
    available = [row for row in rows if row.get("pose") and row.get("corners_m")
                 and row.get("alignment", {}).get("status") == "ok"
                 and (row["status"] == "available" or args.diagnostic)]
    if not available:
        raise ValueError("This frame has no available target")
    targets = [generate(row, scene) for row in available]
    instance = args.instance if args.instance is not None else available[0]["instance"]
    target = next((row for row in targets if row["instance"] == instance), None)
    if target is None:
        raise ValueError(f"Instance {instance} is outside the available sequence")

    out = args.out.resolve()
    stats = policy_stats(args.log)
    learned = {s["candidate_id"]: s["mean_reward"] for s in stats if s["attempts"] >= 3
               and all(s[key] == value for key, value in target["context"].items())}
    baseline_reward = learned.get(0)
    sim_values = simulation_action_values(args.simulation_policy, args.mode, target["context"],
                                          workspace_source(report), arc_friction)
    eligible = [p for p in target["candidates"] if p["pose_alignment_passed"]
                and (p["point_screen_passed"] or args.diagnostic)]

    def priority(candidate):
        index = candidate["id"]
        real_override = baseline_reward is not None and learned.get(index, -2) > baseline_reward
        return (-int(real_override), -sim_values.get(index, 0.), -candidate["target_patch_points"], index)

    if args.prioritize_policy:
        # An unknown score is neutral for exploration. Use the baseline first
        # when no feedback applies to any candidate in this scene.
        use_feedback = any(p["id"] in sim_values for p in eligible) or baseline_reward is not None
        shortlist = sorted(eligible, key=priority if use_feedback else
                           lambda p: (p["id"] != 0, -p["target_patch_points"], p["id"]))[:args.top_k]
    else:
        variations = sorted((p for p in eligible if p["id"]), key=priority)
        shortlist = [target["candidates"][0], *variations[:args.top_k - 1]]
    if not shortlist:
        raise ValueError("No candidate passed the point-cloud screen")
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(schema_version=1, frame=report["frame"], frame_directory=str(folder),
                   selected_instance=instance, simulation_mode=args.mode,
                   workspace=report["workspace"], jaw_profile=CRESCENT_PROFILE,
                   contact_model=CONTACT_MODEL,
                   embedding_model=EMBEDDING_MODEL if args.mode == "embedded" else None,
                   arc_effective_friction=arc_friction,
                   planner_sequence=[dict(instance=r["instance"], rank=r["rank"], status=r["status"],
                                          evaluation=r.get("evaluation")) for r in rows],
                   targets=targets, policy_statistics=stats, trials=[],
                   planned_candidate_ids=[candidate["id"] for candidate in shortlist],
                   prioritize_policy=args.prioritize_policy,
                   simulation_policy_values=sim_values, diagnostic=args.diagnostic,
                   selected_planner_status=next(row["status"] for row in rows if row["instance"] == instance))
    summary_path = out / "pipeline.json"
    write_json(summary_path, summary)
    for candidate in shortlist:
        trial = simulate_candidate(folder, instance, candidate, args.mode, arc_friction, out,
                                   guard_path=True)
        summary["trials"].append(trial)
        write_json(summary_path, summary)
    passing = [trial for trial in summary["trials"] if trial_status(trial) == "completed"
               and trial["result"] and trial["result"]["success"]
               and target["candidates"][trial["candidate_id"]]["point_screen_passed"]
               and summary["selected_planner_status"] == "available"]
    best = max(passing, key=lambda trial: trial["result"]["bottom_lift_m"], default=None)
    summary["best_sim_candidate"] = best["candidate_id"] if best else None
    summary["execution_authorized"] = False
    write_json(summary_path, summary)
    if best:
        candidate = target["candidates"][best["candidate_id"]]
        write_json(out / "proposal.json", dict(frame=report["frame"], instance=instance,
                   jaw_profile=CRESCENT_PROFILE,
                   baseline_pose=target["baseline_pose"], proposed_pose=candidate["proposed_pose"],
                   action_mm_deg=candidate["action_mm_deg"], validation="offline_simulation_only"))
    print(summary_path)
    return int(not any(trial["status"] == "completed" for trial in summary["trials"]))


def simulation_reward(result):
    # Use the retained height to distinguish successful lifts.
    retained = min(result["centroid_lift_m"], result["bottom_lift_m"])
    return 1 + min(retained / .12, 1.) if result["success"] else -1.


def learn_simulation(folder, destination):
    """Fit action values from completed simulator episodes with known outcomes."""
    grouped = {}
    history = []
    checked_frames = {}
    for path in sorted(folder.rglob("pipeline.json")):
        report = json.loads(path.read_text())
        if "best_sim_candidate" not in report:
            continue
        if report.get("jaw_profile") != CRESCENT_PROFILE or report.get("contact_model") != CONTACT_MODEL:
            continue
        mode = report["simulation_mode"]
        arc_friction = round(report.get("arc_effective_friction", DEFAULT_ARC_FRICTION), 10) if mode == "embedded" else 0.
        if mode == "embedded" and report.get("embedding_model") != EMBEDDING_MODEL:
            continue
        source = workspace_source(report)
        instance = report["selected_instance"]
        target = next(row for row in report["targets"] if row["instance"] == instance)
        frame_directory = Path(report["frame_directory"])
        if frame_directory not in checked_frames:
            if not all((frame_directory / name).is_file() for name in ("scene.npz", "mud_poses.json")):
                continue
            checked, scene = load_scene(frame_directory)
            checked_frames[frame_directory] = (checked, {
                r["instance"]: generate(r, scene)["candidates"] for r in checked["instances"]
                if r.get("alignment", {}).get("status") == "ok"
            })
        current_report, current_targets = checked_frames[frame_directory]
        if workspace_source(current_report) != "point_cloud" or not same_workspace(report, current_report):
            continue
        current_candidates = current_targets.get(instance, [])
        valid_actions = {r["id"] for r in current_candidates if r["point_screen_passed"]}
        context = target["context"]
        for trial in report["trials"]:
            result = trial["result"]
            if trial_status(trial) != "completed" or not result:
                continue
            candidate = next(row for row in target["candidates"] if row["id"] == trial["candidate_id"])
            stable = bool(result["success"])
            eligible = (report.get("selected_planner_status") == "available"
                        and candidate["point_screen_passed"] and candidate["id"] in valid_actions)
            reward = simulation_reward(result)
            history.append(dict(frame=report["frame"], instance=instance, mode=mode, workspace_source=source,
                                arc_effective_friction=arc_friction if mode == "embedded" else None,
                                context=context, candidate_id=candidate["id"],
                                action_mm_deg=candidate["action_mm_deg"], pose=candidate["proposed_pose"],
                                success=stable, used_for_policy=eligible, reward=reward if eligible else None,
                                report=str(path)))
            if eligible:
                key = (mode, source, arc_friction, tuple(sorted(context.items())), candidate["id"])
                grouped.setdefault(key, []).append(reward)
    actions = [dict(mode=mode, workspace_source=source, jaw_profile=CRESCENT_PROFILE, context=dict(context),
                    contact_model=CONTACT_MODEL,
                    arc_effective_friction=arc_friction if mode == "embedded" else None,
                    embedding_model=EMBEDDING_MODEL if mode == "embedded" else None,
                    candidate_id=action, attempts=len(rewards),
                    mean_reward=sum(rewards) / len(rewards))
               for (mode, source, arc_friction, context, action), rewards in sorted(grouped.items())]
    model = dict(schema_version=1, source="simulator_only", robot_validated=False,
                 reward_definition=SIMULATION_REWARD, actions=actions,
                 episodes=history)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, model)
    return model


def record(args):
    pipeline = json.loads(args.pipeline.read_text())
    if pipeline.get("jaw_profile") != CRESCENT_PROFILE or pipeline.get("contact_model") != CONTACT_MODEL:
        raise ValueError("Use a current STL jaw pipeline report to associate this robot attempt")
    target = next(row for row in pipeline["targets"] if row["instance"] == pipeline["selected_instance"])
    candidate = next((p for p in target["candidates"] if p["id"] == args.candidate), None)
    if candidate is None:
        raise ValueError("Unknown candidate")
    actual = json.loads(args.executed_pose.read_text())
    fields = {"x", "y", "z", "rx", "ry", "rz"}
    if set(actual) != fields or not all(type(v) in (float, int) and np.isfinite(v) for v in actual.values()):
        raise ValueError("Provide a finite executed pose with x/y/z in mm and rx/ry/rz in degrees")
    desired = candidate["proposed_pose"]
    position_error = np.linalg.norm([actual[k] - desired[k] for k in "xyz"])
    relative_rotation = Rotation.from_euler("ZYX", [actual[k] for k in ("rz", "ry", "rx")], degrees=True)
    relative_rotation *= Rotation.from_euler("ZYX", [desired[k] for k in ("rz", "ry", "rx")],
                                            degrees=True).inv()
    matches = bool(position_error <= 2 and np.degrees(relative_rotation.magnitude()) <= 1)
    reward = {"stable": 1, "slipped": -1, "failed": -1, "collision": -2, "damage": -2,
              "unknown": None}[args.outcome]
    event = dict(schema_version=1, source="robot_operator", attempt_id=args.attempt_id,
                 jaw_profile=CRESCENT_PROFILE, contact_model=CONTACT_MODEL,
                 timestamp=datetime.now(timezone.utc).isoformat(), frame=pipeline["frame"],
                 instance=target["instance"], planner_rank=target["rank"], context=target["context"],
                 candidate_id=candidate["id"], action_mm_deg=candidate["action_mm_deg"],
                 baseline_pose=target["baseline_pose"], proposed_pose=desired, executed_pose=actual,
                 pose_matches_candidate=matches, outcome=args.outcome, reward=reward if matches else None)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        if any(json.loads(line)["attempt_id"] == args.attempt_id for line in stream if line.strip()):
            raise ValueError(f"Attempt {args.attempt_id} is already recorded")
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    print(json.dumps(event, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("evaluate")
    run.add_argument("--frame", type=Path, help="预处理帧目录，默认从筛选集选择")
    run.add_argument("--instance", type=int)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--mode", choices=("contact", "embedded"), default="contact")
    run.add_argument("--top-k", type=int, choices=range(1, len(ACTIONS) + 1), default=3)
    run.add_argument("--diagnostic", action="store_true",
                     help="Submit all requested offsets to the guarded simulator, including poses that fail the initial screen")
    run.add_argument("--simulation-policy", type=Path)
    run.add_argument("--prioritize-policy", action="store_true",
                     help="Rank the baseline and screened alternatives together before applying top-k")
    run.add_argument("--arc-effective-friction", type=float, default=DEFAULT_ARC_FRICTION)
    feedback = commands.add_parser("record")
    feedback.add_argument("pipeline", type=Path)
    feedback.add_argument("--candidate", type=int, required=True)
    feedback.add_argument("--attempt-id", required=True, help="Unique ID of the actual robot attempt")
    feedback.add_argument("--executed-pose", type=Path, required=True)
    feedback.add_argument("--outcome", required=True,
                          choices=("stable", "slipped", "failed", "collision", "damage", "unknown"))
    commands.add_parser("policy")
    args = parser.parse_args()
    if args.command == "evaluate":
        if args.prioritize_policy and args.diagnostic:
            parser.error("--prioritize-policy requires the point-cloud screen")
        if args.frame is None:
            try:
                args.frame = prepared_frame(fitted_bin=True)
            except ValueError as exc:
                parser.error(str(exc))
        return evaluate(args)
    if args.command == "record":
        record(args)
    else:
        print(json.dumps(policy_stats(args.log), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
