"""Find and verify grasps with resumable, randomized multi-profile exploration."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import fcntl
import json
from math import log2
from multiprocessing import get_context
from pathlib import Path
from zlib import crc32

import numpy as np
from scipy.stats import qmc

from .closed_loop import generate, load_scene, write_json
from .dataset_paths import SELECTED_WORKBENCH
from .grasp_preflight import GuardRejection, InvalidGraspPose, evaluation_parser, plan_scene

from .isaac_worker import IsaacWorker
from .pose_geometry import action_args, action_parameters, grasp_frame


PROFILES = {
    # Keep the calibrated opening as a control. All three use the same
    # load ratings and materials and differ only in named search parameters.
    "130mm": ("relaxed", ("--jaw-collider=stable", "--open-mm=130", "--anchor-radius-mm=20")),
    "115mm": ("wide", ("--jaw-collider=stable", "--open-mm=115", "--anchor-radius-mm=22",
                       "--static-margin-mm=2", "--neighbor-margin-mm=1", "--support-scale=.85",
                       "--arc-compression-mm=7", "--tip-penetration-mm=18")),
    "100mm": ("wide", ("--jaw-collider=stable", "--open-mm=100", "--anchor-radius-mm=22",
                       "--static-margin-mm=1", "--neighbor-margin-mm=0", "--support-scale=.85",
                       "--arc-compression-mm=7", "--tip-penetration-mm=18")),
}
PROFILES_LIST = tuple(PROFILES)
AXES = ("local_x_mm", "local_y_mm", "local_yaw_deg", "world_z_mm", "approach_mm", "local_roll_deg", "local_pitch_deg")
POSE_BOUNDS = ([-65., -60., -90., -10., 5., -27., -27.], [65., 60., 90., 100., 55., 27., 27.])
RETRY_BOUNDS = ([-100., -90., -180., -30., 3., -36., -36.], [100., 90., 180., 125., 65., 36., 36.])


def sample_actions(frame, instance, seed, count, bounds=POSE_BOUNDS):
    """Mix local refinement and a wider low-discrepancy search."""
    generator = qmc.Sobol(9, scramble=True, seed=(seed + crc32(f"{frame}:{instance}".encode())) % 2**32)
    samples = generator.random_base2(int(log2(count)))
    low, high = np.asarray(bounds)
    for point in samples:
        action = low + point[:7] * (high - low)
        if point[7] < .40:
            action[:3] *= [.45, .45, .70]
            action[3] = 12 + point[3] * 45
            action[5:] *= .65
        profile = PROFILES_LIST[int(point[8] * len(PROFILES_LIST))]
        yield tuple(np.round(action, 1)), profile


def seed_actions(known):
    if known:
        yield tuple(known), "130mm"
    for clearance in PROFILES:
        for yaw, z in ((0,20), (30,35), (-30,35), (45,50), (-45,50), (0,45)):
            yield (0, 0, yaw, z, 15, 0, 0), clearance


def candidate_priority(item):
    return (2. * item["known_pose"] + item["support_quality"]
            - .1 * item["allowed_cloud_overlaps"])


def scene_options(profile, common_options, removed):
    mode, options = PROFILES[profile]
    return mode, (*options, *common_options, *(f"--removed-instance={other}" for other in removed))


def analytic_shortlist(folder, instance, seed, samples, shortlist, *, known=None, min_checks=32, focus=(),
                       removed=(), common_options=(), bounds=POSE_BOUNDS):
    decisions = Counter()
    sources = Counter()
    feasible = []
    known = action_parameters(known) if known is not None else None
    parser = evaluation_parser()
    random_actions = list(sample_actions(folder.name, instance, seed, samples, bounds))
    warm = list(seed_actions(known))
    # Interleave local repairs with a new independent stream of global poses.
    retries = [(tuple(x["action"]), x["profile"]) for x in focus]
    refinements = []
    for action, profile in retries:
        for delta in [(-8, 0, 0, -8, -8, 0, 0), (8, 0, 0, 8, -8, 0, 0),
                      (0, -8, -10, 0, -8, 6, 0), (0, 8, 10, 0, -8, -6, 0)]:
            pose = np.clip(np.add(action, delta), *bounds)
            refinements.append((tuple(np.round(pose, 1)), profile))
    actions = dict.fromkeys(retries + warm[:1] + random_actions[:12] + refinements + warm[1:] + random_actions[12:])
    for action, profile in actions:
        mode, options = scene_options(profile, common_options, removed)
        args = parser.parse_args([str(folder), "--instance", str(instance), *action_args(action), *options,
                                  "--guard-mode", mode, "--require-detected-bin", "--preserve-candidate-pose",
                                  "--guard-jaw-path", "--embedded-edges"])
        try:
            plan = plan_scene(args)
        except GuardRejection as exc:
            reason = exc.collision["obstacle"]
            if exc.collision.get("sources"):
                source = exc.collision["sources"][0]
                sources[(exc.collision["phase"], f"semantic={source['semantic']},instance={source['instance']}")] += 1
            else:
                sources[exc.collision["phase"], reason] += 1
            if reason.startswith("Neighbor"):
                reason = "Neighbor"
            if reason.startswith("Wall"):
                reason = "Wall"
            decisions[f"{exc.collision['phase']}:{reason}"] += 1
            continue
        except InvalidGraspPose:
            decisions["unreachable_contact"] += 1
            continue
        decisions["clear"] += 1
        tips = sum(contact["mode"] == "tip" for contact in plan.contacts)
        advances = [1000 * contact["nominal_advance_m"] for contact in plan.contacts]
        support = min(advance / (18 if contact["mode"] == "tip" else 5)
                      for advance, contact in zip(advances, plan.contacts))
        feasible.append(dict(action=action, profile=profile, projected_tips=tips,
                             predicted_advances_mm=advances, support_quality=min(support, 1.),
                             open_cloud=plan.cloud_check["open"],
                             allowed_cloud_overlaps=len(plan.guard_violations),
                             retry_pose=(action, profile) in retries,
                             known_pose=known is not None and tuple(known) == action))
        if sum(decisions.values()) >= min_checks and len(feasible) >= shortlist:
            break
    ranked = sorted(feasible, key=candidate_priority, reverse=True)
    distinct = {}
    for item in ranked:
        distinct.setdefault(item["profile"], item)
    retries = [item for item in ranked if item["retry_pose"]]
    selected = {}
    for item in retries + list(distinct.values()) + ranked:
        selected.setdefault((item["action"], item["profile"]), item)
    selected = list(selected.values())[:shortlist]
    return dict(checked=sum(decisions.values()), decisions=dict(decisions), candidates=selected,
                removed_instances=removed,
                rejection_sources=[dict(phase=phase, source=source, checks=checks)
                                   for (phase, source), checks in sources.most_common(12)])


def learning_reward(trial):
    reward = trial["robust_reward"]
    result = trial.get("result") or {}
    if reward is None or reward > 0 or result.get("success") or trial["status"] != "completed":
        return reward
    if not result.get("engagement_at_close"):
        return reward
    retained = max(0., min(result["bottom_lift_m"] / .05, result["centroid_lift_m"] / .07, 1.))
    return reward + .2 + .55 * retained + .1 * bool(result.get("attachment_active"))


def known_winners(path):
    if path is None:
        return {}
    report = json.loads(path.read_text())
    seen = {}
    for item in report["targets"]:
        key = (item["frame"], item["instance"])
        for method in ("shared", "geometry"):
            candidate = item["metrics"][method]["best_candidate"]
            if candidate is not None:
                raw = json.loads(Path(item["report"]).read_text())
                seen[key] = raw["trials"][candidate]["action_mm_deg"]
                break
    return seen


def contact_retries(item):
    if not item or not Path(item["report"]).is_file():
        return ()
    trials = json.loads(Path(item["report"]).read_text())["trials"]
    candidates = sorted(
        (t for t in trials if t["status"] == "completed" and t["phase"] in PROFILES
         and (t.get("result") or {}).get("engagement_at_close")),
        key=lambda t: min(t["result"]["bottom_lift_m"], t["result"]["centroid_lift_m"]), reverse=True)
    return [dict(action=action_parameters(t["action_mm_deg"]), profile=t["phase"]) for t in candidates[:2]]


def load_target_scene(folder, instance, removed):
    frame, scene = load_scene(folder)
    row = next(r for r in frame["instances"] if r["instance"] == instance)
    if removed:
        _, labels, ids = scene
        keep = ~((labels == 1) & np.isin(ids, removed))
        scene = tuple(values[keep] for values in scene)
    return frame, scene, row


def policy_inputs(model, folder, instance, pending, removed):
    """Encode the candidate set with the same features and priors used in training."""
    import torch
    from .shared_ppo import candidate_features

    frame, scene, row = load_target_scene(folder, instance, removed)
    xyz, labels, ids = scene
    target = xyz[(labels == 1) & (ids == instance)]
    origin, _, _ = grasp_frame(row["corners_m"])
    neighbors = xyz[(labels == 1) & (ids != instance) & (np.max(np.abs(xyz - origin), axis=1) < .37)]
    workspace = frame["workspace"]
    yaw = np.deg2rad(workspace["box_rotation_angle"])
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.array([[c, -s], [s, c]])
    box = workspace["box_size"]
    cx, cy, floor = workspace["center_box_bottom"]
    half = (np.array(box[:2]) + np.array(box[2:4])) / 4
    prepared = generate(row, scene, [x["action"] for x in pending])["candidates"]
    for candidate, plan in zip(prepared, pending):
        candidate["open_jaw_interference"] = plan["open_cloud"]
    features = torch.tensor(np.array([
        candidate_features(item, target, neighbors, floor, np.array([cx, cy]), axes, half, workspace.get("open_side"))
        for item in prepared
    ]), dtype=torch.float32)
    prior = torch.tensor([candidate_priority(item) for item in pending], dtype=torch.float32)
    if not model.extended:
        features = features[:, :27]
    return prepared, features, prior


def select_action(model, folder, instance, pending, seeded_rng, removed):
    """Combine shared PPO scoring with stochastic proposals on every target."""
    import torch

    prepared, features, prior = policy_inputs(model, folder, instance, pending, removed)
    with torch.no_grad():
        distribution = model.distribution(features, prior)
        # Fixed-seed categorical sampling keeps exploration active even when
        # the current policy prefers familiar geometry.
        index = torch.multinomial(distribution.probs, 1, generator=seeded_rng)[0]
        old_log = distribution.log_prob(index)
    return int(index), prepared[int(index)], (features, prior, index, old_log)


def main():
    import torch
    from .shared_ppo import frame_pool, interleave, read_checkpoint, robust_trial, update

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", type=Path, help="Optional PLY root to restrict the set of prepared frames")
    parser.add_argument("--frames", type=Path, default=SELECTED_WORKBENCH / "frames")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--prior-run", type=Path, help="Carry over verified targets and revisit the remaining targets")
    parser.add_argument("--clear-verified-neighbors", action="store_true",
                        help="Rebuild the bin after the prior run's validated lifts in each frame")
    parser.add_argument("--load-rating-scope", choices=("gripper", "jaw"), default="gripper")
    parser.add_argument("--pair-load-cap-n", type=float)
    parser.add_argument("--neighbor-proxy", choices=("cylinder", "observed"), default="cylinder")
    parser.add_argument("--deduplicate-bin-cloud", action="store_true")
    parser.add_argument("--lift-mm", type=float, default=120.)
    parser.add_argument("--lift-hold-steps", type=int, default=60)
    parser.add_argument("--arc-compression-mm", type=float)
    parser.add_argument("--tip-penetration-mm", type=float)
    parser.add_argument("--approach-axis", choices=("vertical", "tool"), default="vertical")
    parser.add_argument("--shape", choices=("cylinder", "elliptic-cylinder"), default="cylinder")
    parser.add_argument("--wide-pose-range", action="store_true", help="Search larger offsets and angles on retries")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--shortlist", type=int, default=6)
    parser.add_argument("--tries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--min-checks", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--frame", help="Select one preprocessed capture by its timestamp")
    parser.add_argument("--instance", type=int, help="Select one target within --frame")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate a frozen policy without optimizer updates")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true", help="Re-run incomplete targets with runtime errors on resume")
    args = parser.parse_args()
    if args.samples < 8 or args.samples & (args.samples - 1) or min(args.workers, args.shortlist, args.tries) < 1:
        parser.error("Use a power of two sample count and positive shortlist, attempts and worker counts")
    if args.clear_verified_neighbors and args.prior_run is None:
        parser.error("--clear-verified-neighbors requires --prior-run")
    if args.instance is not None and args.frame is None:
        parser.error("--instance requires --frame")
    if args.retry_errors and not args.resume:
        parser.error("--retry-errors requires --resume")
    if not np.isfinite(args.lift_mm) or args.lift_mm <= 0:
        parser.error("--lift-mm requires a positive finite distance")
    if args.lift_hold_steps < 1:
        parser.error("--lift-hold-steps requires at least one simulation step")
    for flag, value in (("--arc-compression-mm", args.arc_compression_mm), ("--tip-penetration-mm", args.tip_penetration_mm)):
        if value is not None and (not np.isfinite(value) or value < 0):
            parser.error(f"{flag} requires a nonnegative finite distance")
    if args.pair_load_cap_n is not None and (not np.isfinite(args.pair_load_cap_n) or args.pair_load_cap_n <= 0):
        parser.error("--pair-load-cap-n requires a positive finite load")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=args.resume)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, torch, frame_pool, interleave, read_checkpoint, robust_trial, update)


def run(args, torch, frame_pool, interleave, read_checkpoint, robust_trial, update):
    checkpoint, model = read_checkpoint(args.checkpoint)
    targets = interleave(frame_pool(args.data, args.frames.resolve()), args.seed)
    targets = [(folder, instance) for folder, instance in targets
               if (args.frame is None or folder.name == args.frame)
               and (args.instance is None or instance == args.instance)][:args.limit]
    if not targets:
        raise ValueError("The screened dataset has no simulation targets")
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    base = known_winners(args.baseline)
    path = args.out / "coverage.json"
    state_path = args.out / "checkpoint.pt"
    previous_run = json.loads(args.prior_run.read_text()) if args.prior_run else {}
    if args.pair_load_cap_n is not None and previous_run:
        if previous_run.get("config", {}).get("pair_load_cap_n") != args.pair_load_cap_n:
            raise ValueError("Use capacity_recheck.py to validate earlier grasps under the new paired holding limit")
    previous = previous_run.get("targets", {})
    lifted_in_frame = defaultdict(list)
    if args.clear_verified_neighbors:
        for prior_target in previous.values():
            if prior_target["best_sim_candidate"] is not None:
                lifted_in_frame[prior_target["frame"]].append(prior_target["instance"])
    config = dict(samples=args.samples, shortlist=args.shortlist, tries=args.tries, seed=args.seed,
                  min_checks=args.min_checks,
                  planned=len(targets), initial_model=str(args.checkpoint.resolve()),
                  profile_names=PROFILES_LIST, action_order=AXES)
    if args.prior_run:
        config["prior_run"] = str(args.prior_run.resolve())
    if args.load_rating_scope != "gripper":
        config["load_rating_scope"] = args.load_rating_scope
    if args.neighbor_proxy != "cylinder":
        config["neighbor_proxy"] = args.neighbor_proxy
    if args.deduplicate_bin_cloud:
        config["deduplicate_bin_cloud"] = True
    if args.lift_mm != 120.:
        config["lift_mm"] = args.lift_mm
    if args.approach_axis != "vertical":
        config["approach_axis"] = args.approach_axis
    common_options = (f"--neighbor-proxy={args.neighbor_proxy}", f"--lift-mm={args.lift_mm}",
                      f"--approach-axis={args.approach_axis}", f"--load-rating-scope={args.load_rating_scope}",
                      f"--shape={args.shape}")
    for name, value, default in (("lift_hold_steps", args.lift_hold_steps, 60),
                                 ("arc_compression_mm", args.arc_compression_mm, None),
                                 ("tip_penetration_mm", args.tip_penetration_mm, None)):
        if value != default:
            config[name] = value
            common_options = (*common_options, f"--{name.replace('_', '-')}={value}")
    if args.shape != "cylinder":
        config["shape"] = args.shape
    if args.pair_load_cap_n is not None:
        config["pair_load_cap_n"] = args.pair_load_cap_n
        common_options = (*common_options, f"--pair-load-cap-n={args.pair_load_cap_n}")
    if args.deduplicate_bin_cloud:
        common_options = (*common_options, "--deduplicate-bin-cloud")
    bounds = RETRY_BOUNDS if args.wide_pose_range else POSE_BOUNDS
    if args.wide_pose_range:
        config["pose_bounds"] = bounds
    if args.clear_verified_neighbors:
        config["clear_verified_neighbors"] = True
    if args.frame is not None:
        config.update(frame=args.frame, instance=args.instance)
    if args.eval_only:
        config["eval_only"] = True
    errors_to_retry = set()
    if args.resume:
        report = json.loads(path.read_text())
        if report["config"] != json.loads(json.dumps(config)):
            raise ValueError("Resume requires the same candidate budgets and scene scope")
        if state_path.is_file():
            saved, model = read_checkpoint(state_path)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            optimizer.load_state_dict(saved["optimizer"])
        if args.retry_errors:
            errors_to_retry = {key for key, item in report["targets"].items()
                               if item["best_sim_candidate"] is None and set(item["statuses"]) & {"error", "timeout"}}
            report["targets"] = {
                key: item for key, item in report["targets"].items() if key not in errors_to_retry
            }
    else:
        report = dict(config=config, status="running", targets={}, updates=[])
        for folder, instance in targets:
            key = f"{folder.name}/{instance}"
            if key in previous and previous[key]["best_sim_candidate"] is not None:
                report["targets"][key] = dict(previous[key], carried_forward=True)

    counts = Counter()
    for item in report["targets"].values():
        count_outcome(counts, item)

    def save(status):
        report["status"] = status
        report["counts"] = dict(counts)
        write_json(path, report)

    def train_pending():
        if len(pending_update) < 2:
            return
        update(model, optimizer, pending_update)
        report["updates"].append(dict(samples=len(pending_update)))
        pending_update.clear()
        tmp = state_path.with_suffix(".tmp")
        torch.save(dict(checkpoint, policy=model.state_dict(), optimizer=optimizer.state_dict()), tmp)
        tmp.replace(state_path)

    pending_update = []
    save("running")
    with (closing(IsaacWorker(args.out / "worker.log")) as worker,
          ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool):
        futures = {}
        queued = sorted(targets, key=lambda target: f"{target[0].name}/{target[1]}" not in errors_to_retry)
        for folder, instance in queued:
            key = f"{folder.name}/{instance}"
            if key not in report["targets"]:
                futures[pool.submit(analytic_shortlist, folder, instance, args.seed, args.samples, args.shortlist,
                                    known=base.get((folder.name, instance)), min_checks=args.min_checks,
                                    focus=contact_retries(previous.get(key)),
                                    removed=tuple(sorted(lifted_in_frame[folder.name])),
                                    common_options=common_options, bounds=bounds)] = folder, instance, key
        for future in as_completed(futures):
            if (args.out / "STOP").exists():
                for job in futures:
                    job.cancel()
                train_pending()
                save("stopped")
                return
            key, item, samples = rollout_target(args, torch, model, checkpoint, worker, robust_trial, common_options,
                                                *futures[future], future.result())
            pending_update.extend(samples)
            report["targets"][key] = item
            count_outcome(counts, item)
            save("running")
            print(f"Coverage {counts['evaluated']}/{len(targets)}: {key}, {item['checked']} checks, "
                  f"{item['attempts']} attempts, verified={item['best_sim_candidate'] is not None}", flush=True)
            if len(pending_update) >= 12:
                train_pending()
    train_pending()
    save("completed")
    print(json.dumps(counts, ensure_ascii=False), flush=True)


def rollout_target(args, torch, model, checkpoint, worker, robust_trial, common_options, folder, instance, key, item):
    available = list(item["candidates"])
    records = []
    samples = []
    verified = None
    out = args.out / folder.name / str(instance)
    out.mkdir(parents=True, exist_ok=True)
    seeded_rng = torch.Generator().manual_seed(args.seed + crc32(key.encode()))
    attempts = 0
    holdout = folder.parent.name == checkpoint["holdout_date"]
    removed = item["removed_instances"]
    while available and attempts < args.tries:
        controls = [i for i, x in enumerate(available) if x["known_pose"] or x.get("retry_pose")]
        if attempts == 0 and controls:
            # Recheck an existing pose without treating it as an on-policy action.
            chosen = controls[0]
            _, scene, row = load_target_scene(folder, instance, removed)
            candidate = generate(row, scene, [available[chosen]["action"]])["candidates"][0]
            sample = None
        else:
            chosen, candidate, sample = select_action(model, folder, instance, available, seeded_rng, removed)
        plan = available.pop(chosen)
        mode, options = scene_options(plan["profile"], common_options, removed)
        result = robust_trial(worker, folder, instance, candidate, checkpoint["friction"], out,
                              records, plan["profile"], mode, options)
        attempts += 1
        reward = result["robust_reward"]
        result["learning_reward"] = learning_reward(result)
        if sample is not None and not (holdout or args.eval_only) and result["learning_reward"] is not None:
            samples.append((*sample, torch.tensor(result["learning_reward"], dtype=torch.float32)))
        if reward is not None and reward > 0:
            verified = result["candidate_id"]
            break
    item.update(frame=folder.name, instance=instance, heldout=holdout, attempts=attempts,
                best_sim_candidate=verified,
                nominal_lift=any((t.get("result") or {}).get("success") for t in records),
                statuses=dict(Counter(t["status"] for t in records)),
                report=str(out / "coverage_trial.json"))
    write_json(out / "coverage_trial.json", dict(item, trials=records))
    return key, item, samples


def count_outcome(counts, item):
    counts["evaluated"] += 1
    counts["guard_clear"] += bool(item["candidates"])
    counts["nominal_lift"] += item["nominal_lift"]
    counts["verified"] += item["best_sim_candidate"] is not None
    counts["verified_after_removal"] += item["best_sim_candidate"] is not None and bool(item.get("removed_instances"))
    counts["analytic_checks"] += item["checked"]
    counts["simulated"] += item["statuses"].get("completed", 0)


if __name__ == "__main__":
    main()
