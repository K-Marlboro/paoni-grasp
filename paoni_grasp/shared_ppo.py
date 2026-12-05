"""Train one point-cloud-conditioned grasp policy across frames."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
import fcntl
from functools import lru_cache
from itertools import product
import json
from math import ceil
from multiprocessing import get_context
from pathlib import Path
import random
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .closed_loop import (CONTACT_MODEL, CRESCENT_PROFILE, EMBEDDING_MODEL, generate, load_scene,
                         simulate_candidate, simulation_reward, trial_status, workspace_source, write_json)
from .dataset_paths import SELECTED_WORKBENCH
from .grasp_preflight import preflight
from .guard_policy import GUARD_MODES, cloud_allowed, interference_penalty
from .isaac_worker import IsaacWorker
from .pose_geometry import action_parameters, grasp_frame


POLICY_VERSION = 1
FEATURES = 27
MOTION_FEATURES = FEATURES + 3


def candidate_actions():
    # Offsets are local X/Y and yaw, plus a vertical offset in the robot base.
    planar = ((-15, 0), (15, 0), (0, -15), (0, 15), (-35, -15), (-35, 15), (35, -15), (35, 15))
    actions = [(0, 0, 0, 0)]
    actions.extend((0, 0, yaw, z) for z, yaw in product((20, 35, 10, 50), (0, -10, 10, -20, 20, -35, 35, -45, 45)))
    actions.extend((x, y, yaw, z) for (x, y), yaw, z in product(planar, (-45, -20, 0, 20, 45), (20, 35)))
    return actions


ACTIONS = candidate_actions()


def motion_actions():
    """Keep the original poses and expand descent, tilt and wider yaw together."""
    actions = [(*pose, descent, 0, 0) for pose, descent in product(ACTIONS, (20, 5, 35, 50))]
    tilt = ((-12, 0), (12, 0), (0, -12), (0, 12), (-10, -10), (10, 10))
    actions += [(0, 0, yaw, z, descent, roll, pitch)
                for yaw, z, descent, (roll, pitch) in product((0, -25, 25, -50, 50), (20, 35, 50), (5, 20), tilt)]
    actions += [(dx, dy, yaw, z, 10, roll, pitch)
                for (dx, dy), yaw, z, (roll, pitch) in product(
                    ((-25, 0), (25, 0), (0, -25), (0, 25)), (-45, 0, 45), (25, 45), tilt[:4])]
    return list(dict.fromkeys(actions))


MOTION_ACTIONS = motion_actions()


def scene_is_usable(frame):
    return workspace_source(frame) == "point_cloud" and not frame["alignment"]["workspace_mismatch"]


def target_is_usable(row):
    return row["status"] == "available" and row.get("alignment", {}).get("status") == "ok"


def candidate_features(candidate, target, neighbors, floor, bin_center, bin_axes, bin_half, open_side):
    origin, axes, offset = grasp_frame(candidate["corners_m"])
    center = origin + offset
    local = (target - center) @ axes
    low, high = np.quantile(local, [.02, .98], axis=0)
    base_axes = (axes.T @ [0., 0., 1.])
    local_neighbors = (neighbors - center) @ axes
    distances = []
    for side in (-1, 1):
        mask = ((side * local_neighbors[:, 1] >= 0.) & (abs(local_neighbors[:, 0]) <= .12)
                & (abs(local_neighbors[:, 2]) <= .15))
        distances.append(min(.35, abs(local_neighbors[mask, 1]).min()) if mask.any() else .35)
    bin_point = bin_axes.T @ (center[:2] - bin_center)
    wall_distances = np.r_[bin_half - bin_point, bin_half + bin_point]
    if open_side == "x_minus":
        wall_distances[2] = .45
    xyz = np.r_[low, high] / .15
    contact = candidate["open_jaw_interference"]
    params = action_parameters(candidate["action_mm_deg"])
    action = np.array(params[:4]) / [35, 35, 60, 60]
    features = np.r_[xyz, base_axes, distances[0] / .35, distances[1] / .35,
                     wall_distances / .35, (center[2] - floor) / .35,
                     (center[2] - np.min(target[:, 2])) / .2,
                     action, contact["voxels"] / 105, contact["max_depth_m"] / .013,
                     candidate["target_patch_points"] / len(target),
                     candidate["target_overlap_points"] / len(target),
                     len(neighbors) / max(1, len(target)), (candidate["patch_width_mm"] or 0.) / 250]
    if len(candidate["action_mm_deg"]) > 4:
        descent, roll, pitch = params[4:]
        features = np.r_[features, (descent - 20.) / 30., roll / 12., pitch / 12.]
    return np.clip(features, -4, 4)


@lru_cache(maxsize=12)
def load_target(folder, instance, extended=False, guard_mode="strict"):
    frame, scene = load_scene(folder)
    if not scene_is_usable(frame):
        raise ValueError(f"No aligned fitted bin in {folder}")
    row = next((row for row in frame["instances"] if row["instance"] == instance and target_is_usable(row)), None)
    if row is None:
        raise ValueError(f"No usable target {instance} in {folder}")
    xyz, labels, ids = scene
    mask = (labels == 1) & (ids == instance)
    target = xyz[mask]
    origin, _, _ = grasp_frame(row["corners_m"])
    nearby = np.max(np.abs(xyz - origin), axis=1) < .37
    neighbors = xyz[(labels == 1) & ~mask & nearby]
    workspace = frame["workspace"]
    yaw = np.deg2rad(workspace["box_rotation_angle"])
    c, s = np.cos(yaw), np.sin(yaw)
    bin_axes = np.array([[c, -s], [s, c]])
    box = workspace["box_size"]
    cx, cy, floor = workspace["center_box_bottom"]
    bin_half = (np.array(box[:2]) + np.array(box[2:4])) / 4
    actions = MOTION_ACTIONS if extended else ACTIONS
    candidates = [p for p in generate(row, scene, actions)["candidates"]
                  if p["pose_alignment_passed"] and p["target_patch_points"] >= 10
                  and cloud_allowed(p["open_jaw_interference"], guard_mode)]
    features = np.array([candidate_features(p, target, neighbors, floor, np.array([cx, cy]), bin_axes,
                                             bin_half, workspace.get("open_side"))
                         for p in candidates], dtype=np.float32).reshape(-1, MOTION_FEATURES if extended else FEATURES)
    # Prior based on clearance and small motion, shared with the geometry-only baseline.
    prior = np.array([-.75 * p["open_jaw_interference"]["voxels"] / 105
                      -.35 * (abs(p["action_mm_deg"][0]) + abs(p["action_mm_deg"][1])) / 35
                      -.25 * abs(p["action_mm_deg"][2]) / 60
                      -.45 * abs(p["action_mm_deg"][3] - 20) / 35
                      for p in candidates], dtype=np.float32)
    return candidates, torch.from_numpy(features), torch.from_numpy(prior)


class SharedPolicy(nn.Module):
    def __init__(self, extended=False):
        super().__init__()
        self.extended = extended
        features = MOTION_FEATURES if extended else FEATURES
        self.actor = nn.Sequential(nn.Linear(features, 48), nn.Tanh(), nn.Linear(48, 1))
        self.critic = nn.Sequential(nn.Linear(features, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self, features, prior):
        return Categorical(logits=prior + self.actor(features).squeeze(-1))

    def value(self, features):
        return self.critic(features.mean(dim=0)).squeeze(-1)


def update(policy, optimizer, samples):
    def stack(values):
        return torch.stack(list(values))

    obs, priors, actions, logs, rewards = zip(*samples)
    old_logs, returns = stack(logs), stack(rewards)
    with torch.no_grad():
        advantage = returns - stack(policy.value(features) for features in obs)
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
    for _ in range(4):
        distributions = [policy.distribution(features, prior) for features, prior in zip(obs, priors)]
        ratio = (stack(dist.log_prob(action) for dist, action in zip(distributions, actions)) - old_logs).exp()
        objective = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
        values = stack(policy.value(features) for features in obs)
        entropy = stack(dist.entropy() for dist in distributions).mean()
        loss = -objective.mean() + .5 * (values - returns).square().mean() - .01 * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), .5)
        optimizer.step()


def trial(worker, folder, instance, candidate, friction, out, records, phase, guard_mode="strict", options=()):
    candidate = dict(candidate, id=len(records))
    info = simulate_candidate(folder, instance, candidate, "embedded", friction, out,
                              guard_path=True, launcher=worker, guard_mode=guard_mode, options=options)
    status = trial_status(info)
    result = info["result"]
    raw_reward = (-2. if status.startswith("blocked_") else simulation_reward(result)
                  if status == "completed" and result.get("jaw_path_check") else None)
    penalty = interference_penalty((result or {}).get("guard_violations", []), guard_mode)
    reward = None if raw_reward is None else raw_reward - penalty
    info.update(status=status, reward=reward, lift_reward=raw_reward, interference_penalty=penalty,
                guard_mode=guard_mode, phase=phase, friction=friction,
                action_mm_deg=candidate["action_mm_deg"], proposed_pose=candidate["proposed_pose"])
    records.append(info)
    write_json(out / "trials.json", records)
    return info


def robust_trial(worker, folder, instance, candidate, friction, out, records, phase, guard_mode="strict", options=()):
    nominal = trial(worker, folder, instance, candidate, friction, out, records, phase, guard_mode, options)
    reward = nominal["reward"]
    if reward is not None and reward > 0.:
        lower = trial(worker, folder, instance, candidate, friction * .9, out, records, phase + "_low_friction", guard_mode, options)
        nominal["verification_id"] = lower["candidate_id"]
        reward = min(reward, lower["reward"]) if lower["reward"] is not None else None
    nominal["robust_reward"] = reward
    write_json(out / "trials.json", records)
    return nominal


def frame_pool(data, frames, audit=None):
    pool = {}
    folders = (sorted(path.parent for path in frames.glob("*/*/mud_poses.json")) if data is None else
               [frames / raw.parents[1].name / raw.stem for raw in sorted(data.glob("*/colored_points/*.ply"))])
    for folder in folders:
        key = str(folder.relative_to(frames))
        if not all((folder / name).is_file() for name in ("mud_poses.json", "scene.npz")):
            if audit is not None:
                audit[key] = dict(status="missing_preprocessed_frame", targets=0, instances={})
            continue
        frame, _ = load_scene(folder)
        usable = scene_is_usable(frame)
        rows = sorted((r for r in frame["instances"] if target_is_usable(r)), key=lambda r: r.get("rank") or float("inf"))
        if audit is not None:
            audit[key] = dict(status="ready" if usable else "unusable_frame", targets=len(rows) if usable else 0,
                              instances=dict(Counter(r["status"] for r in frame["instances"])))
        if usable and rows:
            pool[folder] = [r["instance"] for r in rows]
    return pool


def interleave(pool, seed):
    keys = sorted(pool)
    random.Random(seed).shuffle(keys)
    return [(folder, pool[folder][rank]) for rank in range(max(map(len, pool.values()), default=0))
            for folder in keys if len(pool[folder]) > rank]


def read_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["version"], saved["contact_model"], saved["embedding_model"]) != (POLICY_VERSION, CONTACT_MODEL, EMBEDDING_MODEL):
        raise ValueError("Shared checkpoint uses a different observation format or simulator model")
    policy = SharedPolicy(extended=saved.get("extended", False))
    policy.load_state_dict(saved["policy"])
    return saved, policy


def model_path(workbench):
    return workbench / f"shared_ppo_{CONTACT_MODEL.rsplit('_', 1)[-1]}" / "checkpoint.pt"


def guarded_sample_indices(folder, instance, candidates, prior, limit, pool, guard_mode):
    """Screen a spread of wrist tilts before choosing a physics-training action."""
    by_tilt = defaultdict(list)
    ranked = distinct_poses_first(np.argsort(-prior.numpy(), kind="stable"), candidates)
    for index in ranked:
        action = action_parameters(candidates[int(index)]["action_mm_deg"])
        by_tilt[action[5:]].append(int(index))
    depth = max(map(len, by_tilt.values()), default=0)
    sampled = [group[i] for i in range(depth) for group in by_tilt.values() if i < len(group)][:limit]
    checks = {index: pool.submit(preflight, folder, instance, candidates[index]["action_mm_deg"], guard_mode)
              for index in sampled}
    return [index for index in sampled if checks[index].result() is None]


def train(args, worker, preflight_pool=None):
    pool = frame_pool(args.data, args.frames)
    train_pool = {path: ids for path, ids in pool.items() if path.parent.name != args.holdout_date}
    test_pool = {path: ids for path, ids in pool.items() if path.parent.name == args.holdout_date}
    train_targets, test_targets = interleave(train_pool, args.seed), interleave(test_pool, args.seed)
    if len(train_pool) < 2 or not test_targets:
        raise ValueError("Training needs multiple usable frames and a separate holdout date")
    targets = train_targets[:args.train_targets]
    if len({folder for folder, _ in targets}) < 2:
        raise ValueError("The training limit must cover multiple frames")
    checkpoint = args.out / "checkpoint.pt"
    progress_path = args.out / "progress.json"
    signature = dict(version=POLICY_VERSION, contact_model=CONTACT_MODEL, embedding_model=EMBEDDING_MODEL,
                     data=str(args.data), frames=str(args.frames), holdout_date=args.holdout_date,
                     seed=args.seed, friction=args.friction, extended=args.extended)
    torch.manual_seed(args.seed)
    if args.resume:
        saved, policy = read_checkpoint(checkpoint)
        if any(saved.get(key, False if key == "extended" else None) != value for key, value in signature.items()):
            raise ValueError("Resume requires the same data, holdout date, seed and material parameters")
        history = saved["history"]
    else:
        if checkpoint.exists():
            raise ValueError(f"Existing checkpoint at {checkpoint}; use --resume or a new output directory")
        policy, history = SharedPolicy(extended=args.extended), []
        if args.init_from:
            previous, base_policy = read_checkpoint(args.init_from)
            if (not args.extended or base_policy.extended or previous["holdout_date"] != args.holdout_date
                    or previous["friction"] != args.friction):
                raise ValueError("Initialize expanded motion from a compatible original policy split")
            prior = dict(base_policy.state_dict())
            prior["actor.0.weight"] = torch.nn.functional.pad(prior["actor.0.weight"], (0, 3))
            prior["critic.0.weight"] = torch.nn.functional.pad(prior["critic.0.weight"], (0, 3))
            policy.load_state_dict(prior)
    optimizer = torch.optim.Adam(policy.parameters(), lr=.002)
    if args.resume:
        optimizer.load_state_dict(saved["optimizer"])
    tested = defaultdict(set)
    for entry in history:
        log = Path(entry["directory"]) / "trials.json"
        if not log.is_file():
            continue
        old_trials = json.loads(log.read_text())
        for case in entry["contexts"]:
            previous = old_trials[case["trial_id"]]
            if previous["robust_reward"] is not None:
                tested[(case["frame"], case["instance"])].add(tuple(previous["action_mm_deg"]))
    stop = args.out / "STOP"
    guarded = {}
    status = "running"

    def progress():
        write_json(progress_path, dict(status=status, config=signature,
                                      eligible_train_targets=len(train_targets), eligible_holdout_targets=len(test_targets),
                                      selected_train_targets=len(targets), guard_mode=args.guard_mode, updates=history))

    progress()
    updates = args.updates if args.updates is not None else ceil(len(targets) / args.batch_size)
    for _ in range(updates):
        index = len(history) + 1
        torch.manual_seed(args.seed + index)
        # Cycle through every scene before moving into another pass. Preserve
        # sampling across frames within each optimizer update.
        visits = sum(item["visited"] for item in history)
        run = args.out / f"update_{index:04d}"
        if run.exists():
            # An interrupted update leaves its trials available for inspection.
            run = run.with_name(f"{run.name}_{uuid4().hex[:8]}")
        run.mkdir()
        samples, records, seen = [], [], []
        rejected = 0
        while len(samples) < args.batch_size and len(seen) + rejected < args.batch_size + len(targets):
            if stop.exists():
                break
            folder, instance = targets[(visits + len(seen) + rejected) % len(targets)]
            candidates, features, prior = load_target(folder, instance, policy.extended, args.guard_mode)
            if not candidates:
                rejected += 1
                continue
            key = (folder, instance)
            if preflight_pool is not None and key not in guarded:
                guarded[key] = guarded_sample_indices(folder, instance, candidates, prior,
                                                      args.guard_budget, preflight_pool, args.guard_mode)
            eligible = guarded.get(key, range(len(candidates)))
            if not eligible:
                rejected += 1
                continue
            attempted = tested[(folder.name, instance)]
            available = [i for i in eligible if tuple(candidates[i]["action_mm_deg"]) not in attempted]
            if not available:
                attempted.clear()
                available = list(eligible)
            observations, candidate_prior = features[available], prior[available]
            with torch.no_grad():
                distribution = policy.distribution(observations, candidate_prior)
                action = distribution.sample()
                old_log = distribution.log_prob(action)
            candidate = candidates[available[int(action)]]
            result = robust_trial(worker, folder, instance, candidate, args.friction, run, records,
                                  f"train_{folder.name}_{instance}", args.guard_mode)
            seen.append(dict(frame=folder.name, instance=instance, trial_id=result["candidate_id"]))
            reward = result["robust_reward"]
            if reward is not None:
                attempted.add(tuple(candidate["action_mm_deg"]))
                samples.append((observations, candidate_prior, action, old_log, torch.tensor(reward, dtype=torch.float32)))
        if len(samples) < 2:
            status = "stopped" if stop.exists() else "insufficient_valid_rollouts"
            progress()
            return int(status == "insufficient_valid_rollouts")
        update(policy, optimizer, samples)
        rewards = [float(sample[-1]) for sample in samples]
        entry = dict(index=index, mean_reward=float(np.mean(rewards)), successful=sum(r > 0 for r in rewards),
                     rollouts=len(rewards), visited=len(seen) + rejected, contexts=seen, directory=str(run),
                     guard_budget=args.guard_budget, guard_mode=args.guard_mode)
        history.append(entry)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(signature, policy=policy.state_dict(), optimizer=optimizer.state_dict(), history=history), tmp)
        tmp.replace(checkpoint)
        progress()
        print(f"Shared PPO update {index}: {len(rewards)} rewards across {len({item['frame'] for item in seen})} frames, "
              f"{entry['successful']} robust lifts", flush=True)
        if stop.exists():
            status = "stopped"
            progress()
            return 0
    status = "completed"
    progress()
    return 0


def distinct_poses_first(ranking, candidates):
    """Explore different wrist poses before changing only the approach start."""
    first, alternate = [], []
    seen = set()
    for index in ranking:
        params = action_parameters(candidates[int(index)]["action_mm_deg"])
        wrist_pose = (*params[:4], *params[5:])
        if wrist_pose in seen:
            alternate.append(index)
        else:
            seen.add(wrist_pose)
            first.append(index)
    return first + alternate


def evaluate_target(worker, policy, folder, instance, friction, top_k, out, compare=False,
                    stop_on_success=False, preflight_pool=None, physical_limit=None, guard_mode="strict"):
    out.mkdir(parents=True, exist_ok=False)
    candidates, features, prior = load_target(folder, instance, policy.extended, guard_mode)
    records = []
    sequences = {"shared": [], **({"geometry": []} if compare else {})}
    measured = {}
    if candidates:
        with torch.no_grad():
            scores = (prior + policy.actor(features).squeeze(-1)).tolist()
        rankings = {"shared": np.argsort(-np.array(scores), kind="stable")}
        if compare:
            rankings["geometry"] = np.argsort(-prior.numpy(), kind="stable")
        if policy.extended:
            rankings = {name: distinct_poses_first(order, candidates) for name, order in rankings.items()}
        checked = {}
        if preflight_pool is not None:
            indices = dict.fromkeys(int(i) for ranking in rankings.values() for i in ranking[:top_k])
            checked = {i: preflight_pool.submit(preflight, folder, instance, candidates[i]["action_mm_deg"], guard_mode)
                       for i in indices}
        for name, ranking in rankings.items():
            sequence = []
            physical = 0
            for index in ranking[:top_k]:
                index = int(index)
                if index not in measured:
                    candidate = candidates[index]
                    rejection = None
                    if index in checked:
                        try:
                            rejection = checked[index].result()
                        except (OSError, ValueError, RuntimeError):
                            # Use the simulator's own guard if the parallel check fails.
                            pass
                    if rejection is None:
                        measured[index] = robust_trial(worker, folder, instance, candidate, friction, out, records, name, guard_mode)
                    else:
                        status, collision = rejection
                        info = dict(candidate_id=len(records), status=status, result=None, collision=collision,
                                    trace=None, scene=None, reward=-2., robust_reward=-2., phase=name,
                                    friction=friction, action_mm_deg=candidate["action_mm_deg"], guard_mode=guard_mode,
                                    proposed_pose=candidate["proposed_pose"], checked_by="analytic_preflight")
                        records.append(info)
                        measured[index] = info
                        write_json(out / "trials.json", records)
                outcome = measured[index]
                sequence.append(outcome["candidate_id"])
                physical += outcome["status"] == "completed"
                if stop_on_success and (outcome["robust_reward"] or 0.) > 0.:
                    break
                if physical_limit is not None and physical >= physical_limit:
                    break
            sequences[name] = sequence
    metrics = {}
    for name, sequence in sequences.items():
        passed = [i for i in sequence if (records[i]["robust_reward"] or 0.) > 0.]
        metrics[name] = dict(first_passed=bool(passed and sequence[0] in passed), any_passed=bool(passed),
                             best_candidate=max(passed, key=lambda i: records[i]["robust_reward"], default=None))
    summary = dict(contact_model=CONTACT_MODEL, jaw_profile=CRESCENT_PROFILE, embedding_model=EMBEDDING_MODEL,
                   frame=folder.name, frame_directory=str(folder), selected_instance=instance,
                   arc_effective_friction=friction, simulation_mode="embedded",
                   best_sim_candidate=metrics.get("shared", {}).get("best_candidate"),
                   workspace=json.loads((folder / "mud_poses.json").read_text())["workspace"],
                   planning_candidates=len(candidates), extended_motion=policy.extended,
                   planning_budget=top_k, physical_limit=physical_limit, guard_mode=guard_mode, strategies=metrics,
                   trial_sequences=sequences, trials=records, execution_authorized=False)
    write_json(out / "shared_grasp.json", summary)
    return summary



def validate(args, saved, policy):
    audit = {}
    pool = frame_pool(args.data, args.frames.resolve(), audit)
    if not args.all_frames:
        pool = {path: ids for path, ids in pool.items() if path.parent.name == saved["holdout_date"]}
        audit = {key: frame for key, frame in audit.items() if key.split("/")[0] == saved["holdout_date"]}
    targets = interleave(pool, saved["seed"])[:args.targets]
    if not targets:
        raise ValueError("No usable targets in the selected evaluation scope")

    args.out.mkdir(exist_ok=args.resume)
    evaluated_checkpoint = args.out / "checkpoint.pt"
    path = args.out / "validation.json"
    config = dict(holdout_date=saved["holdout_date"], checkpoint=str(evaluated_checkpoint),
                  checkpoint_update=len(saved["history"]), top_k=args.top_k,
                  all_frames=args.all_frames, target_limit=args.targets, frames_root=str(args.frames.resolve()),
                  data_root=str(args.data.resolve()) if args.data else None, guard_mode=args.guard_mode)
    if args.resume:
        summary = json.loads(path.read_text())
        if any(summary.get(key, "strict" if key == "guard_mode" else None) != value for key, value in config.items()):
            raise ValueError("Resume requires the same evaluation scope and candidate budget")
        results = summary["targets"]
    else:
        torch.save(saved, evaluated_checkpoint)
        results = []
    trained = {x["frame"] for update in saved["history"] for x in update["contexts"]}
    completed = {(item["frame"], item["instance"]) for item in results}
    counts = Counter()
    partitions = defaultdict(Counter)

    def accumulate(item):
        group = partitions[item["partition"]]
        group["evaluated"] += 1
        group["physical_attempts"] += item["physical_attempts"]
        group["guard_rejections"] += item["guard_rejections"]
        for name, metrics in item["metrics"].items():
            for key, passed in (("first", metrics["first_passed"]), ("any", metrics["any_passed"])):
                counts[name + "_" + key] += int(passed)
                group[name + "_" + key] += int(passed)

    for item in results:
        accumulate(item)

    def save(status):
        write_json(path, dict(config, status=status, evaluated=len(results), planned_targets=len(targets),
                              dataset_count=len(audit), datasets=audit, counts=dict(counts),
                              partitions={key: dict(value) for key, value in partitions.items()}, targets=results))

    save("running")
    with (closing(IsaacWorker(args.out / "worker.log")) as worker,
          ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as preflight_pool):
        for folder, instance in targets:
            if (args.out / "STOP").exists():
                save("stopped")
                return
            if (folder.name, instance) in completed:
                continue
            out = args.out / folder.name / str(instance)
            if out.exists():
                out = out.with_name(f"{out.name}_{uuid4().hex[:8]}")
            result = evaluate_target(worker, policy, folder, instance, saved["friction"], args.top_k, out,
                                     compare=True, preflight_pool=preflight_pool, guard_mode=args.guard_mode)
            partition = ("heldout_date" if folder.parent.name == saved["holdout_date"]
                         else "seen_in_training" if folder.name in trained else "unseen_same_period")
            item = dict(frame=folder.name, instance=instance, partition=partition, metrics=result["strategies"],
                        physical_attempts=sum(t["status"] == "completed" for t in result["trials"]),
                        guard_rejections=sum(t["status"].startswith("blocked_") for t in result["trials"]),
                        report=str(out / "shared_grasp.json"))
            results.append(item)
            accumulate(item)
            save("running")
            print(f"Evaluated {len(results)}/{len(targets)}: {folder.name} mud {instance}", flush=True)
    save("completed")
    print(json.dumps(dict(counts=counts, evaluated=len(results)), ensure_ascii=False), flush=True)

def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    validation = sub.add_parser("validate")
    probe = sub.add_parser("probe")
    for command in (training, validation, probe):
        command.add_argument("--guard-mode", choices=GUARD_MODES, default="strict")
    for command in (training, validation):
        command.add_argument("--data", type=Path, help="Optional PLY root to restrict the set of prepared frames")
        command.add_argument("--frames", type=Path, default=SELECTED_WORKBENCH / "frames")
    training.add_argument("--out", type=Path, default=model_path(SELECTED_WORKBENCH).parent)
    for command in (validation, probe):
        command.add_argument("--out", required=True, type=Path)
    for command in (validation, probe):
        command.add_argument("--checkpoint", required=True, type=Path)
        command.add_argument("--top-k", default=12 if command is probe else 3, type=int)
    training.add_argument("--holdout-date", default="2026-08-23")
    training.add_argument("--train-targets", type=int)
    training.add_argument("--batch-size", default=8, type=int)
    training.add_argument("--updates", type=int, help="更新轮数，默认覆盖所有选定训练目标一次")
    training.add_argument("--seed", default=7, type=int)
    training.add_argument("--guard-budget", type=int, default=0,
                          help="每个目标先在 CPU 检查一个多姿态候选子集，再让 PPO 采样可试抓动作")
    training.add_argument("--friction", default=1.6, type=float)
    training.add_argument("--expanded-motion", dest="extended", action="store_true",
                          help="加入不同下降距离、滚转和俯仰的候选")
    start = training.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true")
    start.add_argument("--init-from", type=Path, help="用原共享模型初始化扩展动作策略")
    validation.add_argument("--targets", type=int)
    validation.add_argument("--all-frames", action="store_true", help="评估筛选集所有预处理帧，保留留出日独立汇总")
    validation.add_argument("--resume", action="store_true", help="从现有对照报告续跑")
    probe.add_argument("--frame", required=True, type=Path)
    probe.add_argument("--instance", required=True, type=int)
    probe.add_argument("--physical-limit", type=int, help="通过护栏后实际试抓的最多候选数")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.command == "train":
        if (args.batch_size < 2 or args.updates is not None and args.updates < 1
                or not np.isfinite(args.friction) or args.friction <= 0
                or args.train_targets is not None and args.train_targets < 2 or args.guard_budget < 0):
            parser.error("Use multiple targets, at least two rollouts, and positive friction")
        args.frames = args.frames.resolve()
        if args.data:
            args.data = args.data.resolve()
        args.out.mkdir(parents=True, exist_ok=True)
        pool = (ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn"))
                if args.guard_budget else nullcontext(None))
        with ((args.out / ".lock").open("a") as lock, closing(IsaacWorker(args.out / "worker.log")) as worker,
              pool as preflight_pool):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return train(args, worker, preflight_pool)
    if (args.top_k < 1 or args.command == "validate" and args.targets is not None and args.targets < 1
            or args.command == "probe" and args.physical_limit is not None and args.physical_limit < 1):
        parser.error("Use positive target and candidate counts")
    checkpoint = (args.out / "checkpoint.pt"
                  if args.command == "validate" and args.resume else args.checkpoint)
    saved, policy = read_checkpoint(checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "probe":
        with (closing(IsaacWorker(args.out.with_suffix(".worker.log"))) as worker,
              ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool):
            evaluate_target(worker, policy, args.frame.resolve(), args.instance, saved["friction"], args.top_k,
                            args.out, stop_on_success=True, preflight_pool=pool, physical_limit=args.physical_limit, guard_mode=args.guard_mode)
        return
    with (args.out.parent / f".{args.out.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return validate(args, saved, policy)


if __name__ == "__main__":
    raise SystemExit(main())
