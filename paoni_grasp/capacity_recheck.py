"""Recheck measured grasps under a whole-gripper holding limit."""

import argparse
from collections import Counter
from contextlib import closing
import fcntl
import json
from math import isfinite
from pathlib import Path

from .closed_loop import write_json
from .coverage_search import scene_options
from .isaac_worker import IsaacWorker
from .shared_ppo import trial


def verified_pair(item):
    trials = json.loads(Path(item["report"]).read_text())["trials"]
    nominal = trials[item["best_sim_candidate"]]
    return nominal, trials[nominal["verification_id"]]


def recheck(item, pair, folder, limit, worker, out):
    model = pair[0]["result"]
    removed = tuple(model.get("removed_instances", item.get("removed_instances", ())))
    options = (
        f"--neighbor-proxy={model.get('neighbor_proxy', 'cylinder')}",
        f"--approach-axis={model.get('approach_axis', 'vertical')}",
        f"--lift-mm={1000 * model.get('commanded_lift_m', .12)}",
        f"--load-rating-scope={model.get('load_rating_scope', 'gripper')}",
        f"--shape={model['shape']}",
        f"--pair-load-cap-n={limit}",
    )
    if model.get("deduplicate_bin_cloud"):
        options = (*options, "--deduplicate-bin-cloud")
    for key, flag, scale in (("lift_hold_steps", "lift-hold-steps", 1), ("arc_compression_m", "arc-compression-mm", 1000),
                             ("tip_penetration_m", "tip-penetration-mm", 1000)):
        if key in model:
            options = (*options, f"--{flag}={scale * model[key]}")
    _, options = scene_options(pair[0]["phase"], options, removed)
    candidate = {name: pair[0][name] for name in ("action_mm_deg", "proposed_pose")}
    records = []
    for old in pair:
        if old["result"]["mixed_proxy_load_limit_n"] <= limit:
            records.append(dict(old, candidate_id=len(records), reused_unchanged_result=True))
        else:
            trial(worker, folder, item["instance"], candidate, old["friction"], out, records,
                  old["phase"], old["guard_mode"], options)
        if records[-1]["reward"] is None or records[-1]["reward"] <= 0:
            break
    verified = len(records) == 2 and all(row["reward"] is not None and row["reward"] > 0 for row in records)
    if verified:
        records[0].update(verification_id=1, robust_reward=min(row["reward"] for row in records))
    result = dict(item, report=str(out / "capacity_trial.json"), best_sim_candidate=0 if verified else None,
                  nominal_lift=any((row.get("result") or {}).get("success") for row in records),
                  statuses=dict(Counter(row["status"] for row in records)),
                  capacity_check="retested_pass" if verified else "retested_fail",
                  capped_episodes=sum(not row.get("reused_unchanged_result") for row in records))
    write_json(out / "capacity_trial.json", dict(result, trials=records))
    return result


def run(args):
    source = json.loads(args.prior.read_text())
    path = args.out / "coverage.json"
    config = dict(pair_load_cap_n=args.limit_n, prior=str(args.prior.resolve()), planned=len(source["targets"]))
    if args.resume:
        report = json.loads(path.read_text())
        if report["config"] != config:
            raise ValueError("Resume requires the same source and paired holding limit")
        if args.retry_unstable:
            report["targets"] = {
                key: item for key, item in report["targets"].items()
                if item["capacity_check"] != "pending_predecessor"
                and not (item["capacity_check"] == "retested_fail"
                         and set(item["statuses"]) & {"unstable", "error", "timeout"})
            }
    else:
        report = dict(config=config, status="running", targets={}, counts={})

    def save(status):
        results = list(report["targets"].values())
        counts = Counter(item["capacity_check"] for item in results)
        counts.update(evaluated=len(results), verified=sum(item["best_sim_candidate"] is not None for item in results),
                      capped_episodes=sum(item.get("capped_episodes", 0) for item in results))
        report.update(status=status, counts=dict(counts))
        write_json(path, report)

    pending = {key: item for key, item in source["targets"].items() if key not in report["targets"]}
    save("running")
    with closing(IsaacWorker(args.out / "worker.log")) as worker:
        while pending:
            ready = []
            for key, item in pending.items():
                removed = [f"{item['frame']}/{other}" for other in item.get("removed_instances", [])]
                if not set(removed) & pending.keys():
                    ready.append((key, item, removed))
            if not ready:
                raise ValueError("The source grasp sequence has circular removal dependencies")
            for key, item, removed in ready:
                if (args.out / "STOP").exists():
                    save("stopped")
                    return
                if item["best_sim_candidate"] is None:
                    outcome = dict(item, capacity_check="pending_grasp_search", nominal_lift=False)
                elif any((report["targets"].get(other) or {}).get("best_sim_candidate") is None for other in removed):
                    outcome = dict(item, capacity_check="pending_predecessor", best_sim_candidate=None, nominal_lift=False)
                else:
                    pair = verified_pair(item)
                    if pair[0]["result"]["estimated_mass_kg"] * 9.80665 > args.limit_n:
                        outcome = dict(item, capacity_check="above_rated_weight", best_sim_candidate=None, nominal_lift=False)
                    elif max(row["result"]["mixed_proxy_load_limit_n"] for row in pair) <= args.limit_n:
                        outcome = dict(item, capacity_check="unchanged_under_limit")
                    else:
                        frame = item["frame"]
                        day = f"{frame[:4]}-{frame[4:6]}-{frame[6:8]}"
                        out = args.out / frame / str(item["instance"])
                        out.mkdir(parents=True, exist_ok=True)
                        outcome = recheck(item, pair, args.frames / day / frame, args.limit_n, worker, out)
                report["targets"][key] = outcome
                del pending[key]
                save("running")
                if outcome["capacity_check"].startswith("retested"):
                    print(f"{key} {outcome['capacity_check']} {report['counts']['evaluated']}/{config['planned']}", flush=True)
    save("completed")
    print(json.dumps(report["counts"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit-n", type=float, default=150.)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-unstable", action="store_true",
                        help="Retry numerical or runtime failures and their dependent grasps")
    args = parser.parse_args()
    if not isfinite(args.limit_n) or args.limit_n <= 0:
        parser.error("--limit-n must be positive and finite")
    if args.retry_unstable and not args.resume:
        parser.error("--retry-unstable requires --resume")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=args.resume)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
