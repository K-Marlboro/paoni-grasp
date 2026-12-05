"""Rank grasp candidates from a prepared point-cloud frame without launching Isaac."""

import argparse
import json
from pathlib import Path

import torch

from .closed_loop import load_scene, write_json
from .coverage_search import analytic_shortlist, policy_inputs
from .shared_ppo import read_checkpoint, scene_is_usable, target_is_usable


def rank_target(frame, instance, checkpoint, *, samples=128, shortlist=12, top_k=5, seed=37):
    """Return a list of proposals and the corresponding geometry-screen outcomes."""
    if samples < 8 or samples & (samples - 1) or min(shortlist, top_k) < 1:
        raise ValueError("Use a power-of-two sample count of at least 8 and positive ranking limits")
    frame = Path(frame).resolve()
    report, _ = load_scene(frame)
    if not scene_is_usable(report) or not any(
        row["instance"] == instance and target_is_usable(row) for row in report["instances"]
    ):
        raise ValueError("The frame must have a fitted bin and an aligned, available target")
    _, policy = read_checkpoint(checkpoint)
    config = ("--neighbor-proxy=observed", "--deduplicate-bin-cloud", "--lift-mm=160",
              "--load-rating-scope=jaw", "--pair-load-cap-n=150",
              "--arc-compression-mm=8", "--tip-penetration-mm=20")
    checks = analytic_shortlist(frame, instance, seed, samples, shortlist, common_options=config)
    candidates = checks["candidates"]
    ranked = []
    if candidates:
        prepared, features, prior = policy_inputs(policy, frame, instance, candidates, ())
        with torch.inference_mode():
            weights = policy.distribution(features, prior).probs
            indices = torch.argsort(weights, descending=True, stable=True).tolist()[:top_k]
        for idx in indices:
            base = prepared[idx]
            option = candidates[idx]
            ranked.append({"action_mm_deg": base["action_mm_deg"], "proposed_pose": base["proposed_pose"],
                           "opening_mm": int(option["profile"].removesuffix("mm")),
                           "selection_weight": float(weights[idx]),
                           "accepted_cloud_overlaps": option["allowed_cloud_overlaps"]})
    return {"frame": frame.name, "instance": instance, "coordinate_frame": "base", "position_unit": "mm",
            "angle_unit": "deg", "euler_order": "ZYX", "robot_path_check_pending": True,
            "checked_proposals": checks["checked"], "screen_counts": checks["decisions"], "proposals": ranked}


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path)
    parser.add_argument("--instance", required=True, type=int)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = rank_target(args.frame, args.instance, args.checkpoint, samples=args.samples, top_k=args.top_k)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, output)
    else:
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
