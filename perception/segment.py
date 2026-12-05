"""Run the Paoni SoftGroup model on a calibrated, downsampled XYZRGB cloud."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from munch import Munch


def load_model(path, model_config):
    from softgroup.model import PaoniInterface

    model = PaoniInterface(**Munch.fromDict(model_config)).cuda().eval()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["net"], strict=True)
    return model


def make_batch(points, voxel_cfg):
    from softgroup.ops import voxelization_idx

    coords = (points[:, :3] - points[:, :3].mean(0)).double()
    theta = np.pi * .35
    c, s = np.cos(theta), np.sin(theta)
    rotated = coords @ coords.new_tensor([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    scaled = rotated * voxel_cfg["scale"]
    coords = (scaled - scaled.min(dim=0).values).long()
    coords = torch.cat((coords.new_zeros((len(coords), 1)), coords), dim=1)
    voxel_coords, v2p_map, p2v_map = voxelization_idx(coords, 1)
    return dict(batch_idxs=coords[:, 0].int(), voxel_coords=voxel_coords, p2v_map=p2v_map, v2p_map=v2p_map,
                coords_float=rotated.float(), feats=points[:, 3:6] / 127.5 - 1,
                spatial_shape=(coords.max(0).values[1:] + 1).clamp(min=voxel_cfg["spatial_shape"][0]),
                scan_ids=["frame"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path, help="N×6 numpy .npy, camera XYZ in meters and RGB in [0,255]")
    parser.add_argument("--camera-to-base", required=True, type=Path, help="4×4 calibrated transform, .npy")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="Output scene.npz consumed by the planner")
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("model_config.json").read_text())
    points = np.load(args.points, allow_pickle=False).astype(np.float32)
    transform = np.load(args.camera_to_base, allow_pickle=False).astype(np.float32)
    if points.ndim != 2 or points.shape[1] != 6 or not 0 < len(points) <= config["voxel_cfg"]["max_npoint"]:
        parser.error("Expected a downsampled N×6 camera cloud within the configured point limit")
    if not np.isfinite(points).all() or np.any((points[:, 3:] < 0) | (points[:, 3:] > 255)):
        parser.error("Expected finite XYZ and RGB in [0,255]")
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-3)):
        parser.error("Expected a calibrated rigid camera-to-base transform")
    if not torch.cuda.is_available():
        parser.error("Paoni SoftGroup inference requires CUDA")
    model = load_model(args.weights, config["model_cfg"])
    with torch.no_grad():
        result = model(make_batch(torch.from_numpy(points), config["voxel_cfg"]))
    xyz = points[:, :3] @ transform[:3, :3].T + transform[:3, 3]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, xyz_base_m=xyz, semantic=result["panoptic_cls"], instance=result["panoptic_ids"])


if __name__ == "__main__":
    main()
