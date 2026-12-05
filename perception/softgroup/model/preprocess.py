import torch
import math
import numpy as np
#import open3d as o3d
from softgroup.ops import voxelization_idx


def preprocess(original_points, voxel_cfg, use_rgb=False, down_sample=False):
    if down_sample:
        pts, downsampled_num_points = downsample(original_points)
    else:
        pts = original_points
        downsampled_num_points = len(pts)
    # 定义结构化数组的字段
    data_type = np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32), ('rgb', np.uint32)])
    pts_rgb = np.zeros(pts.shape[0], dtype=data_type)
    rgb_color = np.ones_like(pts.shape[0], dtype=np.uint32)
    pts_rgb['x'] = pts[:, 0]
    pts_rgb['y'] = pts[:, 1]
    pts_rgb['z'] = pts[:, 2]
    pts_rgb['rgb'] = rgb_color
    #  坐标中心化
    coords = np.ascontiguousarray(np.array(pts[:, :3]) - np.array(pts[:, :3]).mean(0))
    coords_tensor = torch.from_numpy(coords).to(dtype=torch.double)
    if not use_rgb:
        colors_tensor = torch.zeros_like(coords_tensor)
    xyz_middle = dataAugment(coords_tensor, False, False, False, False)  # 测试模式下不执行数据增强
    xyz = xyz_middle * voxel_cfg['scale']
    xyz -= xyz.min(dim=0)[0]  # 减去每列最小值
    batch = get_batch(xyz, xyz_middle, colors_tensor, voxel_cfg)
    return batch, pts_rgb, downsampled_num_points


#def downsample(original_points, voxel_size=0.006):
#    point_cloud = o3d.geometry.PointCloud()
#    # 将原始点赋值给点云对象
#    point_cloud.points = o3d.utility.Vector3dVector(original_points)
#    # 使用体素下采样
#    downsampled_point_cloud = point_cloud.voxel_down_sample(voxel_size)
#    # 检查下采样后的点数
#    downsampled_num_points = len(downsampled_point_cloud.points)
#    # print(f"下采样后点云点数: {downsampled_num_points}")
#    # 获取下采样后的点云
#    downsampled_points = np.asarray(downsampled_point_cloud.points)
#    return downsampled_points, downsampled_num_points

def dataAugment(xyz, jitter=False, flip=False, rot=False, scale=False, prob=1.0):
    m = torch.eye(3, dtype=torch.double)
    #  对三维点云数据进行数据增强
    if jitter and np.random.rand() < prob:  # 添加噪声
        m += np.random.randn(3, 3) * 0.1
        print("加噪")
    if flip and np.random.rand() < prob:  # 翻转
        m[0][0] *= np.random.randint(0, 2) * 2 - 1
        print("翻转")
    if rot and np.random.rand() < prob:  # 旋转
        theta = np.random.rand() * 2 * math.pi
        m = np.matmul(m, [[math.cos(theta), math.sin(theta), 0],
                          [-math.sin(theta), math.cos(theta), 0], [0, 0, 1]])
        print("旋转")
    else:
        # t = time.time()
        # Empirically, slightly rotate the scene can match the results from checkpoint
        theta_tensor = torch.tensor(0.35 * math.pi, dtype=torch.double)
        cos_theta = torch.cos(theta_tensor)
        sin_theta = torch.sin(theta_tensor)
        rotation_matrix = torch.tensor([
            [cos_theta, sin_theta, 0],
            [-sin_theta, cos_theta, 0],
            [0, 0, 1]
        ], dtype=torch.double)
        m = torch.mm(m, rotation_matrix)
        # print("乘积耗时：", time.time() - t)
        # print("slightly rotate")
    if scale and np.random.rand() < prob:  # 缩放
        scale_factor = np.random.uniform(0.95, 1.05)
        xyz = xyz * scale_factor
        print("缩放")
    return torch.matmul(xyz, m)


def get_batch(xyz, xyz_middle, rgb, voxel_cfg):
    coord = xyz.long()
    coord_float = xyz_middle.to(torch.float32)
    feat = rgb.float()

    scan_ids = ['000000']
    coords = torch.cat([coord.new_full((coord.size(0), 1), 0), coord], 1)
    batch_idxs = coords[:, 0].int()
    spatial_shape = torch.clamp(  # np.clip对输入数组的值进行裁剪，确保空间形状不小于最小尺寸：
        coords.max(0)[0][1:].add(1), voxel_cfg['spatial_shape'][0], None)
    voxel_coords, v2p_map, p2v_map = voxelization_idx(coords, 1)

    batch = {
        'batch_idxs': batch_idxs,
        'coords': coords,  # 和批次编号一起组合 、执行了数据增强、缩放、移动到大于0区域的点云
        'voxel_coords': voxel_coords,
        'p2v_map': p2v_map,
        'v2p_map': v2p_map,
        'coords_float': coord_float,  # 仅数据增强的点云（没有缩放和移到大于0的区域），
        'feats': feat,
        'spatial_shape': spatial_shape,
        'scan_ids': scan_ids,  # 场景编号
    }
    return batch
