# Paoni Grasp

面向炮泥块的点云实例分割、月牙夹爪抓取位姿排序和 Isaac Lab 离线试抓。

Point-cloud instance segmentation, grasp ranking, and offline simulation for deformable tap-hole clay.

```text
相机点云 → Paoni SoftGroup → 实例点云
实例点云 + 几何基准位姿 + 料框 → 候选生成和扫掠检查 → 共享 PPO 排序
                                      ↘ Isaac Lab 试抓 → 回报 → 离线更新
```

提供的策略对同一个目标的候选位姿排序。集成方将通过在线安全复核的候选交给现有控制器。输出的 `selection_weight` 是当前候选集合上的策略权重。线上执行仍由机械臂的可达性、轨迹、工具和控制器限位决定。

## 仓库内容

| 路径 | 用途 |
| --- | --- |
| `paoni_grasp/rank.py` | CPU 候选排序入口和 `rank_target()` 接口 |
| `paoni_grasp/shared_ppo.py` | 共享策略、候选特征、PPO 更新和留出验证 |
| `paoni_grasp/coverage_search.py` | 随机生成多档开口和姿态，在仿真回合中采样并更新策略 |
| `paoni_grasp/grasp_preflight.py`、`jaw_path.py` | 点云重建、邻块及料框碰撞体、夹爪扫掠检查 |
| `paoni_grasp/scene.py`、`jaw_motion.py` | Isaac Lab 可变形炮泥、CAD 月牙夹爪、接触和抬升回放记录 |
| `paoni_grasp/bin_fit.py`、`pose_geometry.py` | 料框拟合、坐标一致性和位姿变换 |
| `paoni_grasp/closed_loop.py`、`capacity_recheck.py` | 回合记录、实机反馈导入及仿真载荷复查 |
| `models/paoni_shared_ppo_150n.pt` | 最终共享 PPO 的 30 维模型权重 |
| `perception/` | 可选的 Paoni SoftGroup 网络、CUDA 算子源码、模型配置和推理入口 |

## CPU 快速运行

核心排序支持 Python 3.10+。Linux 为完整工具链的测试平台。排序示例只需 NumPy、SciPy 和 PyTorch；CPU 版 PyTorch 足够。

```bash
python -m pip install -e .
python examples/make_demo_frame.py frames/2099-01-01/demo
paoni-rank frames/2099-01-01/demo \
  --instance 1 --checkpoint models/paoni_shared_ppo_150n.pt --top-k 3 \
  --out results/ranking.json
```

示例通过代码合成圆柱泥块和空料框。输出包括建议的基座六维位姿、夹爪净开口、进场参数、候选权重和碰撞初筛计数。

## 接入自己的数据

每个预处理帧文件夹包含以下两个文件。`examples/make_demo_frame.py` 生成一对完整的参考文件。

- `scene.npz` 包含 `xyz_base_m`（`N×3`，米）、`semantic` 和 `instance`（长度均为 `N`）。语义 `1` 表示炮泥。背景为 `0`，挡板为 `2`，塑料袋为 `3`。
- `mud_poses.json` 包含 `coordinate_frame="base"`、`position_unit="mm"`、`angle_unit="deg"`、`euler_order="ZYX"`、`workspace` 和 `instances`。从已有几何规划器导出每个目标的基准位姿及 12 个 `corners_m`，并保留 `instance`、`status` 和 `rank`。料框 `box_size` 按底面长宽、顶面长宽和高度记录，单位为米。

位姿排序和仿真输入共用机器人基座坐标。相机外参、机械臂姿态、几何基准和料框属于工位配置，由使用方提供。`bin_fit.estimate_bin()` 支持根据背景点与名义料框尺寸拟合每帧料框。分割脚本生成 `scene.npz`，几何规划器另行提供 `mud_poses.json`。

## Isaac Lab 试抓与继续训练

使用当前 Python 环境中已配置的 NVIDIA Isaac Sim 与 Isaac Lab。开发时使用 Isaac Sim 4.5、CUDA GPU 以及可变形物体功能。在该 Isaac Lab 环境中安装本仓库，再运行同一个模块入口。

```bash
python -m paoni_grasp.coverage_search \
  --frames frames --frame demo --instance 1 \
  --checkpoint models/paoni_shared_ppo_150n.pt \
  --neighbor-proxy observed --deduplicate-bin-cloud \
  --load-rating-scope jaw --pair-load-cap-n 150 \
  --lift-mm 160 --arc-compression-mm 8 --tip-penetration-mm 20 \
  --samples 32 --workers 1 --tries 2 --eval-only --out results/demo_sim
```

`coverage.json` 保存候选检查、试抓和验证状态。单次回合目录还会生成物理场景 USD 与节点轨迹。更换数据可使用 `--frames`。按 `frames/<日期>/<帧目录>/` 存放多个预处理帧，在新的输出目录运行并移除 `--eval-only` 以收集回报和继续 PPO 更新。已保存的训练回合可使用原参数加 `--resume`。`shared_ppo train` 和 `validate` 提供从头训练和按日期留出对照。

150 N 为两爪合计的仿真保持载荷参数。`100`、`115`、`130 mm` 为本项目 CAD 模型的候选净开口。更换夹爪或材料时，用实物几何、工具坐标和测得参数重新校准。

## 可选的 SoftGroup 感知

感知端需要 NVIDIA CUDA、与 PyTorch 匹配的 CUDA 开发工具和 spconv。已验证的运行配置使用 PyTorch 2.5、CUDA 12.4 与 `spconv-cu124==2.3.8`，Python 3.10。使用自己的 CUDA 环境构建随附算子。

```bash
cd perception
python -m pip install munch spconv-cu124==2.3.8
python setup.py build_ext --inplace
python segment.py camera_points.npy --camera-to-base camera_to_base.npy \
  --weights /path/to/paoni_softgroup_inference.pth --out scene.npz
```

`camera_points.npy` 是预先下采样的相机点云，格式为 `N×6` 的 `[x, y, z, r, g, b]`，位置用米，颜色范围为 0 到 255。开发数据使用约 6 mm 的下采样。标定文件为同一帧的 `4×4` 刚体变换。分割网络使用相机坐标，写出的点云采用基座坐标。

## 权重分发

PPO 的小权重放在仓库 `models/`。SoftGroup 推理权重 `paoni_softgroup_inference.pth` 作为单独的 GitHub Release 附件。普通 Git 仓库的单文件上限是 100 MiB。见 [GitHub 大文件说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) 和 [Release 附件说明](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。

权重结构、来源和校验值见 [模型说明](models/MODELS.md)。SoftGroup 上游 MIT 文本见 [LICENSE-SoftGroup](perception/LICENSE-SoftGroup.txt)。项目自有代码和权重沿用作者决定的许可，本发布包未添加主项目许可证。
