# 模型权重

## 共享 PPO

`paoni_shared_ppo_150n.pt` 来自 150 N 仿真训练分支最终检查点，随后用同一权重冻结策略做了补充复测。保留 `policy` 中原样的 actor、critic 张量和加载所需的元数据。actor 使用 30 维输入及 48 维隐藏层。模型输出当前候选的排序权重。权重包用于推理或开始新的训练运行，历史训练的优化器和数据路径已剥离。

## Paoni SoftGroup

`paoni_softgroup_inference.pth` 是与仓库 `perception/model_config.json` 匹配的 Paoni 四类实例分割模型。该附件原样保留 512 个 `net` 张量，优化器与训练状态已剥离。基础实现为 [SoftGroup](https://github.com/thangvubk/SoftGroup)，模型类包括本项目的 `PaoniInterface`。

两个文件均使用 PyTorch 张量检查点，加载入口显式使用 `weights_only=True`。PPO 校验值见本目录的 `SHA256SUMS.txt`，SoftGroup 校验值见 `perception/SHA256SUMS.txt`。
