import functools
from collections import OrderedDict

import numpy as np
import spconv.pytorch as spconv
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ..ops import (ball_query, bfs_cluster, get_mask_iou_on_cluster, get_mask_iou_on_pred,
                   get_mask_label, global_avg_pool, sec_max, sec_min, voxelization,
                   voxelization_idx)
from ..util import cuda_cast, force_fp32, rle_decode, rle_encode
from .blocks import MLP, ResidualBlock, UBlock


class SoftGroup(nn.Module):

    def __init__(self,
                 in_channels=3,  # 输入通道数
                 channels=32,  # 卷积层通道数
                 num_blocks=7,
                 semantic_only=False,  # 是否只进行语义分割
                 semantic_classes=20,  # 语义类别数量
                 instance_classes=18,  # 实例类别数量
                 semantic_weight=None,  # 语义损失的权重
                 sem2ins_classes=[],   # 语义类别到实例类别的映射
                 ignore_label=-100,  # 用于忽略的标签
                 with_coords=True,
                 grouping_cfg=None,
                 instance_voxel_cfg=None,  # 实例分割的体素设置
                 train_cfg=None,  # 训练参数设置
                 test_cfg=None,  # 测试参数设置
                 fixed_modules=[]):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.semantic_only = semantic_only
        self.semantic_classes = semantic_classes
        self.instance_classes = instance_classes
        self.semantic_weight = semantic_weight
        self.sem2ins_classes = sem2ins_classes
        self.ignore_label = ignore_label
        self.with_coords = with_coords
        self.grouping_cfg = grouping_cfg  # 配置文件中 model部分的grouping_cfg
        self.instance_voxel_cfg = instance_voxel_cfg  # 配置文件中 model部分的instance_voxel_cfg
        self.train_cfg = train_cfg  # 配置文件中 model部分的train_cfg部分
        self.test_cfg = test_cfg  # 配置文件中 model部分的test_cfg部分
        self.fixed_modules = fixed_modules  # 配置文件中 model部分的fixed_modules

        block = ResidualBlock  # 残差学习（Residual Learning）类的示例化
        # 归一化层
        norm_fn = functools.partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1)

        # backbone
        if with_coords:
            in_channels += 3
            self.in_channels += 3

        # self.input_conv: 创建一个稀疏卷积输入层，用于将多个3D稀疏卷积层串联在一起。
        # in_channels输入特征的通道数; channels输出特征的通道数; 卷积核大小kernel_size3*3*3  是否使用偏置项bias 指定索引键indice_key
        self.input_conv = spconv.SparseSequential(
            spconv.SubMConv3d(
                in_channels, channels, kernel_size=3, padding=1, bias=False, indice_key='subm1'))

        # 创建一个 U-Net 结构，包含多个残差块。UBlock 是一个自定义的模块，负责堆叠多个卷积层和下采样/上采样操作。
        block_channels = [channels * (i + 1) for i in range(num_blocks)]
        self.unet = UBlock(block_channels, norm_fn, 2, block, indice_key_id=1)

        # 添加输出层，通常用于生成最终的特征图。
        # spconv.SparseSequential(...): 在稀疏数据上应用多个层
        # norm_fn(channels): 对输出特征应用归一化。
        # nn.ReLU(): 使用ReLU激活函数。
        self.output_layer = spconv.SparseSequential(norm_fn(channels), nn.ReLU())

        # 利用多层感知机 生成每个点的语义预测，和偏移预测
        # norm_fn = norm_fn: 归一化函数。
        # num_layers=2: 隐藏层的数量。
        self.semantic_linear = MLP(channels, semantic_classes, norm_fn=norm_fn, num_layers=2)
        self.offset_linear = MLP(channels, 3, norm_fn=norm_fn, num_layers=2)  # 输出3个值（x, y, z坐标）。

        # topdown refinement path  实例分割的顶层细化路径
        if not semantic_only:  # 实例分割模型部分
            # 小型U-Net细化实例分割
            self.tiny_unet = UBlock([channels, 2 * channels], norm_fn, 2, block, indice_key_id=11)
            # 小型U-Net的输出层，生成最终特征图。
            self.tiny_unet_outputlayer = spconv.SparseSequential(norm_fn(channels), nn.ReLU())

            # 全连接层  +1是为了处理背景
            self.cls_linear = nn.Linear(channels, instance_classes + 1)  # 用于类别预测（实例类别）

            # 多层感知机生成每个实例的掩码
            self.mask_linear = MLP(channels, instance_classes + 1, norm_fn=None, num_layers=2)

            self.iou_score_linear = nn.Linear(channels, instance_classes + 1)  # 生成每个实例的 IOU 评分

        # 权重初始化
        self.init_weights()

        # 遍历指定的 fixed_modules，将这些模块中的参数设置为不可训练，以便在训练期间保持固定。
        for mod in fixed_modules:
            mod = getattr(self, mod)
            for param in mod.parameters():
                param.requires_grad = False

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):  # 对于每个Batch Normalization层，将weight初始化为1，将bias初始化为0
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, MLP):
                m.init_weights()
        if not self.semantic_only:
            for m in [self.cls_linear, self.iou_score_linear]:
                nn.init.normal_(m.weight, 0, 0.01)  # 使用正态分布初始化，均值为0，标准差为0.01。
                nn.init.constant_(m.bias, 0)  # bias初始化为0

    def train(self, mode=True):
        # 在训练过程中，确保某些特定的模块（如 BatchNorm1d）以评估模式运行，
        super().train(mode)
        for mod in self.fixed_modules:
            mod = getattr(self, mod)
            for m in mod.modules():
                if isinstance(m, nn.BatchNorm1d):
                    m.eval()

    def forward(self, batch, return_loss=False):
        if return_loss:
            return self.forward_train(**batch)
        else:
            return self.forward_test(**batch)

    @cuda_cast
    def forward_train(self, batch_idxs, voxel_coords, p2v_map, v2p_map, coords_float, feats,
                      semantic_labels, instance_labels, instance_pointnum, instance_cls,
                      pt_offset_labels, spatial_shape, batch_size, **kwargs):
        losses = {}
        if self.with_coords:
            feats = torch.cat((feats, coords_float), 1)
        voxel_feats = voxelization(feats, p2v_map)
        input = spconv.SparseConvTensor(voxel_feats, voxel_coords.int(), spatial_shape, batch_size)
        semantic_scores, pt_offsets, output_feats = self.forward_backbone(input, v2p_map)

        # point wise losses  # 计算语义分割损失和偏移损失
        point_wise_loss = self.point_wise_loss(semantic_scores, pt_offsets, semantic_labels,
                                               instance_labels, pt_offset_labels)
        losses.update(point_wise_loss)

        # instance losses
        if not self.semantic_only:
            # 对点云数据进行聚类和分组
            proposals_idx, proposals_offset = self.forward_grouping(semantic_scores, pt_offsets,
                                                                    batch_idxs, coords_float,
                                                                    self.grouping_cfg)
            if proposals_offset.shape[0] > self.train_cfg.max_proposal_num:  # 减少实例提案数量 到指定数量
                proposals_offset = proposals_offset[:self.train_cfg.max_proposal_num + 1]
                proposals_idx = proposals_idx[:proposals_offset[-1]]
                assert proposals_idx.shape[0] == proposals_offset[-1]

            # 对进行聚类后的点云进行体素化  得到稀疏卷积张量（voxelization_feats）和输入映射张量（inp_map）。
            inst_feats, inst_map = self.clusters_voxelization(
                proposals_idx,
                proposals_offset,
                output_feats,
                coords_float,
                rand_quantize=True,
                **self.instance_voxel_cfg)
            # 通过卷积神经网络（Tiny UNet）来预测实例掩膜分数、类别分数和IoU（Intersection over Union）分数
            instance_batch_idxs, cls_scores, iou_scores, mask_scores = self.forward_instance(
                inst_feats, inst_map)

            # 计算实例分割损失
            instance_loss = self.instance_loss(cls_scores, mask_scores, iou_scores, proposals_idx,
                                               proposals_offset, instance_labels, instance_pointnum,
                                               instance_cls, instance_batch_idxs)
            losses.update(instance_loss)
        return self.parse_losses(losses)

    def point_wise_loss(self, semantic_scores, pt_offsets, semantic_labels, instance_labels,
                        pt_offset_labels):
        losses = {}
        if self.semantic_weight:
            weight = torch.tensor(self.semantic_weight, dtype=torch.float, device='cuda')
        else:
            weight = None
        semantic_loss = F.cross_entropy(
            semantic_scores, semantic_labels, weight=weight, ignore_index=self.ignore_label)
        losses['semantic_loss'] = semantic_loss

        pos_inds = instance_labels != self.ignore_label
        if pos_inds.sum() == 0:
            offset_loss = 0 * pt_offsets.sum()
        else:
            offset_loss = F.l1_loss(
                pt_offsets[pos_inds], pt_offset_labels[pos_inds], reduction='sum') / pos_inds.sum()
        losses['offset_loss'] = offset_loss
        return losses

    @force_fp32(apply_to=('cls_scores', 'mask_scores', 'iou_scores'))
    def instance_loss(self, cls_scores, mask_scores, iou_scores, proposals_idx, proposals_offset,
                      instance_labels, instance_pointnum, instance_cls, instance_batch_idxs):

        """
        cls_scores：分类得分
        mask_scores：掩码得分
        iou_scores：交并比得分
        proposals_idx：索引提案
        proposals_offset：偏移量提案
        instance_labels：实例标签
        instance_pointnum：每个实例的点数
        instance_cls：实例的语义类别
        instance_batch_idxs：实例的批次索引
        """

        if proposals_idx.size(0) == 0 or (instance_cls != self.ignore_label).sum() == 0:
            cls_loss = cls_scores.sum() * 0
            mask_loss = mask_scores.sum() * 0
            iou_score_loss = iou_scores.sum() * 0
            return dict(
                cls_loss=cls_loss,
                mask_loss=mask_loss,
                iou_score_loss=iou_score_loss,
                num_pos=mask_loss,
                num_neg=mask_loss)

        losses = {}
        proposals_idx = proposals_idx[:, 1].int().cuda()
        proposals_offset = proposals_offset.cuda()

        # cal iou of clustered instance 计算每个聚类实例的 IoU
        ious_on_cluster = get_mask_iou_on_cluster(proposals_idx, proposals_offset, instance_labels,
                                                  instance_pointnum)

        # filter out background instances 生成一个布尔数组，标记实例类别不是忽略标签的索引，根据前景索引提取有效的实例类别和 IoU。
        fg_inds = (instance_cls != self.ignore_label)
        fg_instance_cls = instance_cls[fg_inds]
        fg_ious_on_cluster = ious_on_cluster[:, fg_inds]

        # assign proposal to gt idx. -1: negative, 0 -> num_gts - 1: positive
        # 获取有效提议的数量和真实目标（ground truth）的数量
        num_proposals = fg_ious_on_cluster.size(0)
        num_gts = fg_ious_on_cluster.size(1)
        assigned_gt_inds = fg_ious_on_cluster.new_full((num_proposals, ), -1, dtype=torch.long)

        # overlap > thr on fg instances are positive samples
        max_iou, argmax_iou = fg_ious_on_cluster.max(1)
        pos_inds = max_iou >= self.train_cfg.pos_iou_thr
        assigned_gt_inds[pos_inds] = argmax_iou[pos_inds]

        # allow low-quality proposals with best iou to be as positive sample
        # in case pos_iou_thr is too high to achieve
        match_low_quality = getattr(self.train_cfg, 'match_low_quality', False)
        min_pos_thr = getattr(self.train_cfg, 'min_pos_thr', 0)
        if match_low_quality:
            gt_max_iou, gt_argmax_iou = fg_ious_on_cluster.max(0)
            for i in range(num_gts):
                if gt_max_iou[i] >= min_pos_thr:
                    assigned_gt_inds[gt_argmax_iou[i]] = i

        # compute cls loss. follow detection convention: 0 -> K - 1 are fg, K is bg
        labels = fg_instance_cls.new_full((num_proposals, ), self.instance_classes)
        #  将正样本的标签更新为其对应的类别。
        pos_inds = assigned_gt_inds >= 0
        labels[pos_inds] = fg_instance_cls[assigned_gt_inds[pos_inds]]
        #  计算分类损失并存储在 losses 字典中。
        cls_loss = F.cross_entropy(cls_scores, labels)
        losses['cls_loss'] = cls_loss

        # compute mask loss
        mask_cls_label = labels[instance_batch_idxs.long()]
        slice_inds = torch.arange(
            0, mask_cls_label.size(0), dtype=torch.long, device=mask_cls_label.device)
        mask_scores_sigmoid_slice = mask_scores.sigmoid()[slice_inds, mask_cls_label]
        mask_label = get_mask_label(proposals_idx, proposals_offset, instance_labels, instance_cls,
                                    instance_pointnum, ious_on_cluster, self.train_cfg.pos_iou_thr)
        mask_label_weight = (mask_label != -1).float()
        mask_label[mask_label == -1.] = 0.5  # any value is ok
        mask_loss = F.binary_cross_entropy(
            mask_scores_sigmoid_slice, mask_label, weight=mask_label_weight, reduction='sum')
        mask_loss /= (mask_label_weight.sum() + 1)
        losses['mask_loss'] = mask_loss

        # compute iou score loss
        ious = get_mask_iou_on_pred(proposals_idx, proposals_offset, instance_labels,
                                    instance_pointnum, mask_scores_sigmoid_slice.detach())
        fg_ious = ious[:, fg_inds]
        gt_ious, _ = fg_ious.max(1)
        slice_inds = torch.arange(0, labels.size(0), dtype=torch.long, device=labels.device)
        iou_score_weight = (labels < self.instance_classes).float()
        iou_score_slice = iou_scores[slice_inds, labels]

        # 获取对应于标签的 IoU 得分。
        iou_score_loss = F.mse_loss(iou_score_slice, gt_ious, reduction='none')

        # 计算 IoU 得分的均方误差损失。
        iou_score_loss = (iou_score_loss * iou_score_weight).sum() / (iou_score_weight.sum() + 1)
        losses['iou_score_loss'] = iou_score_loss

        # add logging variables
        losses['num_pos'] = (labels < self.instance_classes).sum().float()  # 标记为实例的实例
        losses['num_neg'] = (labels >= self.instance_classes).sum().float()  # 标记为前景的数量
        return losses

    def parse_losses(self, losses):
        """Parse the raw outputs (losses) of the network.

        Args:
            losses (dict): Raw output of the network, which usually contain
                losses and other necessary information.

        Returns:
            tuple[Tensor, dict]: (loss, log_vars), loss is the loss tensor \
                which may be a weighted sum of all losses, log_vars contains \
                all the variables to be sent to the logger.
        """
        log_vars = OrderedDict()
        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, torch.Tensor):
                log_vars[loss_name] = loss_value.mean()
            elif isinstance(loss_value, list):
                log_vars[loss_name] = sum(_loss.mean() for _loss in loss_value)
            else:
                raise TypeError(f'{loss_name} is not a tensor or list of tensors')

        loss = sum(_value for _key, _value in log_vars.items() if 'loss' in _key)

        # If the loss_vars has different length, GPUs will wait infinitely
        if dist.is_available() and dist.is_initialized():
            log_var_length = torch.tensor(len(log_vars), device=loss.device)
            dist.all_reduce(log_var_length)
            message = (f'rank {dist.get_rank()}' + f' len(log_vars): {len(log_vars)}' + ' keys: ' +
                       ','.join(log_vars.keys()))
            assert log_var_length == len(log_vars) * dist.get_world_size(), \
                'loss log variables are different across GPUs!\n' + message

        log_vars['loss'] = loss
        for loss_name, loss_value in log_vars.items():
            # reduce loss when distributed training
            if dist.is_available() and dist.is_initialized():
                loss_value = loss_value.data.clone()
                dist.all_reduce(loss_value.div_(dist.get_world_size()))
            log_vars[loss_name] = loss_value.item()

        return loss, log_vars

    @cuda_cast
    def forward_test(self, batch_idxs, voxel_coords, p2v_map, v2p_map, coords_float, feats,
                     semantic_labels, instance_labels, pt_offset_labels, spatial_shape, batch_size,
                     scan_ids, **kwargs):
        color_feats = feats
        if self.with_coords:
            feats = torch.cat((feats, coords_float), 1)
        voxel_feats = voxelization(feats, p2v_map)
        input = spconv.SparseConvTensor(voxel_feats, voxel_coords.int(), spatial_shape, batch_size)

        # lvl_fusion directly use output point as level 1 for pyramid map for fast inference
        lvl_fusion = getattr(self.test_cfg, 'lvl_fusion', False)
        semantic_scores, pt_offsets, output_feats = self.forward_backbone(
            input, v2p_map, x4_split=self.test_cfg.x4_split, lvl_fusion=lvl_fusion)
        if self.test_cfg.x4_split:
            coords_float = self.merge_4_parts(coords_float)
            semantic_labels = self.merge_4_parts(semantic_labels)
            instance_labels = self.merge_4_parts(instance_labels)
            pt_offset_labels = self.merge_4_parts(pt_offset_labels)
        semantic_preds = semantic_scores.max(1)[1]
        ret = dict(scan_id=scan_ids[0])
        if 'semantic' in self.test_cfg.eval_tasks or 'panoptic' in self.test_cfg.eval_tasks:
            ret.update(
                dict(
                    semantic_labels=semantic_labels.cpu().numpy(),
                    instance_labels=instance_labels.cpu().numpy()))
        if 'semantic' in self.test_cfg.eval_tasks:
            point_wise_results = self.get_point_wise_results(coords_float, color_feats,
                                                             semantic_preds, pt_offsets,
                                                             pt_offset_labels, v2p_map, lvl_fusion)
            ret.update(point_wise_results)
        if not self.semantic_only:
            if 'instance' in self.test_cfg.eval_tasks or 'panoptic' in self.test_cfg.eval_tasks:
                if lvl_fusion:
                    batch_idxs = input.indices[:, 0].int()
                    coords_float = voxelization(coords_float, p2v_map)
                proposals_idx, proposals_offset = self.forward_grouping(
                    semantic_scores,
                    pt_offsets,
                    batch_idxs,
                    coords_float,
                    self.grouping_cfg,
                    lvl_fusion=lvl_fusion)
                inst_feats, inst_map = self.clusters_voxelization(proposals_idx, proposals_offset,
                                                                  output_feats, coords_float,
                                                                  **self.instance_voxel_cfg)
                _, cls_scores, iou_scores, mask_scores = self.forward_instance(inst_feats, inst_map)
                pred_instances = self.get_instances(
                    scan_ids[0],
                    proposals_idx,
                    semantic_scores,
                    cls_scores,
                    iou_scores,
                    mask_scores,
                    v2p_map=v2p_map,
                    lvl_fusion=lvl_fusion)
            if 'instance' in self.test_cfg.eval_tasks:
                gt_instances = self.get_gt_instances(semantic_labels, instance_labels)
                ret.update(dict(pred_instances=pred_instances, gt_instances=gt_instances))
            if 'panoptic' in self.test_cfg.eval_tasks:
                panoptic_preds = self.panoptic_fusion(semantic_preds.cpu().numpy(), pred_instances)
                ret.update(panoptic_preds=panoptic_preds)
        return ret

    def forward_backbone(self, input, input_map, x4_split=False, lvl_fusion=False):
        if x4_split:
            assert not lvl_fusion, 'x4_split not support lvl_fusion'
            output_feats = self.forward_4_parts(input, input_map)
            output_feats = self.merge_4_parts(output_feats)
        else:
            # 打印 input 的设备信息
            # check_sparse_conv_tensor_device(input)

            output = self.input_conv(input)
            output = self.unet(output)
            output = self.output_layer(output)
            output_feats = output.features
            if not lvl_fusion:
                output_feats = output_feats[input_map.long()]

        semantic_scores = self.semantic_linear(output_feats)
        pt_offsets = self.offset_linear(output_feats)
        return semantic_scores, pt_offsets, output_feats

    def forward_4_parts(self, x, input_map):
        """Helper function for s3dis: devide and forward 4 parts of a scene."""
        outs = []
        for i in range(4):
            inds = x.indices[:, 0] == i
            feats = x.features[inds]
            coords = x.indices[inds]
            coords[:, 0] = 0
            x_new = spconv.SparseConvTensor(
                indices=coords, features=feats, spatial_shape=x.spatial_shape, batch_size=1)
            out = self.input_conv(x_new)
            out = self.unet(out)
            out = self.output_layer(out)
            outs.append(out.features)
        outs = torch.cat(outs, dim=0)
        return outs[input_map.long()]

    def merge_4_parts(self, x):  # 将数据分成四个部分并重组
        """Helper function for s3dis: take output of 4 parts and merge them.
           eg:原始张量 x: tensor([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12])
            更新后的 x_new: tensor([ 1,  5,  9,  2,  6, 10,  3,  7, 11,  4,  8, 12])
        """
        inds = torch.arange(x.size(0), device=x.device)
        p1 = inds[::4]
        p2 = inds[1::4]
        p3 = inds[2::4]
        p4 = inds[3::4]
        ps = [p1, p2, p3, p4]  #生成四个索引数组
        # 将输入张量 x 按照所生成的大小列表（每个部分的大小）进行分割，结果存储在 x_split 中
        x_split = torch.split(x, [p.size(0) for p in ps])  # 将张量 x 按照ps中每个元素的长度分割成多个子张量
        x_new = torch.zeros_like(x)
        for i, p in enumerate(ps):
            x_new[p] = x_split[i]
        return x_new

    @force_fp32(apply_to=('semantic_scores, pt_offsets'))
    def forward_grouping(self,
                         semantic_scores,  # 每个点的语义得分
                         pt_offsets,  # 每个点的偏移量
                         batch_idxs,
                         coords_float,
                         grouping_cfg=None,
                         lvl_fusion=False):
        proposals_idx_list = []
        proposals_offset_list = []
        batch_size = batch_idxs.max() + 1  # 批次数量
        semantic_scores = semantic_scores.softmax(dim=-1)  # 每个点的语义得分进行softmax操作，转换为概率

        radius = self.grouping_cfg.radius
        mean_active = self.grouping_cfg.mean_active
        npoint_thr = self.grouping_cfg.npoint_thr
        with_pyramid = getattr(self.grouping_cfg, 'with_pyramid', False)
        with_octree = getattr(self.grouping_cfg, 'with_octree', False)
        base_size = getattr(self.grouping_cfg, 'pyramid_base_size', 0.02)
        class_numpoint_mean = torch.tensor(
            self.grouping_cfg.class_numpoint_mean, dtype=torch.float32)
        assert class_numpoint_mean.size(0) == self.semantic_classes
        for class_id in range(self.semantic_classes):  # 遍历每个语义类别
            if class_id in self.grouping_cfg.ignore_classes:  # 跳过配置中指定忽略的类别。
                # print(f'忽略语义为{class_id}的实例')
                continue
            # 提取当前类别的得分，并获取得分超过阈值的点的索引。如果满足条件的点数少于配置的最小点数，则跳过该类别。
            scores = semantic_scores[:, class_id].contiguous()
            object_idxs = (scores > self.grouping_cfg.score_thr).nonzero().view(-1)
            if object_idxs.size(0) < self.test_cfg.min_npoint:
                continue
            batch_idxs_ = batch_idxs[object_idxs]
            coords_ = coords_float[object_idxs]
            pt_offsets_ = pt_offsets[object_idxs]
            # 如果使用金字塔方法，根据点的数量计算金字塔层级，并调整半径。如果层级大于 1 或不进行层级融合，进行金字塔映射。
            if with_pyramid:
                num_points = coords_.size(0)
                level = self.get_level(num_points)
                radius = self.grouping_cfg.radius * level
                if level > 1 or not lvl_fusion:
                    coords_, pt_offsets_, batch_idxs_, l2p_map = self.pyramid_map(
                        coords_, pt_offsets_, batch_idxs_, level, base_size)

            # 获取每个批次的偏移量，并使用 ball_query 在给定半径内查找邻居点。
            batch_offsets_ = self.get_batch_offsets(batch_idxs_, batch_size)
            neighbor_inds, start_len = ball_query(
                coords_ + pt_offsets_,
                batch_idxs_,
                batch_offsets_,
                radius,
                mean_active,
                with_octree=with_octree)

            # 使用广度优先搜索（BFS）进行聚类，返回 proposals 索引和偏移量。
            # print('forward_grouping 返回的class_id:', class_id)
            proposals_idx, proposals_offset = bfs_cluster(class_numpoint_mean, neighbor_inds.cpu(),
                                                          start_len.cpu(), npoint_thr, class_id)
            if with_pyramid:
                if level > 1 or not lvl_fusion:
                    proposals_idx, proposals_offset = self.pyramid_inverse_map(
                        proposals_idx, proposals_offset, coords_.size(0), l2p_map)
            proposals_idx[:, 1] = object_idxs[proposals_idx[:, 1].long()].int()

            # merge proposals 更新 proposals 的索引，使其指向原始点云数据的索引。
            if len(proposals_offset_list) > 0:
                proposals_idx[:, 0] += sum([x.size(0) for x in proposals_offset_list]) - 1
                proposals_offset += proposals_offset_list[-1][-1]
                proposals_offset = proposals_offset[1:]
            if proposals_idx.size(0) > 0:
                proposals_idx_list.append(proposals_idx)
                proposals_offset_list.append(proposals_offset)
        if len(proposals_idx_list) > 0:
            proposals_idx = torch.cat(proposals_idx_list, dim=0)
            proposals_offset = torch.cat(proposals_offset_list)
        else:
            proposals_idx = torch.zeros((0, 2), dtype=torch.int32)
            proposals_offset = torch.zeros((0, ), dtype=torch.int32)
        return proposals_idx, proposals_offset

    def get_level(self, num_points):
        if num_points > 1000000:
            level = 3
        elif num_points > 150000:
            level = 2
        else:
            level = 1
        return level

    def pyramid_map(self, coords_float, pt_offsets, batch_idxs, level=1, base_size=0.02):
        coords = (coords_float / (base_size * level)).long()
        coords = torch.cat([batch_idxs[:, None], coords], dim=1)
        coords, l2p_map, p2l_map = voxelization_idx(coords.cpu(), batch_idxs[-1].item() + 1)
        coords_float = voxelization(coords_float, p2l_map.cuda())
        pt_offsets = voxelization(pt_offsets, p2l_map.cuda())
        batch_idxs = coords[:, 0].cuda().int()
        return coords_float, pt_offsets, batch_idxs, l2p_map

    def pyramid_inverse_map(self, proposals_idx, proposals_offset, num_points, l2p_map):
        proposals = torch.zeros((proposals_offset.size(0) - 1, num_points), dtype=torch.int)
        proposals[proposals_idx[:, 0].long(), proposals_idx[:, 1].long()] = 1
        proposals = proposals[:, l2p_map.cpu().long()]
        proposals_idx = proposals.nonzero()
        proposals_offset = torch.cumsum(proposals.sum(1), dim=0).int()
        proposals_offset = torch.cat([proposals_offset.new_zeros(1), proposals_offset])
        return proposals_idx, proposals_offset

    def forward_instance(self, inst_feats, inst_map):
        feats = self.tiny_unet(inst_feats)  # 将体素化特征输入到Tiny UNet网络中进行特征提取。
        feats = self.tiny_unet_outputlayer(feats)  # 得到Tiny UNet的输出特征。

        # predict mask scores
        mask_scores = self.mask_linear(feats.features)  # 使用线性层对提取的特征进行处理，预测掩码分数。
        mask_scores = mask_scores[inst_map.long()]  # 根据 inst_map 映射表 获取与实例相关的掩膜分数。
        instance_batch_idxs = feats.indices[:, 0][inst_map.long()]  # 提取实例的批次索引。

        # predict instance cls and iou scores
        feats = self.global_pool(feats)  # 对特征进行全局池化，获取全局信息。
        cls_scores = self.cls_linear(feats)  # 使用线性层预测类别分数。
        iou_scores = self.iou_score_linear(feats)  # 使用线性层预测IoU分数。
        return instance_batch_idxs, cls_scores, iou_scores, mask_scores

    # 强制转换为32位浮点数（FP32）格式
    @force_fp32(apply_to=('semantic_preds', 'offset_preds'))
    def get_point_wise_results(self, coords_float, color_feats, semantic_preds, offset_preds,
                               offset_labels, v2p_map, lvl_fusion):
        # 如果 lvl_fusion 为 True，则使用 v2p_map 将 semantic_preds 和 offset_preds 进行索引，选择出与点云中实际点对应的预测结果
        if lvl_fusion:
            semantic_preds = semantic_preds[v2p_map.long()]
            offset_preds = offset_preds[v2p_map.long()]
        return dict(
            coords_float=coords_float.cpu().numpy(),
            color_feats=color_feats.cpu().numpy(),
            semantic_preds=semantic_preds.cpu().numpy(),
            offset_preds=offset_preds.cpu().numpy(),
            offset_labels=offset_labels.cpu().numpy())

    @force_fp32(apply_to=('semantic_scores', 'cls_scores', 'iou_scores', 'mask_scores'))
    def get_instances(self,
                      scan_id,
                      proposals_idx,
                      semantic_scores,
                      cls_scores,
                      iou_scores,
                      mask_scores,
                      v2p_map=None,
                      lvl_fusion=False):
        if proposals_idx.size(0) == 0:
            return []

        num_instances = cls_scores.size(0)  # 实例的个数
        num_points = semantic_scores.size(0)  # 点云的个数
        cls_scores = cls_scores.softmax(1)  # 在类别维度上进行softmax归一化 得到每个类别的概率分布
        semantic_pred = semantic_scores.max(1)[1]
        cls_pred_list, score_pred_list, mask_pred_list = [], [], []
        for i in range(self.instance_classes):
            if i in self.sem2ins_classes:
                cls_pred = cls_scores.new_tensor([i + 1], dtype=torch.long)
                score_pred = cls_scores.new_tensor([1.], dtype=torch.float32)
                mask_pred = (semantic_pred == i)[None, :].int()
                if lvl_fusion:
                    mask_pred = mask_pred[:, v2p_map.long()]
            else:
                cls_pred = cls_scores.new_full((num_instances, ), i + 1, dtype=torch.long)
                cur_cls_scores = cls_scores[:, i]
                cur_iou_scores = iou_scores[:, i]
                cur_mask_scores = mask_scores[:, i]
                score_pred = cur_cls_scores * cur_iou_scores.clamp(0, 1)
                mask_pred = torch.zeros((num_instances, num_points), dtype=torch.int, device='cuda')
                mask_inds = cur_mask_scores > self.test_cfg.mask_score_thr  # 掩码阈值

                # 将 proposals_idx 移动到与 mask_inds 相同的设备上
                proposals_idx = proposals_idx.to(mask_inds.device)

                # print(proposals_idx.device)
                # print(mask_inds.device)

                cur_proposals_idx = proposals_idx[mask_inds].long()
                mask_pred[cur_proposals_idx[:, 0], cur_proposals_idx[:, 1]] = 1

                # filter low score instance
                inds = cur_cls_scores > self.test_cfg.cls_score_thr  # 过滤低分实例
                cls_pred = cls_pred[inds]
                score_pred = score_pred[inds]
                mask_pred = mask_pred[inds]

                if lvl_fusion:
                    mask_pred = mask_pred[:, v2p_map.long()]

                # filter too small instances
                npoint = mask_pred.sum(1)
                inds = npoint >= self.test_cfg.min_npoint  # 统计每个实例的点数，过滤掉点数小于阈值的实例。

                cls_pred = cls_pred[inds]
                score_pred = score_pred[inds]
                mask_pred = mask_pred[inds]
            cls_pred_list.append(cls_pred.cpu())
            score_pred_list.append(score_pred.cpu())
            mask_pred_list.append(mask_pred.cpu())
        cls_pred = torch.cat(cls_pred_list).numpy()
        score_pred = torch.cat(score_pred_list).numpy()
        mask_pred = torch.cat(mask_pred_list).numpy()

        instances = []
        for i in range(cls_pred.shape[0]):
            pred = {}
            pred['scan_id'] = scan_id
            pred['label_id'] = cls_pred[i]
            pred['conf'] = score_pred[i]
            # rle encode mask to save memory
            pred['pred_mask'] = rle_encode(mask_pred[i])  # 使用 RLE（Run-Length Encoding）对掩膜进行编码，以节省内存。
            instances.append(pred)
        return instances


    # 将语义预测和实例预测结合起来，生成全景分割的结果。
    def panoptic_fusion(self, semantic_preds, instance_preds):
        # 计算类别偏移量，确保全景类标签的值不会与实例标签重叠。假设实例类别的值从1开始，语义类别的值则在此基础上加上一个偏移量。
        cls_offset = self.semantic_classes - self.instance_classes - 1
        # 初始化全景分类和ID数组：
        panoptic_cls = semantic_preds.copy().astype(np.uint32)  # 语义类别
        panoptic_ids = np.zeros_like(semantic_preds).astype(np.uint32)

        # higher score has higher fusion priority
        scores = [x['conf'] for x in instance_preds]  # 提取每个实例的置信度得分
        score_inds = np.argsort(scores)[::-1]  # 根据置信度得分进行排序，得分高的实例优先进行处理。
        prev_paste = np.zeros_like(semantic_preds, dtype=bool)  # 记录已处理的点云位置。
        panoptic_id = 1
        for i in score_inds:
            instance = instance_preds[i]
            cls = instance['label_id']  # 语义类别
            mask = rle_decode(instance['pred_mask']).astype(bool)  # 遍历每个实例，根据降序的置信度索引进行处理。解码实例的掩膜数据。
            # check overlap with pasted instances
            #只有当 mask 和 prev_paste 在同一位置都是 True 时，该位置的值才会为 True。其他情况下，该位置的值为 False。
            intersect = (mask * prev_paste).sum()
            # 检查当前实例掩码与已经有实例的区域是否有重叠。如果重叠区域的比例超过设定的IoU阈值（panoptic_skip_iou），则跳过该实例。
            if intersect / (mask.sum() + 1e-5) > self.test_cfg.panoptic_skip_iou:
                continue

            paste = mask * (~prev_paste)  # 该实例赋值的位置
            # 对于没有重叠的区域，将当前实例的类别和ID粘贴到全景分类和ID数组中，
            panoptic_cls[paste] = cls + cls_offset  # 语义类别
            panoptic_ids[paste] = panoptic_id  # 实例id
            prev_paste[paste] = 1  # 并更新 prev_paste掩码。
            panoptic_id += 1

        # 找到所有类别大于或等于11且ID为0的区域（这些区域是未被任何实例覆盖的“杂物”），这些区域将在后续处理中被忽略。
        # if thing classes have panoptic id == 0, ignore it
        # 创建一个布尔数组 ignore_inds，用于标识那些在全景分类中类别ID大于等于11 但没有实例ID的区域（即 panoptic_ids 为0的区域）。
        ignore_inds = (panoptic_cls >= 11) & (panoptic_ids == 0)

        # encode panoptic results
        panoptic_preds = (panoptic_cls & 0xFFFF) | (panoptic_ids << 16)
        panoptic_preds[ignore_inds] = self.semantic_classes  # 将标记为 ignore_inds 的区域设置为特定的语义类别
        panoptic_preds = panoptic_preds.astype(np.uint32)
        return panoptic_preds

    def get_gt_instances(self, semantic_labels, instance_labels):
        """Get gt instances for evaluation."""
        # convert to evaluation format 0: ignore, 1->N: valid
        label_shift = self.semantic_classes - self.instance_classes  # 计算语义类别数和实例类别数的差值
        semantic_labels = semantic_labels - label_shift + 1   # 将 semantic_labels 转换到新的评估格式。
        semantic_labels[semantic_labels < 0] = 0  # 将所有小于 0 的 semantic_labels 设置为 0，表示忽略这些标签。
        instance_labels += 1  # 将 instance_labels 增加 1，使得原本为 0 的标签变为 1，从而与新的 semantic_labels 格式一致。
        ignore_inds = instance_labels < 0  # 标记所有小于 0 的 instance_labels 索引，作为忽略索引。
        # scannet encoding rule  cannet 编码规则
        gt_ins = semantic_labels * 1000 + instance_labels
        gt_ins[ignore_inds] = 0
        gt_ins = gt_ins.cpu().numpy()
        return gt_ins

    @force_fp32(apply_to='feats')
    def clusters_voxelization(self,
                              clusters_idx,
                              clusters_offset,
                              feats,  # 稀疏卷积层输出的output_feats
                              coords,   # dalaaloader传入的 coords_float
                              scale,
                              spatial_shape,
                              rand_quantize=False):
        if clusters_idx.size(0) == 0:  # 如果 clusters_idx 的大小为0，创建一个虚拟的体素化张量和一个输入映射张量
            # create dummy tensors 创建一个假张量
            coords = torch.tensor(
                [[0, 0, 0, 0], [0, spatial_shape - 1, spatial_shape - 1, spatial_shape - 1]],
                dtype=torch.int,
                device='cuda')
            feats = feats[0:2]
            voxelization_feats = spconv.SparseConvTensor(feats, coords, [spatial_shape] * 3, 1)
            inp_map = feats.new_zeros((1, ), dtype=torch.long)
            return voxelization_feats, inp_map

        batch_idx = clusters_idx[:, 0].cuda().long()
        c_idxs = clusters_idx[:, 1].cuda()
        feats = feats[c_idxs.long()]
        coords = coords[c_idxs.long()]

        # 计算每个聚类的坐标范围（最大值和最小值）
        coords_min = sec_min(coords, clusters_offset.cuda())
        coords_max = sec_max(coords, clusters_offset.cuda())

        # 0.01 to ensure voxel_coords < spatial_shape  计算缩放因子
        clusters_scale = 1 / ((coords_max - coords_min) / spatial_shape).max(1)[0] - 0.01
        # 限制 clusters_scale 的值，使其最大值不超过提供的 scale。这样做是为了避免缩放因子过大，可能导致体素化结果的不稳定或不准确。
        clusters_scale = torch.clamp(clusters_scale, min=None, max=scale)

        coords_min = coords_min * clusters_scale[:, None]
        coords_max = coords_max * clusters_scale[:, None]
        clusters_scale = clusters_scale[batch_idx]
        coords = coords * clusters_scale[:, None]

        if rand_quantize:
            # after this, coords.long() will have some randomness
            range = coords_max - coords_min
            coords_min -= torch.clamp(spatial_shape - range - 0.001, min=0) * torch.rand(3).cuda()
            coords_min -= torch.clamp(spatial_shape - range + 0.001, max=0) * torch.rand(3).cuda()
        coords_min = coords_min[batch_idx]
        coords -= coords_min
        assert coords.shape.numel() == ((coords >= 0) * (coords < spatial_shape)).sum()
        coords = coords.long()
        coords = torch.cat([clusters_idx[:, 0].view(-1, 1).long(), coords.cpu()], 1)

        # 计算体素坐标的索引和映射，并使用 voxelization 函数对特征进行体素化处理。
        out_coords, inp_map, out_map = voxelization_idx(coords, int(clusters_idx[-1, 0]) + 1)
        out_feats = voxelization(feats, out_map.cuda())
        spatial_shape = [spatial_shape] * 3
        voxelization_feats = spconv.SparseConvTensor(out_feats,
                                                     out_coords.int().cuda(), spatial_shape,
                                                     int(clusters_idx[-1, 0]) + 1)
        # 返回一个稀疏卷积张量（voxelization_feats）和输入映射张量（inp_map
        return voxelization_feats, inp_map

    def get_batch_offsets(self, batch_idxs, bs):
        batch_offsets = torch.zeros(bs + 1).int().cuda()
        for i in range(bs):
            batch_offsets[i + 1] = batch_offsets[i] + (batch_idxs == i).sum()
        assert batch_offsets[-1] == batch_idxs.shape[0]
        return batch_offsets

    @force_fp32(apply_to=('x'))
    def global_pool(self, x, expand=False):
        indices = x.indices[:, 0]
        batch_counts = torch.bincount(indices)
        batch_offset = torch.cumsum(batch_counts, dim=0)
        pad = batch_offset.new_full((1, ), 0)
        batch_offset = torch.cat([pad, batch_offset]).int()
        x_pool = global_avg_pool(x.features, batch_offset)
        if not expand:
            return x_pool

        x_pool_expand = x_pool[indices.long()]
        x.features = torch.cat((x.features, x_pool_expand), dim=1)
        return x
