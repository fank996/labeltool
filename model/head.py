"""SCRFD 检测头（含 anchor 生成、ATSS 目标构建与损失计算）。

对照 insightface/detection/scrfd/mmdet/models/dense_heads/scrfd_head.py。

配置 (scrfd_2.5g_bnkps):
    num_classes=1, in_channels=24, stacked_convs=2, feat_channels=64
    norm=BN, cls_reg_share=True, strides_share=False, scale_mode=2 -> use_scale
    use_kps=True (NK=5), loss_dfl=False (不用 DFL，直接回归 4 个距离)
    anchors: ratios=[1], scales=[1,2], base_sizes=[16,64,256], strides=[8,16,32]
"""
import torch
import torch.nn as nn

import config as C
from core.anchors import AnchorGenerator, anchor_centers
from core.assigner import atss_assign
from core.ops import (bbox_overlaps, distance2bbox, distance2kps, kps2distance,
                      nms)
from losses import DIoULoss, QualityFocalLoss, SmoothL1Loss

from .layers import (ConvModule, DepthwiseSeparableConvModule, Scale,
                     normal_init)


class SCRFDHead(nn.Module):
    def __init__(self, num_classes=1, in_channels=24, stacked_convs=2,
                 feat_channels=64, strides=(8, 16, 32),
                 base_sizes=(16, 64, 256), anchor_scales=(1.0, 2.0),
                 topk=9, atss_mode=0, use_kps=True, nk=5,
                 dw_conv=False, use_scale=True,
                 strides_share=False, norm_cfg=None,
                 qfl_beta=2.0, qfl_weight=1.0, diou_weight=2.0,
                 kps_beta=1.0 / 9.0, kps_weight=0.1,
                 kps_visible_weight=1.0, kps_occluded_weight=0.5,
                 kps_invalid_weight=0.0,
                 init_std=0.01, cls_bias=-4.595):
        super().__init__()
        self.num_classes = num_classes
        self.cls_out_channels = num_classes          # sigmoid 单类
        self.use_kps = use_kps
        self.nk = nk
        self.topk = topk
        self.atss_mode = atss_mode
        self.strides = list(strides)
        self.dw_conv = dw_conv
        self.use_scale = use_scale
        self.strides_share = bool(strides_share)
        self.norm_cfg = norm_cfg if norm_cfg is not None else dict(type='BN')
        self.kps_visible_weight = float(kps_visible_weight)
        self.kps_occluded_weight = float(kps_occluded_weight)
        self.kps_invalid_weight = float(kps_invalid_weight)
        self.init_std = float(init_std)
        self.cls_bias = float(cls_bias)

        self.anchor_generator = AnchorGenerator(
            base_sizes=base_sizes, scales=anchor_scales, strides=strides)
        self.num_anchors = self.anchor_generator.num_anchors

        # strides_share=True 时所有 stride 共享一套堆叠卷积与输出卷积
        # （官方 ModuleDict 键为 '0'，例如 34g 权重 cls_stride_convs.0.* /
        # stride_cls.0.* / stride_reg.0.*）；False 时每个 stride 各一套。
        conv_strides = [0] if self.strides_share else list(self.strides)
        self.cls_convs = nn.ModuleDict()
        self.stride_cls = nn.ModuleDict()
        self.stride_reg = nn.ModuleDict()
        if self.use_kps:
            self.stride_kps = nn.ModuleDict()
        for stride in conv_strides:
            key = str(stride)
            convs = nn.ModuleList()
            last_ch = in_channels
            for _ in range(stacked_convs):
                if self.dw_conv:
                    convs.append(DepthwiseSeparableConvModule(
                        last_ch, feat_channels, 3, padding=1,
                        norm_cfg=self.norm_cfg, act_cfg=dict(type='ReLU')))
                else:
                    convs.append(ConvModule(
                        last_ch, feat_channels, 3, padding=1,
                        norm_cfg=self.norm_cfg, act_cfg=dict(type='ReLU')))
                last_ch = feat_channels
            self.cls_convs[key] = convs

            self.stride_cls[key] = nn.Conv2d(
                feat_channels, self.cls_out_channels * self.num_anchors, 3,
                padding=1)
            self.stride_reg[key] = nn.Conv2d(
                feat_channels, 4 * self.num_anchors, 3, padding=1)
            if self.use_kps:
                self.stride_kps[key] = nn.Conv2d(
                    feat_channels, self.nk * 2 * self.num_anchors, 3, padding=1)

        # scale_mode=2 -> 每个 stride 一个可学习缩放（只作用于 bbox_pred）
        # 500M 的 scale_mode=0 -> use_scale=False
        self.scales = nn.ModuleList(
            [Scale(1.0) for _ in self.strides] if use_scale else [])

        # 损失
        self.loss_cls = QualityFocalLoss(beta=qfl_beta, loss_weight=qfl_weight)
        self.loss_bbox = DIoULoss(loss_weight=diou_weight)
        self.loss_kps = SmoothL1Loss(beta=kps_beta, loss_weight=kps_weight)

        self._anchor_cache = {}
        self._center_cache = {}
        self.init_weights()

    # ------------------------------------------------------------ 初始化
    def init_weights(self):
        # 对照 scrfd_head.py:220-250
        std = self.init_std
        for convs in self.cls_convs.values():
            for m in convs:
                if self.dw_conv:
                    normal_init(m.depthwise_conv.conv, std=std)
                    normal_init(m.pointwise_conv.conv, std=std)
                else:
                    normal_init(m.conv, std=std)
        bias_cls = self.cls_bias
        for conv in self.stride_cls.values():
            normal_init(conv, std=std, bias=bias_cls)
        for conv in self.stride_reg.values():
            normal_init(conv, std=std)
        if self.use_kps:
            for conv in self.stride_kps.values():
                normal_init(conv, std=std)

    # ------------------------------------------------------------ 前向
    def forward(self, feats):
        cls_scores, bbox_preds, kps_preds = [], [], []
        for i, stride in enumerate(self.strides):
            scale = self.scales[i] if self.use_scale else None
            cls_score, bbox_pred, kps_pred = self.forward_single(
                feats[i], scale, stride)
            cls_scores.append(cls_score)
            bbox_preds.append(bbox_pred)
            kps_preds.append(kps_pred)
        return cls_scores, bbox_preds, kps_preds

    def forward_single(self, x, scale, stride):
        key = '0' if self.strides_share else str(stride)
        cls_feat = x
        for conv in self.cls_convs[key]:
            cls_feat = conv(cls_feat)
        reg_feat = cls_feat                      # cls_reg_share=True

        cls_score = self.stride_cls[key](cls_feat)
        bbox_pred = self.stride_reg[key](reg_feat)
        if scale is not None:
            bbox_pred = scale(bbox_pred)
        if self.use_kps:
            kps_pred = self.stride_kps[key](reg_feat)
        else:
            kps_pred = bbox_pred.new_zeros(
                (bbox_pred.shape[0], self.nk * 2,
                 bbox_pred.shape[2], bbox_pred.shape[3]))
        return cls_score, bbox_pred, kps_pred

    # ------------------------------------------------------------ anchors
    def get_anchors(self, featmap_sizes, device):
        key = (tuple((int(h), int(w)) for h, w in featmap_sizes), str(device))
        if key not in self._anchor_cache:
            self._anchor_cache[key] = self.anchor_generator.grid_anchors(
                featmap_sizes, device=device)
        return self._anchor_cache[key]

    def get_anchor_centers(self, featmap_sizes, device):
        """各层 anchor 中心 / stride（缓存在特征图尺寸与设备上）。"""
        key = (tuple((int(h), int(w)) for h, w in featmap_sizes), str(device))
        if key not in self._center_cache:
            anchors = self.get_anchors(featmap_sizes, device)
            self._center_cache[key] = [
                anchor_centers(a) / stride
                for a, stride in zip(anchors, self.strides)]
        return self._center_cache[key]

    # ------------------------------------------------------------ 目标
    def _get_targets_single(self, flat_anchors, num_level_anchors,
                            gt_bboxes, gt_labels, gt_keypoints):
        assigned = atss_assign(flat_anchors, num_level_anchors, gt_bboxes,
                               topk=self.topk, mode=self.atss_mode)
        A = flat_anchors.size(0)
        kp_dim = self.nk * 2
        labels = flat_anchors.new_full((A,), self.num_classes, dtype=torch.long)
        label_weights = flat_anchors.new_zeros((A,), dtype=torch.float)
        bbox_targets = flat_anchors.new_zeros((A, 4))
        kps_targets = flat_anchors.new_zeros((A, kp_dim))
        kps_weights = flat_anchors.new_zeros((A, kp_dim))

        pos_inds = (assigned > 0).nonzero().squeeze(1)
        neg_inds = (assigned == 0).nonzero().squeeze(1)

        if pos_inds.numel() > 0:
            gt_inds = assigned[pos_inds] - 1
            bbox_targets[pos_inds] = gt_bboxes[gt_inds]
            labels[pos_inds] = 0 if gt_labels is None else gt_labels[gt_inds]
            label_weights[pos_inds] = 1.0
            if self.use_kps:
                gt_kp = gt_keypoints[gt_inds]              # (P,5,3)
                gt_xy = gt_kp[:, :, :2]                    # (P,5,2)
                raw_v = gt_kp[:, :, 2]                     # 0=未标注 1=遮挡 2=可见
                point_valid = (raw_v > 0).float()
                # 逐点可见性权重由 config 传入：
                # v=2 -> visible, v=1 -> occluded, v=0 -> invalid
                point_w = torch.where(
                    raw_v >= 2,
                    torch.full_like(raw_v, self.kps_visible_weight),
                    torch.where(
                        raw_v > 0,
                        torch.full_like(raw_v, self.kps_occluded_weight),
                        torch.full_like(raw_v, self.kps_invalid_weight)))
                # 缺失点（v=0）目标坐标清零，避免 (0,0) 等无效目标干扰
                gt_xy = gt_xy * point_valid[:, :, None]
                kps_targets[pos_inds] = gt_xy.reshape(-1, kp_dim)
                # 逐点权重复制到 x/y 两维 -> (P,10)
                kps_weights[pos_inds] = point_w.repeat_interleave(2, dim=1)
        if neg_inds.numel() > 0:
            label_weights[neg_inds] = 1.0
        return (labels, label_weights, bbox_targets, kps_targets,
                kps_weights, pos_inds.numel())

    # ------------------------------------------------------------ 单层损失
    def loss_single(self, anchors, cls_score, bbox_pred, kps_pred,
                    labels, label_weights, bbox_targets, kps_targets,
                    kps_weights, stride, num_total_samples):
        kp_dim = self.nk * 2
        anchors = anchors.reshape(-1, 4)
        cls_score = cls_score.permute(0, 2, 3, 1).reshape(
            -1, self.cls_out_channels)
        bbox_pred = bbox_pred.permute(0, 2, 3, 1).reshape(-1, 4)
        bbox_targets = bbox_targets.reshape(-1, 4)
        labels = labels.reshape(-1)
        label_weights = label_weights.reshape(-1)
        kps_pred = kps_pred.permute(0, 2, 3, 1).reshape(-1, kp_dim)
        kps_targets = kps_targets.reshape(-1, kp_dim)
        kps_weights = kps_weights.reshape(-1, kp_dim)

        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0) & (labels < bg_class_ind)).nonzero().squeeze(1)
        score = label_weights.new_zeros(labels.shape)

        if pos_inds.numel() > 0:
            pos_bbox_targets = bbox_targets[pos_inds]
            pos_bbox_pred = bbox_pred[pos_inds]
            pos_anchors = anchors[pos_inds]
            pos_anchor_centers = anchor_centers(pos_anchors) / stride

            weight_targets = cls_score.detach().sigmoid().max(dim=1)[0][pos_inds]
            pos_decode_bbox_targets = pos_bbox_targets / stride
            pos_decode_bbox_pred = distance2bbox(pos_anchor_centers, pos_bbox_pred)

            if self.use_kps:
                pos_kps_targets = kps_targets[pos_inds]
                pos_kps_pred = kps_pred[pos_inds]
                # 逐点权重 × 分类置信度权重，每个坐标独立（P,10）
                pos_kps_weights = kps_weights[pos_inds] * \
                    weight_targets[:, None]
                pos_decode_kps_targets = kps2distance(
                    pos_anchor_centers, pos_kps_targets / stride)
                pos_decode_kps_pred = pos_kps_pred

            score[pos_inds] = bbox_overlaps(
                pos_decode_bbox_pred.detach(), pos_decode_bbox_targets,
                is_aligned=True)

            loss_bbox = self.loss_bbox(
                pos_decode_bbox_pred, pos_decode_bbox_targets,
                weight=weight_targets, avg_factor=1.0)
            if self.use_kps:
                loss_kps = self.loss_kps(
                    pos_decode_kps_pred, pos_decode_kps_targets,
                    weight=pos_kps_weights, avg_factor=1.0)
            else:
                loss_kps = kps_pred.sum() * 0
        else:
            loss_bbox = bbox_pred.sum() * 0
            loss_kps = kps_pred.sum() * 0
            weight_targets = cls_score.new_zeros(1)

        loss_cls = self.loss_cls(
            cls_score, (labels, score), weight=label_weights,
            avg_factor=num_total_samples)
        return loss_cls, loss_bbox, loss_kps, weight_targets.sum()

    # ------------------------------------------------------------ 训练入口
    def forward_train(self, feats, gt_bboxes_list, gt_labels_list,
                      gt_keypointss_list):
        """返回 {'loss_cls', 'loss_bbox', 'loss_kps'} 三个标量。"""
        cls_scores, bbox_preds, kps_preds = self(feats)
        featmap_sizes = [s.shape[-2:] for s in cls_scores]
        device = cls_scores[0].device
        anchors = self.get_anchors(featmap_sizes, device)
        num_level_anchors = [a.size(0) for a in anchors]
        flat_anchors = torch.cat(anchors, dim=0)

        # 每张图独立构建目标
        targets = [
            self._get_targets_single(flat_anchors, num_level_anchors,
                                     gt_bboxes_list[i], gt_labels_list[i],
                                     gt_keypointss_list[i])
            for i in range(len(gt_bboxes_list))
        ]
        labels_all = torch.stack([t[0] for t in targets], 0)
        lw_all = torch.stack([t[1] for t in targets], 0)
        bt_all = torch.stack([t[2] for t in targets], 0)
        kt_all = torch.stack([t[3] for t in targets], 0)
        kw_all = torch.stack([t[4] for t in targets], 0)

        num_total_pos = sum(max(t[5], 1) for t in targets)
        num_total_samples = max(float(num_total_pos), 1.0)

        losses_cls, losses_bbox, losses_kps, weight_sums = [], [], [], []
        start = 0
        batch = labels_all.size(0)
        for lvl, stride in enumerate(self.strides):
            n = num_level_anchors[lvl]
            sl = slice(start, start + n)
            lvl_anchors = anchors[lvl].unsqueeze(0).expand(batch, -1, -1)
            loss_cls, loss_bbox, loss_kps, wsum = self.loss_single(
                lvl_anchors, cls_scores[lvl], bbox_preds[lvl], kps_preds[lvl],
                labels_all[:, sl], lw_all[:, sl], bt_all[:, sl],
                kt_all[:, sl], kw_all[:, sl], stride, num_total_samples)
            losses_cls.append(loss_cls)
            losses_bbox.append(loss_bbox)
            losses_kps.append(loss_kps)
            weight_sums.append(wsum)
            start += n

        avg_factor = sum(weight_sums).clamp(min=1e-6)
        losses_bbox = [l / avg_factor for l in losses_bbox]
        losses_kps = [l / avg_factor for l in losses_kps]

        return {
            'loss_cls': sum(losses_cls),
            'loss_bbox': sum(losses_bbox),
            'loss_kps': sum(losses_kps),
        }

    # ------------------------------------------------------------ 推理
    @torch.no_grad()
    def get_bboxes(self, cls_scores, bbox_preds, kps_preds,
                   score_thr=0.02, nms_iou_thr=0.45, max_per_img=-1,
                   img_size=None):
        """解码所有层 -> 分数过滤 -> NMS。

        注意：训练目标是特征图空间的偏移，解码后必须乘回 stride。
        img_size=(w,h) 为有效图像区域（未 pad 部分），与官方
        ``distance2bbox(max_shape=img_shape)`` 一致；None 则裁剪到输入尺寸。

        Returns:
            list，每张图 (dets(N,5) xyxy+score, kps(N,10) 输入空间像素坐标)。
        """
        featmap_sizes = [s.shape[-2:] for s in cls_scores]
        anchors = self.get_anchors(featmap_sizes, cls_scores[0].device)
        centers_all = self.get_anchor_centers(
            featmap_sizes, cls_scores[0].device)
        batch = cls_scores[0].size(0)
        # img_size 可以是单个 (w,h)，也可以是每张图一个 (w,h) 的列表
        per_image_size = (isinstance(img_size, (list, tuple)) and
                          len(img_size) == batch and batch > 0 and
                          isinstance(img_size[0], (list, tuple)))
        results = []
        for b in range(batch):
            size_b = img_size[b] if per_image_size else img_size
            boxes, kpss, scores = [], [], []
            for lvl, stride in enumerate(self.strides):
                cls = cls_scores[lvl][b].permute(1, 2, 0).reshape(-1).sigmoid()
                reg = bbox_preds[lvl][b].permute(1, 2, 0).reshape(-1, 4)
                centers = centers_all[lvl]
                bx = distance2bbox(centers, reg) * stride
                if size_b is not None:
                    ew, eh = size_b
                    bx[:, [0, 2]] = bx[:, [0, 2]].clamp(0, ew)
                    bx[:, [1, 3]] = bx[:, [1, 3]].clamp(0, eh)
                boxes.append(bx)
                if self.use_kps:
                    kp = kps_preds[lvl][b].permute(1, 2, 0).reshape(
                        -1, self.nk * 2)
                    kpss.append(distance2kps(centers, kp) * stride)
                else:
                    kpss.append(bx.new_zeros((bx.shape[0], self.nk * 2)))
                scores.append(cls)
            boxes = torch.cat(boxes)
            kpss = torch.cat(kpss)
            scores = torch.cat(scores)

            keep = scores > score_thr
            boxes = boxes[keep]
            kpss = kpss[keep]
            scores = scores[keep]
            if boxes.numel() == 0:
                results.append((boxes.new_zeros((0, 5)), kpss))
                continue
            dets = torch.cat([boxes, scores[:, None]], dim=1)
            keep = nms(dets, nms_iou_thr)
            dets = dets[keep]
            kpss = kpss[keep]
            # 丢弃面积占图像面积比 < INFER_MIN_AREA_RATIO(0.02%) 的预测框
            if size_b is not None:
                area_ref = float(size_b[0]) * float(size_b[1])
            else:
                area_ref = float(
                    cls_scores[0].shape[-1] * self.strides[0]) * float(
                    cls_scores[0].shape[-2] * self.strides[0])
            if dets.numel() > 0:
                bw = dets[:, 2] - dets[:, 0]
                bh = dets[:, 3] - dets[:, 1]
                area_keep = (bw * bh) >= (C.INFER_MIN_AREA_RATIO * area_ref)
                dets = dets[area_keep]
                kpss = kpss[area_keep]
            if max_per_img > 0:
                dets = dets[:max_per_img]
                kpss = kpss[:max_per_img]
            results.append((dets, kpss))
        return results
