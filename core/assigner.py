"""ATSS 正负样本分配。

对照 insightface/detection/scrfd/mmdet/core/bbox/assigners/atss_assigner.py。

配置: topk=9, mode=0, ignore_iof_thr=-1（本数据无 ignore 框，
      gt_bboxes_ignore 恒为空，故省略 ignore 分支）。
"""
import torch

from .ops import bbox_overlaps

INF = 100000000


@torch.no_grad()
def atss_assign(anchors, num_level_anchors, gt_bboxes, topk=9, mode=0):
    """为每张图的 anchors 分配 GT。

    Args:
        anchors: (A, 4) 全部层的 anchors（xyxy，像素）
        num_level_anchors: list[int]，每层 anchor 数
        gt_bboxes: (G, 4) xyxy
        topk: 每层每 GT 选最近 anchor 数
        mode: 0 -> 中心必须落在 GT 内（按面积归一化后 > 0.001）
              1 -> > -0.25，2 -> > -0.15（SCRFD 备用阈值）

    Returns:
        assigned_gt_inds: (A,) long。0 = 负样本，i+1 = 匹配到第 i 个 GT。
    """
    num_gt = gt_bboxes.size(0)
    num_bboxes = anchors.size(0)
    device = anchors.device

    assigned_gt_inds = anchors.new_zeros((num_bboxes,), dtype=torch.long)
    if num_gt == 0 or num_bboxes == 0:
        return assigned_gt_inds

    overlaps = bbox_overlaps(anchors, gt_bboxes)                 # (A, G)

    # GT 中心与面积（面积开方后用于归一化中心到边的距离）
    gt_cx = (gt_bboxes[:, 0] + gt_bboxes[:, 2]) / 2.0
    gt_cy = (gt_bboxes[:, 1] + gt_bboxes[:, 3]) / 2.0
    gt_points = torch.stack((gt_cx, gt_cy), dim=1)
    gt_w = gt_bboxes[:, 2] - gt_bboxes[:, 0]
    gt_h = gt_bboxes[:, 3] - gt_bboxes[:, 1]
    gt_area = torch.sqrt(torch.clamp(gt_w * gt_h, min=1e-4))

    # anchor 中心
    bbox_cx = (anchors[:, 0] + anchors[:, 2]) / 2.0
    bbox_cy = (anchors[:, 1] + anchors[:, 3]) / 2.0
    bbox_points = torch.stack((bbox_cx, bbox_cy), dim=1)

    distances = (bbox_points[:, None, :] - gt_points[None, :, :]).pow(2).sum(-1).sqrt()

    # 每层为每个 GT 选 topk 个最近 anchor
    candidate_idxs = []
    start_idx = 0
    for bboxes_per_level in num_level_anchors:
        end_idx = start_idx + bboxes_per_level
        distances_per_level = distances[start_idx:end_idx, :]
        selectable_k = min(topk, bboxes_per_level)
        _, topk_idxs = distances_per_level.topk(selectable_k, dim=0, largest=False)
        candidate_idxs.append(topk_idxs + start_idx)
        start_idx = end_idx
    candidate_idxs = torch.cat(candidate_idxs, dim=0)            # (K*L, G)

    # 候选的 IoU 均值+标准差作为自适应阈值
    candidate_overlaps = overlaps[candidate_idxs, torch.arange(num_gt, device=device)]
    overlaps_mean_per_gt = candidate_overlaps.mean(0)
    overlaps_std_per_gt = candidate_overlaps.std(0)             # torch 默认无偏
    overlaps_thr_per_gt = overlaps_mean_per_gt + overlaps_std_per_gt
    is_pos = candidate_overlaps >= overlaps_thr_per_gt[None, :]

    # 中心约束：anchor 中心到 GT 四边的最小距离 / sqrt(area)
    # candidate_idxs: (K*L, G)，每列对应一个 GT
    cx_c = bbox_cx[candidate_idxs]                    # (K*L, G)
    cy_c = bbox_cy[candidate_idxs]
    left = cx_c - gt_bboxes[:, 0]
    top = cy_c - gt_bboxes[:, 1]
    right = gt_bboxes[:, 2] - cx_c
    bottom = gt_bboxes[:, 3] - cy_c

    dist_min = torch.stack([left, top, right, bottom],
                           dim=-1).min(dim=-1)[0]      # (K*L, G)
    dist_min = dist_min / gt_area
    if mode == 0:
        is_in_gts = dist_min > 0.001
    elif mode == 1:
        is_in_gts = dist_min > -0.25
    elif mode == 2:
        is_in_gts = dist_min > -0.15
    else:
        raise ValueError('unsupported atss mode: %s' % mode)

    is_pos = is_pos & is_in_gts

    # 同一 anchor 命中多个 GT 时保留 IoU 最大的
    overlaps_inf = torch.full((num_gt, num_bboxes), -INF,
                              dtype=overlaps.dtype, device=device)
    rows, cols = torch.nonzero(is_pos, as_tuple=True)
    sel_anchor = candidate_idxs[rows, cols]
    overlaps_inf[cols, sel_anchor] = overlaps[sel_anchor, cols]

    max_overlaps, argmax_overlaps = overlaps_inf.max(dim=0)
    mask = max_overlaps != -INF
    assigned_gt_inds[mask] = argmax_overlaps[mask] + 1
    return assigned_gt_inds
