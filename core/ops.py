"""坐标变换与 IoU 的纯 PyTorch 实现。

对照:
    insightface/detection/scrfd/mmdet/core/bbox/transforms.py
    insightface/detection/scrfd/mmdet/core/bbox/iou_calculators/iou2d_calculator.py
"""
import torch


# ---------------------------------------------------------------- 编解码
def distance2bbox(points, distance, max_shape=None):
    """anchor 中心 (n,2) + 四边距离 (n,4) -> xyxy 框 (n,4)。"""
    x1 = points[..., 0] - distance[..., 0]
    y1 = points[..., 1] - distance[..., 1]
    x2 = points[..., 0] + distance[..., 2]
    y2 = points[..., 1] + distance[..., 3]
    if max_shape is not None:
        x1 = x1.clamp(min=0, max=max_shape[1])
        y1 = y1.clamp(min=0, max=max_shape[0])
        x2 = x2.clamp(min=0, max=max_shape[1])
        y2 = y2.clamp(min=0, max=max_shape[0])
    return torch.stack([x1, y1, x2, y2], dim=-1)


def distance2kps(points, distance, max_shape=None):
    """anchor 中心 (n,2) + 关键点偏移 (n,10) -> 关键点 (n,10)，x,y 交替。"""
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        if max_shape is not None:
            px = px.clamp(min=0, max=max_shape[1])
            py = py.clamp(min=0, max=max_shape[0])
        preds.append(px)
        preds.append(py)
    return torch.stack(preds, dim=-1)


def bbox2distance(points, bbox, max_dis=None, eps=0.1):
    """xyxy 框 (n,4) -> 相对 anchor 中心 (n,2) 的四边距离 (n,4)。"""
    left = points[:, 0] - bbox[:, 0]
    top = points[:, 1] - bbox[:, 1]
    right = bbox[:, 2] - points[:, 0]
    bottom = bbox[:, 3] - points[:, 1]
    if max_dis is not None:
        left = left.clamp(min=0, max=max_dis - eps)
        top = top.clamp(min=0, max=max_dis - eps)
        right = right.clamp(min=0, max=max_dis - eps)
        bottom = bottom.clamp(min=0, max=max_dis - eps)
    return torch.stack([left, top, right, bottom], dim=-1)


def kps2distance(points, kps, max_dis=None, eps=0.1):
    """关键点绝对坐标 (n,10) -> 相对 anchor 中心 (n,2) 的偏移 (n,10)。"""
    preds = []
    for i in range(0, kps.shape[1], 2):
        px = kps[:, i] - points[:, i % 2]
        py = kps[:, i + 1] - points[:, i % 2 + 1]
        if max_dis is not None:
            px = px.clamp(min=0, max=max_dis - eps)
            py = py.clamp(min=0, max=max_dis - eps)
        preds.append(px)
        preds.append(py)
    return torch.stack(preds, dim=-1)


# ---------------------------------------------------------------- IoU
def bbox_overlaps(bboxes1, bboxes2, mode='iou', is_aligned=False, eps=1e-6):
    """计算两组框的重叠度。

    Args:
        bboxes1: (n, 4) 或 (..., n, 4)，xyxy
        bboxes2: (m, 4) 或 (..., m, 4)
        mode: 'iou' 或 'iof'
        is_aligned: True 时逐对计算，返回 (n,)，否则返回 (n, m)

    与 mmdet 实现逐行对齐，包括 ``union = max(union, eps)``。
    """
    assert mode in ('iou', 'iof')
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (
        bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (
        bboxes2[..., 3] - bboxes2[..., 1])

    if is_aligned:
        lt = torch.max(bboxes1[..., :2], bboxes2[..., :2])
        rb = torch.min(bboxes1[..., 2:], bboxes2[..., 2:])
        wh = (rb - lt).clamp(min=0)
        overlap = wh[..., 0] * wh[..., 1]
        if mode == 'iou':
            union = area1 + area2 - overlap
        else:
            union = area1
    else:
        lt = torch.max(bboxes1[..., :, None, :2], bboxes2[..., None, :, :2])
        rb = torch.min(bboxes1[..., :, None, 2:], bboxes2[..., None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        overlap = wh[..., 0] * wh[..., 1]
        if mode == 'iou':
            union = area1[..., None] + area2[..., None, :] - overlap
        else:
            union = area1[..., None]

    eps_t = union.new_tensor([eps])
    union = torch.max(union, eps_t)
    return overlap / union


def nms(dets, iou_thr=0.45):
    """单类 NMS。

    优先用 torchvision.ops.nms（GPU 加速，C++ 实现）；不可用时退回
    纯 PyTorch 实现。两者 IoU 定义一致（无 +1）。

    Args:
        dets: (N, 5)，前 4 列为 xyxy，第 5 列为分数
        iou_thr: 保留框与已保留框的 IoU 上限

    Returns:
        keep: (K,) 按分数从高到低排列的索引
    """
    if dets.numel() == 0:
        return dets.new_zeros((0,), dtype=torch.long)
    try:
        from torchvision.ops import nms as _tv_nms
        return _tv_nms(dets[:, :4], dets[:, 4], iou_thr)
    except ImportError:
        pass
    order = dets[:, 4].argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        lt = torch.max(dets[i, :2], dets[rest, :2])
        rb = torch.min(dets[i, 2:4], dets[rest, 2:4])
        wh = (rb - lt).clamp(min=0)
        inter = wh[:, 0] * wh[:, 1]
        area_i = (dets[i, 2] - dets[i, 0]) * (dets[i, 3] - dets[i, 1])
        area_r = (dets[rest, 2] - dets[rest, 0]) * (dets[rest, 3] - dets[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-6)
        order = rest[iou <= iou_thr]
    return torch.stack(keep)
