"""SCRFD 训练用的三个损失，逐行对照 mmdet 实现。

对照:
    mmdet/models/losses/gfocal_loss.py   (QualityFocalLoss)
    mmdet/models/losses/iou_loss.py      (DIoULoss)
    mmdet/models/losses/smooth_l1_loss.py (SmoothL1Loss)
    mmdet/models/losses/utils.py          (weight_reduce_loss)
"""
import torch
import torch.nn.functional as F


def reduce_loss(loss, reduction):
    if reduction == 'none':
        return loss
    if reduction == 'mean':
        return loss.mean()
    if reduction == 'sum':
        return loss.sum()
    raise ValueError(reduction)


def weight_reduce_loss(loss, weight=None, reduction='mean', avg_factor=None):
    """按 mmdet 的语义加权并归约。

    - weight 先逐元素相乘；
    - avg_factor 不为 None 且 reduction=='mean' 时用 ``loss.sum()/avg_factor``
      （而不是 loss.mean()）。
    """
    if weight is not None:
        loss = loss * weight
    if avg_factor is None:
        return reduce_loss(loss, reduction)
    if reduction == 'mean':
        return loss.sum() / avg_factor
    if reduction != 'none':
        raise ValueError('avg_factor can not be used with reduction="sum"')
    return loss


# ---------------------------------------------------------------- QFL
def quality_focal_loss(pred, label, score, beta=2.0, weight=None,
                       reduction='mean', avg_factor=None):
    """Quality Focal Loss（GFL, arxiv 2006.04388）。

    Args:
        pred: (N, C) 分类 logits（C = 类别数 = 1）
        label: (N,) 目标类别，0 为前景，C 为背景
        score: (N,) 正样本的质量目标（解码预测框与 GT 的 IoU），负样本为 0
    """
    pred_sigmoid = pred.sigmoid()
    loss = F.binary_cross_entropy_with_logits(
        pred, torch.zeros_like(pred), reduction='none') * pred_sigmoid.pow(beta)

    bg_class_ind = pred.size(1)
    pos = ((label >= 0) & (label < bg_class_ind)).nonzero().squeeze(1)
    if pos.numel() > 0:
        pos_label = label[pos].long()
        scale_factor = score[pos] - pred_sigmoid[pos, pos_label]
        loss[pos, pos_label] = F.binary_cross_entropy_with_logits(
            pred[pos, pos_label], score[pos],
            reduction='none') * scale_factor.abs().pow(beta)

    loss = loss.sum(dim=1)
    return weight_reduce_loss(loss, weight, reduction, avg_factor)


# ---------------------------------------------------------------- DIoU
def diou_loss(pred, target, eps=1e-7):
    """Distance-IoU loss，输入 (n,4) xyxy。"""
    lt = torch.max(pred[:, :2], target[:, :2])
    rb = torch.min(pred[:, 2:], target[:, 2:])
    wh = (rb - lt).clamp(min=0)
    overlap = wh[:, 0] * wh[:, 1]

    ap = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    ag = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = ap + ag - overlap + eps
    ious = overlap / union

    enclose_x1y1 = torch.min(pred[:, :2], target[:, :2])
    enclose_x2y2 = torch.max(pred[:, 2:], target[:, 2:])
    enclose_wh = (enclose_x2y2 - enclose_x1y1).clamp(min=0)
    c2 = enclose_wh[:, 0] ** 2 + enclose_wh[:, 1] ** 2 + eps

    b1_x1, b1_y1 = pred[:, 0], pred[:, 1]
    b1_x2, b1_y2 = pred[:, 2], pred[:, 3]
    b2_x1, b2_y1 = target[:, 0], target[:, 1]
    b2_x2, b2_y2 = target[:, 2], target[:, 3]
    left = ((b2_x1 + b2_x2) - (b1_x1 + b1_x2)) ** 2 / 4
    right = ((b2_y1 + b2_y2) - (b1_y1 + b1_y2)) ** 2 / 4
    rho2 = left + right

    dious = ious - rho2 / c2
    return 1 - dious


# ---------------------------------------------------------------- SmoothL1
def smooth_l1_loss(pred, target, beta=1.0):
    assert beta > 0
    diff = (pred - target).abs()
    return torch.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta)


# ---------------------------------------------------------------- 包装类
class QualityFocalLoss:
    def __init__(self, beta=2.0, loss_weight=1.0, reduction='mean'):
        self.beta = beta
        self.loss_weight = loss_weight
        self.reduction = reduction

    def __call__(self, pred, target, weight=None, avg_factor=None):
        loss = quality_focal_loss(
            pred, target[0], target[1], beta=self.beta,
            weight=weight, reduction=self.reduction, avg_factor=avg_factor)
        return self.loss_weight * loss


class DIoULoss:
    def __init__(self, loss_weight=2.0, eps=1e-7, reduction='mean'):
        self.loss_weight = loss_weight
        self.eps = eps
        self.reduction = reduction

    def __call__(self, pred, target, weight=None, avg_factor=None):
        if weight is not None and not torch.any(weight > 0):
            return (pred * weight).sum()  # 无正样本时返回 0
        loss = diou_loss(pred, target, eps=self.eps)
        loss = weight_reduce_loss(loss, weight, self.reduction, avg_factor)
        return self.loss_weight * loss


class SmoothL1Loss:
    def __init__(self, beta=1.0 / 9.0, loss_weight=0.1, reduction='mean'):
        self.beta = beta
        self.loss_weight = loss_weight
        self.reduction = reduction

    def __call__(self, pred, target, weight=None, avg_factor=None):
        loss = smooth_l1_loss(pred, target, beta=self.beta)
        loss = weight_reduce_loss(loss, weight, self.reduction, avg_factor)
        return self.loss_weight * loss
