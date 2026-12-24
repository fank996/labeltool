"""SCRFD 推理用快速解码函数（从 scrfd_pytorch/eval_ckpts_csv.py 提取）。"""
import torch

import config as C
from core.ops import distance2bbox, nms as nms_wrap


def fast_get_bboxes(model, tensors, score_thr=0.02, nms_iou_thr=0.45,
                    img_size=None):
    """向量化解码 + 逐图 NMS，与 model.simple_test 输出逐元素一致但更快。"""
    head = model.bbox_head
    cls_scores, bbox_preds, kps_preds = model(tensors)
    featmap_sizes = [s.shape[-2:] for s in cls_scores]
    device = tensors.device
    dtype = tensors.dtype
    b = tensors.shape[0]
    centers_all = head.get_anchor_centers(featmap_sizes, device)
    if img_size is None:
        sizes_t = torch.tensor([[tensors.shape[-1], tensors.shape[-2]]] * b,
                               device=device, dtype=dtype)
    else:
        sizes_t = torch.tensor(img_size, device=device, dtype=dtype)
    ew = sizes_t[:, 0][:, None, None]
    eh = sizes_t[:, 1][:, None, None]

    all_boxes, all_kps, all_scores = [], [], []
    use_kps = bool(getattr(head, 'use_kps', True))
    for lvl, stride in enumerate(head.strides):
        cls = cls_scores[lvl].permute(0, 2, 3, 1).reshape(b, -1).sigmoid()
        reg = bbox_preds[lvl].permute(0, 2, 3, 1).reshape(b, -1, 4)
        c = centers_all[lvl].to(dtype=dtype)             # (N,2) / stride
        bx = distance2bbox(c.unsqueeze(0).expand(b, -1, -1), reg) * stride
        bx_x = bx[:, :, [0, 2]].clamp(max=ew).clamp(min=0)
        bx_y = bx[:, :, [1, 3]].clamp(max=eh).clamp(min=0)
        bx = torch.stack([bx_x[:, :, 0], bx_y[:, :, 0],
                          bx_x[:, :, 1], bx_y[:, :, 1]], dim=-1)
        if use_kps:
            kp = kps_preds[lvl].permute(0, 2, 3, 1).reshape(
                b, -1, head.nk * 2)
            kp2 = (kp.view(b, -1, head.nk, 2) + c[None, :, None, :]) * stride
            kp2 = kp2.reshape(b, -1, head.nk * 2)
        else:
            # box-only 模型（34g）无关键点输出，占位为零，调用方不应使用
            kp2 = bx.new_zeros((b, bx.shape[1], head.nk * 2))
        all_boxes.append(bx)
        all_kps.append(kp2)
        all_scores.append(cls)

    boxes = torch.cat(all_boxes, dim=1)
    kps = torch.cat(all_kps, dim=1)
    scores = torch.cat(all_scores, dim=1)
    sizes_f = sizes_t.float().cpu()
    results = []
    for i in range(b):
        mask = scores[i] > score_thr
        if not mask.any():
            results.append((boxes.new_zeros((0, 5)),
                            kps.new_zeros((0, head.nk * 2))))
            continue
        bb = boxes[i][mask]
        ss = scores[i][mask]
        kk = kps[i][mask]
        dets = torch.cat([bb, ss[:, None]], dim=1)
        keep = nms_wrap(dets, nms_iou_thr)
        dets = dets[keep]
        kk = kk[keep]
        if dets.dtype != torch.float32:
            dets = dets.float()
            kk = kk.float()
        # 丢弃面积占图像面积比 < INFER_MIN_AREA_RATIO(0.02%) 的预测框
        if dets.numel() > 0:
            area_ref = float(sizes_f[i, 0]) * float(sizes_f[i, 1])
            bw = dets[:, 2] - dets[:, 0]
            bh = dets[:, 3] - dets[:, 1]
            area_keep = (bw * bh) >= (float(C.INFER_MIN_AREA_RATIO) * area_ref)
            dets = dets[area_keep]
            kk = kk[area_keep]
        results.append((dets, kk))
    return results
