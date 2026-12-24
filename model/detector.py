"""SCRFD 检测器总装。

对照 insightface/detection/scrfd/mmdet/models/detectors/scrfd.py。
"""
import torch
import torch.nn as nn

import config as C

from .backbone import MobileNetV1, ResNetV1e
from .head import SCRFDHead
from .neck import PAFPN


class SCRFD(nn.Module):
    def __init__(self, backbone_cfg=None, neck_cfg=None, head_cfg=None,
                 arch=None):
        super().__init__()
        cfg = C.MODELS[arch] if arch else C.MODEL_CFG
        backbone_cfg = backbone_cfg or cfg['backbone']
        neck_cfg = neck_cfg or cfg['neck']
        head_cfg = head_cfg or cfg['head']

        btype = backbone_cfg.get('type', 'ResNetV1e')
        kwargs = {k: v for k, v in backbone_cfg.items() if k != 'type'}
        if btype == 'MobileNetV1':
            self.backbone = MobileNetV1(**kwargs)
        else:
            self.backbone = ResNetV1e(**kwargs)
        self.neck = PAFPN(**neck_cfg)
        self.bbox_head = SCRFDHead(**head_cfg)

    def extract_feat(self, img):
        feats = self.backbone(img)          # C2..C5
        return self.neck(feats)             # P3..P5

    def forward(self, img):
        return self.bbox_head(self.extract_feat(img))

    def forward_train(self, img, gt_bboxes, gt_labels, gt_keypointss):
        feats = self.extract_feat(img)
        return self.bbox_head.forward_train(
            feats, gt_bboxes, gt_labels, gt_keypointss)

    @torch.no_grad()
    def simple_test(self, img, score_thr=0.02, nms_iou_thr=0.45,
                    max_per_img=-1, img_size=None):
        """推理。img: (B,3,H,W) 已归一化。

        img_size=(w,h) 为有效图像区域（keep_ratio + pad 时的未 pad 尺寸），
        与官方测试管线一致；None 表示整幅输入都有效。

        Returns:
            list，每张图 (dets(N,5) xyxy+score, kps(N,10))。
        """
        cls_scores, bbox_preds, kps_preds = self(img)
        return self.bbox_head.get_bboxes(
            cls_scores, bbox_preds, kps_preds,
            score_thr=score_thr, nms_iou_thr=nms_iou_thr,
            max_per_img=max_per_img, img_size=img_size)
