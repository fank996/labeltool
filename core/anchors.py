"""Anchor 生成器。

对照 insightface/detection/scrfd/mmdet/core/anchor/anchor_generator.py 的
gen_single_level_base_anchors / single_level_grid_anchors。

配置对应:
    ratios=[1.0], scales=[1, 2], base_sizes=[16, 64, 256], strides=[8, 16, 32]
    center_offset=0  -> 基础 anchor 以原点为中心，网格位置 = index * stride
    每位置 2 个 anchor，顺序为 scale=1 在前、scale=2 在后（scale_major）
"""
import torch


class AnchorGenerator:
    def __init__(self, base_sizes=(16, 64, 256), scales=(1.0, 2.0),
                 strides=(8, 16, 32), ratios=(1.0,)):
        assert len(base_sizes) == len(strides)
        self.base_sizes = list(base_sizes)
        self.scales = list(scales)
        self.strides = [(s, s) if isinstance(s, int) else tuple(s) for s in strides]
        self.ratios = list(ratios)
        self.num_anchors = len(scales) * len(ratios)
        self.base_anchors = [self._base_anchors(b) for b in self.base_sizes]

    def _base_anchors(self, base_size):
        """单层基础 anchors，形状 (num_anchors, 4)，中心在 (0, 0)。"""
        w = h = float(base_size)
        anchors = []
        # ratios 只有 1.0，w_ratios = h_ratios = 1
        for ratio in self.ratios:
            h_ratio = ratio ** 0.5
            w_ratio = 1.0 / h_ratio
            for scale in self.scales:          # scale_major=True 的顺序
                ws = w * w_ratio * scale
                hs = h * h_ratio * scale
                anchors.append([-0.5 * ws, -0.5 * hs, 0.5 * ws, 0.5 * hs])
        return torch.tensor(anchors, dtype=torch.float32)

    def grid_anchors(self, featmap_sizes, device='cuda'):
        """按特征图尺寸展开 anchors。

        Args:
            featmap_sizes: [(H0, W0), (H1, W1), ...]
        Returns:
            list[Tensor]，每层形状 (H*W*num_anchors, 4)

        顺序与 head 输出 (N, C, H, W) -> permute(0,2,3,1) 展平后的顺序一致:
        y 外层、x 内层、每个位置 num_anchors 个 anchor。
        """
        out = []
        for i, (feat_h, feat_w) in enumerate(featmap_sizes):
            stride_x, stride_y = self.strides[i]
            shift_x = torch.arange(feat_w, device=device, dtype=torch.float32) * stride_x
            shift_y = torch.arange(feat_h, device=device, dtype=torch.float32) * stride_y
            # row-major meshgrid: 先 y 后 x
            shift_xx = shift_x.repeat(feat_h)
            shift_yy = shift_y.view(-1, 1).repeat(1, feat_w).view(-1)
            shifts = torch.stack([shift_xx, shift_yy, shift_xx, shift_yy], dim=-1)
            base = self.base_anchors[i].to(device)
            all_anchors = (base[None, :, :] + shifts[:, None, :]).view(-1, 4)
            out.append(all_anchors)
        return out

    def num_levels(self):
        return len(self.base_sizes)


def anchor_centers(anchors):
    """(n, 4) xyxy -> (n, 2) 中心点。"""
    cx = (anchors[:, 2] + anchors[:, 0]) / 2
    cy = (anchors[:, 3] + anchors[:, 1]) / 2
    return torch.stack([cx, cy], dim=-1)
