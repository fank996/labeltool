"""PAFPN 颈部。

对照 insightface/detection/scrfd/mmdet/models/necks/{fpn,pafpn}.py。

配置 (scrfd_2.5g_bnkps):
    in_channels=[24,48,48,80], out_channels=24, start_level=1, num_outs=3
    **未传 norm_cfg / act_cfg** -> ConvModule 退化为纯卷积（有 bias、无 BN、无激活）

结构:
    lateral:  1x1 conv 48→24, 48→24, 80→24
    top-down: laterals[i-1] += upsample_nearest(laterals[i])
    fpn:      3x3 conv 24→24
    bottom-up: inter[i+1] += downsample_conv(3x3,s2)(inter[i])
    pafpn:    3x3 conv 24→24（除第 0 层外每层过一遍）
    共 3 个输出（stride 8/16/32）
"""
import torch.nn as nn
import torch.nn.functional as F

from .layers import ConvModule, xavier_uniform_init


class PAFPN(nn.Module):
    def __init__(self, in_channels=(24, 48, 48, 80), out_channels=24,
                 start_level=1, num_outs=3):
        super().__init__()
        self.in_channels = list(in_channels)
        self.out_channels = out_channels
        self.start_level = start_level
        self.num_ins = len(in_channels)
        self.backbone_end_level = self.num_ins
        self.num_outs = num_outs
        assert num_outs >= self.num_ins - start_level

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        for i in range(start_level, self.backbone_end_level):
            self.lateral_convs.append(
                ConvModule(in_channels[i], out_channels, 1,
                           norm_cfg=None, act_cfg=None))
            self.fpn_convs.append(
                ConvModule(out_channels, out_channels, 3, padding=1,
                           norm_cfg=None, act_cfg=None))

        # PAFPN 额外自底向上路径
        self.downsample_convs = nn.ModuleList()
        self.pafpn_convs = nn.ModuleList()
        for _ in range(start_level + 1, self.backbone_end_level):
            self.downsample_convs.append(
                ConvModule(out_channels, out_channels, 3, stride=2, padding=1,
                           norm_cfg=None, act_cfg=None))
            self.pafpn_convs.append(
                ConvModule(out_channels, out_channels, 3, padding=1,
                           norm_cfg=None, act_cfg=None))

        self.init_weights()

    def init_weights(self):
        # 对照 FPN.init_weights：对 neck 内所有 Conv2d 做 xavier_uniform
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                xavier_uniform_init(m)

    def forward(self, inputs):
        """inputs: 4 个 backbone 特征 (C2..C5)。"""
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # top-down
        used = len(laterals)
        for i in range(used - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_shape, mode='nearest')

        inter_outs = [self.fpn_convs[i](laterals[i]) for i in range(used)]

        # bottom-up
        for i in range(used - 1):
            inter_outs[i + 1] = inter_outs[i + 1] + \
                self.downsample_convs[i](inter_outs[i])

        outs = [inter_outs[0]]
        outs.extend([self.pafpn_convs[i - 1](inter_outs[i])
                     for i in range(1, used)])
        return tuple(outs)
