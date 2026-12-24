"""ResNetV1e 骨干网络。

对照 insightface/detection/scrfd/mmdet/models/backbones/resnet.py 与
mmdet/models/utils/res_layer.py 的 avg_down 下采样。

配置 (scrfd_2.5g_bnkps):
    base_channels=24, deep_stem=True, avg_down=True, no_pool33=True
    stage_blocks=(3,5,3,2), stage_planes=(24,48,48,80), strides=(1,2,2,2)
    out_indices=(0,1,2,3)

结构:
    stem:  Conv3x3(3→12,s2)+BN+ReLU → Conv3x3(12→12)+BN+ReLU
           → Conv3x3(12→24)+BN+ReLU        (stem_channels = base_channels = 24)
    pool:  MaxPool2d(2, 2, 0)               (no_pool33=True，注意不是 3x3)
    stage0: 3×BasicBlock(24, s1)   → stride 4,  24ch
    stage1: 5×BasicBlock(24→48,s2) → stride 8,  48ch
    stage2: 3×BasicBlock(48→48,s2) → stride 16, 48ch
    stage3: 2×BasicBlock(48→80,s2) → stride 32, 80ch
"""
import torch.nn as nn

from .layers import constant_init, kaiming_init


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)


class Bottleneck(nn.Module):
    """ResNet Bottleneck（34g 使用，expansion=4）。"""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.relu(out)


def _make_avg_down(inplanes, planes, stride):
    """avg_down 下采样：AvgPool(stride) + Conv1x1 + BN。

    注意官方 ResLayer 在 avg_down=True 时即使 stride=1 也会插入
    AvgPool2d(1, 1)（Bottleneck 第一级通道扩展时会走到），因此这里
    总是保留 AvgPool，保证 downsample.1/downsample.2 的 key 与官方权重一致。
    """
    return nn.Sequential(
        nn.AvgPool2d(kernel_size=stride, stride=stride,
                     ceil_mode=True, count_include_pad=False),
        nn.Conv2d(inplanes, planes, 1, bias=False),
        nn.BatchNorm2d(planes),
    )


class ResNetV1e(nn.Module):
    def __init__(self, base_channels=24, stage_blocks=(3, 5, 3, 2),
                 stage_planes=(24, 48, 48, 80), strides=(1, 2, 2, 2),
                 out_indices=(0, 1, 2, 3), block='BasicBlock'):
        super().__init__()
        assert block in ('BasicBlock', 'Bottleneck'), block
        block_cls = Bottleneck if block == 'Bottleneck' else BasicBlock
        self.block = block
        stem = base_channels
        self.stem_channels = stem
        self.out_indices = tuple(out_indices)

        # deep stem：三个 3x3
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem // 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem // 2), nn.ReLU(inplace=True),
            nn.Conv2d(stem // 2, stem // 2, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem // 2), nn.ReLU(inplace=True),
            nn.Conv2d(stem // 2, stem, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem), nn.ReLU(inplace=True),
        )
        # no_pool33=True -> 2x2 maxpool
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.stages = nn.ModuleList()
        inplanes = stem
        for num_blocks, planes, stride in zip(stage_blocks, stage_planes, strides):
            blocks = []
            outplanes = planes * block_cls.expansion
            downsample = None
            if stride != 1 or inplanes != outplanes:
                downsample = _make_avg_down(inplanes, outplanes, stride)
            blocks.append(block_cls(inplanes, planes, stride, downsample))
            inplanes = outplanes
            for _ in range(1, num_blocks):
                blocks.append(block_cls(inplanes, planes, 1, None))
            self.stages.append(nn.Sequential(*blocks))

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                kaiming_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                constant_init(m, 1)
        # zero_init_residual=True: BasicBlock 第 2 个 BN / Bottleneck 第 3 个 BN 置 0
        for m in self.modules():
            if isinstance(m, Bottleneck):
                constant_init(m.bn3, 0)
            elif isinstance(m, BasicBlock):
                constant_init(m.bn2, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.maxpool(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)


class MobileNetV1(nn.Module):
    """MobileNetV1（SCRFD-500M 的 backbone）。

    对照 insightface/detection/scrfd/mmdet/models/backbones/mobilenet.py。
    layerN 的命名与官方完全一致，官方权重可直接按 key 加载。

    配置 (scrfd_500m_bnkps):
        stage_blocks=(2,3,2,6), stage_planes=(16,16,40,72,152,288)
        stem = conv_bn(3→16,s2) + conv_dw(16→16,s1)
        layer1..4: 首个 conv_dw 步长 2，其余步长 1
        输出 layer1..4 的通道 = [40,72,152,288]
    """

    def __init__(self, stage_blocks=(2, 3, 2, 6),
                 stage_planes=(16, 16, 40, 72, 152, 288),
                 out_indices=(0, 1, 2, 3)):
        super().__init__()
        assert len(stage_planes) == 6 and len(stage_blocks) == 4
        self.out_indices = tuple(out_indices)
        planes = list(stage_planes)

        def conv_bn(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True),
            )

        def conv_dw(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.ReLU(inplace=True),
                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True),
            )

        self.stem = nn.Sequential(
            conv_bn(3, planes[0], 2),
            conv_dw(planes[0], planes[1], 1),
        )
        for i, num_blocks in enumerate(stage_blocks):
            layers = []
            for n in range(num_blocks):
                if n == 0:
                    layers.append(conv_dw(planes[i + 1], planes[i + 2], 2))
                else:
                    layers.append(conv_dw(planes[i + 2], planes[i + 2], 1))
            self.add_module('layer%d' % (i + 1), nn.Sequential(*layers))

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                kaiming_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                constant_init(m, 1)

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for i in range(4):
            x = getattr(self, 'layer%d' % (i + 1))(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
