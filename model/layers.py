"""mmcv 组件的等价实现（只保留 SCRFD 用到的部分）。

对照 mmcv 1.3.3:
    mmcv/cnn/bricks/conv_module.py
    mmcv/cnn/bricks/scale.py
    mmcv/cnn/utils/weight_init.py
"""
import torch
import torch.nn as nn


def kaiming_init(module, a=0, mode='fan_out', nonlinearity='relu', bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.kaiming_normal_(module.weight, a=a, mode=mode,
                                nonlinearity=nonlinearity)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def normal_init(module, mean=0, std=1, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def xavier_uniform_init(module, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.xavier_uniform_(module.weight)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def constant_init(module, val, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


class ConvModule(nn.Module):
    """Conv2d (+ BatchNorm) (+ ReLU)，语义与 mmcv 的 ConvModule 一致。

    - bias='auto' 时：有 norm 则无 bias，无 norm 则有 bias；
    - norm_cfg=None 表示不加归一化；
    - act_cfg=None 表示不加激活；
    - 构造时默认 kaiming 初始化（与 mmcv 相同），外层可再覆盖。
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias='auto',
                 norm_cfg=None, act_cfg=None):
        super().__init__()
        self.with_norm = norm_cfg is not None
        self.with_activation = act_cfg is not None
        if bias == 'auto':
            bias = not self.with_norm
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.norm = None
        self.gn = None
        if self.with_norm:
            norm_type = norm_cfg.get('type', 'BN')
            if norm_type == 'GN':
                # 属性名保持 gn，与官方 mmdet/mmcv 权重 key 一致（34g head）
                self.gn = nn.GroupNorm(norm_cfg.get('num_groups', 32),
                                       out_channels)
            elif norm_type == 'BN':
                # 本实现 BN 属性名为 norm，官方权重 key 中的 .bn. 在
                # checkpoint.convert_official_state_dict 中映射为 .norm.
                self.norm = nn.BatchNorm2d(out_channels)
            else:
                raise ValueError('unsupported norm type: %s' % norm_type)
        if self.with_activation:
            assert act_cfg['type'] == 'ReLU', 'only ReLU is implemented'
            self.activate = nn.ReLU(inplace=True)
        self.init_weights()

    def init_weights(self):
        kaiming_init(self.conv)

    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        if self.gn is not None:
            x = self.gn(x)
        if self.with_activation:
            x = self.activate(x)
        return x


class DepthwiseSeparableConvModule(nn.Module):
    """深度可分离卷积：depthwise 3x3 + pointwise 1x1（mmcv 同名模块）。

    属性名与 mmcv 一致（depthwise_conv / pointwise_conv），便于加载官方权重。
    500M 模型的 head 堆叠卷积使用该模块。
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, norm_cfg=None, act_cfg=None):
        super().__init__()
        self.depthwise_conv = ConvModule(
            in_channels, in_channels, kernel_size, stride=stride,
            padding=padding, dilation=dilation, groups=in_channels,
            norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.pointwise_conv = ConvModule(
            in_channels, out_channels, 1, stride=1, padding=0,
            norm_cfg=norm_cfg, act_cfg=act_cfg)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class Scale(nn.Module):
    """逐层可学习缩放（mmcv.cnn.Scale）。"""

    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float32))

    def forward(self, x):
        return x * self.scale
