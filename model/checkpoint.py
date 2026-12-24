"""官方 SCRFD 权重的 key 映射与加载。

官方权重由 mmdet 2.7.0 训练，state_dict 命名与本实现有三处差异：

1. backbone 的 stage 叫 ``layer1..layer4``，本实现叫 ``stages.0..3``；
2. 每个 stride 的堆叠卷积叫 ``cls_stride_convs``，本实现叫 ``cls_convs``；
3. ModuleDict 的键是 ``str((8, 8))`` = ``"(8, 8)"``，本实现用 ``"8"``。

此外官方 head 总会创建 DFL 的 ``integral.project``（配置 loss_dfl=False，
训练中不使用），本实现没有该模块，加载时直接跳过。
"""
import re

import torch


def convert_official_state_dict(state_dict):
    """把官方 mmdet state_dict 的 key 转换成当前实现的命名。

    兼容 500M / 2.5G / 10G / 34G：
    - 500M 是 MobileNetV1，layerN 命名与本实现一致，不做 stage 转换；
    - ResNetV1e 的 layerN 需要转成 stages.N-1。
    """
    is_resnet = any(k.startswith('backbone.layer1.0.conv1.')
                    for k in state_dict)
    out = {}
    for key, value in state_dict.items():
        if key.startswith('bbox_head.integral.'):
            continue                    # DFL 参数，本实现不使用
        new_key = key
        if is_resnet:
            new_key = re.sub(
                r'^backbone\.layer(\d+)\.',
                lambda m: 'backbone.stages.%d.' % (int(m.group(1)) - 1),
                new_key)
        new_key = new_key.replace(
            'bbox_head.cls_stride_convs.', 'bbox_head.cls_convs.')
        # "(8, 8)" -> "8"
        new_key = re.sub(r'\((\d+), (\d+)\)', r'\1', new_key)
        # 官方 ConvModule 的 BN 属性叫 bn，本实现叫 norm（只影响 head）
        if new_key.startswith('bbox_head.cls_convs.'):
            new_key = new_key.replace('.bn.', '.norm.')
        out[new_key] = value
    return out


def load_official(model, path, verbose=True):
    """加载官方 .pth 到 SCRFD 模型。

    返回 (missing_keys, unexpected_keys)，两者都应为空。
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    state_dict = ckpt.get('state_dict', ckpt)
    state_dict = convert_official_state_dict(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if verbose:
        print('loaded %d tensors from %s' % (len(state_dict), path))
        print('missing keys:', list(missing))
        print('unexpected keys:', list(unexpected))
    return list(missing), list(unexpected)


def load_weights(model, path, verbose=False):
    """统一加载权重：自动识别训练 ckpt（含 'model' 键）或官方 .pth。

    返回 (missing_keys, unexpected_keys)。
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(ckpt, dict) and isinstance(ckpt.get('model'), dict):
        model.load_state_dict(ckpt['model'])
        if verbose:
            print('loaded train ckpt %s' % path)
        return [], []
    state_dict = ckpt.get('state_dict', ckpt)
    state_dict = convert_official_state_dict(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if verbose:
        print('loaded %d tensors from %s (missing=%d, unexpected=%d)'
              % (len(state_dict), path, len(missing), len(unexpected)))
    return list(missing), list(unexpected)
