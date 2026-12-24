"""SCRFD 训练配置（支持 500m / 2.5g / 10g / 34g，当前训练默认 2.5g；34g 仅推理用）。

结构与损失参数对照 insightface/detection/scrfd 官方配置；
训练超参当前按四数据集混合训练设置，改动前请同步 train.sh 与 README。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------- 数据 ----------------
DATA_ROOT = Path("/run/media/pc/02EBFEA4C626C037/01datas/01datas/wider_face")
TRAIN_ANN = DATA_ROOT / "scrfd_label/train/labelv2.txt"
TRAIN_IMG = DATA_ROOT / "WIDER_train/images"
VAL_ANN = DATA_ROOT / "scrfd_label/val/labelv2.txt"
VAL_IMG = DATA_ROOT / "WIDER_val/images"
VAL_GT = DATA_ROOT / "scrfd_label/val/gt"

# ---------------- 多数据集 ----------------
# fmt='labelv2' -> WIDER 的 labelv2.txt；fmt='coco' -> COCO JSON（5 点脸）
DS_ROOT = Path("/run/media/pc/02EBFEA4C626C037/01datas/01datas")
DATASETS = {
    'wider': dict(
        fmt='coco',
        train_ann=DS_ROOT / "wider_face/scrfd_label/coco/wider_train_coco.json",
        train_img=TRAIN_IMG,
        # val 的 COCO 标注只有框（无关键点）；WIDER 官方测试无公开标注，
        # 官方 E/M/H AP 评测仍使用 test_widerface.py（读取 val/gt/*.mat）。
        test_ann=DS_ROOT / "wider_face/scrfd_label/coco/wider_val_coco.json",
        test_img=VAL_IMG,
    ),
    'celeba': dict(
        fmt='coco',
        train_ann=DS_ROOT / "CelebA/coco/celeba_train_coco.json",
        train_img=DS_ROOT / "CelebA/Img/img_celeba",
        test_ann=DS_ROOT / "CelebA/coco/celeba_test_coco.json",
        test_img=DS_ROOT / "CelebA/Img/img_celeba",
    ),
    'eniqab': dict(
        fmt='coco',
        train_ann=DS_ROOT / "ENiqab-V2.1_dataset/coco/eniqab_train_coco.json",
        train_img=DS_ROOT / "ENiqab-V2.1_dataset/train/images",
        test_ann=DS_ROOT / "ENiqab-V2.1_dataset/coco/eniqab_test_coco.json",
        test_img=DS_ROOT / "ENiqab-V2.1_dataset/test/images",
    ),
    'aflw': dict(
        fmt='coco',
        train_ann=DS_ROOT / "AFLW/coco/aflw_train_coco.json",
        train_img=DS_ROOT / "AFLW/aflw/data/flickr",
        test_ann=DS_ROOT / "AFLW/coco/aflw_test_coco.json",
        test_img=DS_ROOT / "AFLW/aflw/data/flickr",
    ),
}

# 默认四个数据集一起训练；可用 --datasets wider,celeba 等覆盖
# 注：COCO-WholeBody 因标注稀疏（多人图部分人脸未标注）已暂时移除
TRAIN_DATASETS = ('wider', 'celeba', 'eniqab', 'aflw')

# ---------------- 输入 ----------------
IMG_SIZE = 640
# 原 SCRFD 归一化（RGB 顺序，像素域 0~255）：
#   (x_rgb - 127.5) / 128
# 与官方 SCRFD 预训练权重训练时一致
MEAN = (127.5, 127.5, 127.5)
STD = (128.0, 128.0, 128.0)
# 训练随机裁剪后，框面积占裁剪图面积比 < 该值的框直接丢弃（0.02%）
TRAIN_CROP_MIN_AREA_RATIO = 0.0002
# 推理后处理中，预测框面积占图像面积比 < 该值的框丢弃（0.02%）
INFER_MIN_AREA_RATIO = 0.0002

# ---------------- 模型 ----------------
# ResNetV1e: deep_stem + avg_down + no_pool33(2x2 maxpool)
BACKBONE = dict(
    base_channels=24,
    stage_blocks=(3, 5, 3, 2),
    stage_planes=(24, 48, 48, 80),
    strides=(1, 2, 2, 2),
    out_indices=(0, 1, 2, 3),
)

# PAFPN：配置里未传 norm_cfg / act_cfg -> 纯卷积（有 bias、无 BN、无激活）
NECK = dict(
    in_channels=(24, 48, 48, 80),
    out_channels=24,
    start_level=1,
    num_outs=3,
)

HEAD = dict(
    num_classes=1,
    in_channels=24,
    stacked_convs=2,
    feat_channels=64,
    strides=(8, 16, 32),
    base_sizes=(16, 64, 256),
    anchor_scales=(1.0, 2.0),
    topk=9,
    atss_mode=0,
    use_kps=True,
    nk=5,
    dw_conv=False,
    use_scale=True,
)

# ---------------- 官方规模模型配置 ----------------
# 用于加载 01weights/{500m,2.5g,10g}.pth 或同规模训练 ckpt
# 默认规模与预训练权重必须匹配（当前使用 2.5g 官方预训练权重）
ARCH = '2.5g'
PRETRAINED = ROOT / '01weights/2.5g.pth'

MODELS = {
    '500m': dict(
        backbone=dict(type='MobileNetV1', stage_blocks=(2, 3, 2, 6),
                      stage_planes=(16, 16, 40, 72, 152, 288),
                      out_indices=(0, 1, 2, 3)),
        neck=dict(in_channels=(40, 72, 152, 288), out_channels=16,
                  start_level=1, num_outs=3),
        head=dict(num_classes=1, in_channels=16, stacked_convs=2,
                  feat_channels=64, strides=(8, 16, 32),
                  base_sizes=(16, 64, 256), anchor_scales=(1.0, 2.0),
                  topk=9, atss_mode=0, use_kps=True, nk=5,
                  dw_conv=True, use_scale=False),
    ),
    '2.5g': dict(
        backbone=dict(type='ResNetV1e', **BACKBONE),
        neck=dict(**NECK),
        head=dict(**HEAD),
    ),
    '10g': dict(
        backbone=dict(type='ResNetV1e', base_channels=56,
                      stage_blocks=(3, 4, 2, 3),
                      stage_planes=(56, 88, 88, 224),
                      strides=(1, 2, 2, 2), out_indices=(0, 1, 2, 3)),
        neck=dict(in_channels=(56, 88, 88, 224), out_channels=56,
                  start_level=1, num_outs=3),
        head=dict(num_classes=1, in_channels=56, stacked_convs=3,
                  feat_channels=80, strides=(8, 16, 32),
                  base_sizes=(16, 64, 256), anchor_scales=(1.0, 2.0),
                  topk=9, atss_mode=0, use_kps=True, nk=5,
                  dw_conv=False, use_scale=True),
    ),
    # 官方 scrfd34g（gen34g_28，epoch 640）：Bottleneck ResNetV1e +
    # GN head + strides_share=True，仅输出 bbox（use_kps=False）
    '34g': dict(
        backbone=dict(type='ResNetV1e', block='Bottleneck', base_channels=56,
                      stage_blocks=(17, 16, 2, 8),
                      stage_planes=(56, 56, 144, 184),
                      strides=(1, 2, 2, 2), out_indices=(0, 1, 2, 3)),
        neck=dict(in_channels=(224, 224, 576, 736), out_channels=128,
                  start_level=1, num_outs=3),
        head=dict(num_classes=1, in_channels=128, stacked_convs=2,
                  feat_channels=256, strides=(8, 16, 32),
                  base_sizes=(16, 64, 256), anchor_scales=(1.0, 2.0),
                  topk=9, atss_mode=0, use_kps=False, nk=5,
                  dw_conv=False, use_scale=True, strides_share=True,
                  norm_cfg=dict(type='GN', num_groups=32)),
    ),
}

MODEL_CFG = MODELS[ARCH]

# ---------------- 损失权重 / 关键点权重 ----------------
QFL_BETA = 2.0
QFL_WEIGHT = 1.0
DIOU_WEIGHT = 2.0
KPS_BETA = 1.0 / 9.0
KPS_WEIGHT = 0.1
# 关键点逐点可见性权重（model/head.py 使用）：
KPS_VISIBLE_WEIGHT = 1.0    # v=2（可见）
KPS_OCCLUDED_WEIGHT = 0.5   # v=1（遮挡/估计）
KPS_INVALID_WEIGHT = 0.0    # v=0（未标注/缺失）
# 模型 head 初始化
HEAD_INIT_STD = 0.01
HEAD_CLS_BIAS = -4.595

# 将上面的损失/初始化参数注入各规模 head 配置（保持 config 单一来源）
_LOSS_HEAD_KEYS = dict(
    qfl_beta=QFL_BETA,
    qfl_weight=QFL_WEIGHT,
    diou_weight=DIOU_WEIGHT,
    kps_beta=KPS_BETA,
    kps_weight=KPS_WEIGHT,
    kps_visible_weight=KPS_VISIBLE_WEIGHT,
    kps_occluded_weight=KPS_OCCLUDED_WEIGHT,
    init_std=HEAD_INIT_STD,
    cls_bias=HEAD_CLS_BIAS,
)
for _name, _cfg in MODELS.items():
    _head = dict(_cfg['head'])
    for _k, _v in _LOSS_HEAD_KEYS.items():
        _head.setdefault(_k, _v)
    _cfg['head'] = _head
MODEL_CFG = MODELS[ARCH]

# ---------------- 数据增强 ----------------
# CPU worker 增强
CROP_CHOICE = (0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
CROP_MAX_ROUNDS = 5
CROP_TRIES_PER_ROUND = 100
CROP_MAX_RETRIES = 20       # 裁剪后无框时随机换图重试上限
FLIP_P = 0.5
PHOTO_METRIC = dict(
    brightness_p=0.5,
    brightness_delta=32.0,
    contrast_p=0.5,
    contrast_range=(0.5, 1.5),
    saturation_p=0.5,
    saturation_range=(0.5, 1.5),
    hue_p=0.5,
    hue_delta=18.0,
    channel_swap_p=0.5,
)
BLUR_NOISE = dict(
    blur_p=0.1,
    noise_p=0.1,
    blur_kernels=(3, 5),
    blur_sigma=(0.5, 1.2),
    noise_sigma=(5.0, 15.0),
)
# 背光 / 低照度（GPU 增强）
LOWLIGHT_P = 0.25
BACKLIGHT_P = 0.25
LOWLIGHT = dict(
    use_gamma_p=0.5,
    gamma_range=(1.5, 2.6),
    gain_range=(0.35, 0.65),
)
BACKLIGHT = dict(
    face_gain_range=(0.35, 0.75),
    face_contrast_range=(0.65, 0.95),
    bg_alpha_range=(0.10, 0.35),
    mask_rx_scale=0.55,
    mask_ry_scale=0.55,
    mask_feather=0.20,
    gradient_floor=0.3,
    gradient_weight=0.7,
)

# ---------------- 训练 ----------------
DEVICE = 'cuda'
SEED = 2026
BATCH_SIZE = 72
WORKERS = 4
EPOCHS = 20
LR = 0.001
MIN_LR = 1e-6           # warmup+cosine 的最小学习率
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
# 全局梯度 L2 范数裁剪阈值：>0 时在 optimizer.step 前裁剪；0 表示只记录 grad_norm 不裁剪
GRAD_CLIP_NORM = 0.0
WARMUP_EPOCHS = 2       # 线性 warmup 的 epoch 数（按 iters/epoch 换算）
WARMUP_RATIO = 0.001
LOG_INTERVAL = 10
# DataLoader / 运行细节
SHUFFLE = True
DROP_LAST = True
PIN_MEMORY = True
PERSISTENT_WORKERS = False
PREFETCH_FACTOR = 4
CUDNN_BENCHMARK = True
TB_FLUSH_SECS = 10
CLEAR_CACHE_PER_EPOCH = True
# 当前训练：每个 epoch 保存 epoch_XXX.pth（含 optimizer，可用于 --resume），
# 训练过程中不评测
