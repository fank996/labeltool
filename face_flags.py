"""标注属性自动标记：越界 / 大角度 / 强光 / 强背光 / 标注不全 / 错误标注。

这些属性是根据现有 bbox、5 点关键点和图像亮度计算的启发式筛选标签，
不是人工标注；阈值集中在 THRESHOLDS 中，可按需调整后重新运行
`precompute_flags.py` 生成缓存。

定义:
    oob              bbox 或有效关键点超出图像边界（容差 oob_tol 像素）
    large_angle      |nose_x - 双眼中点_x| / 双眼距离 >= angle_rel
                     （需要左眼、右眼、鼻子 v>0；否则不标记）
    strong_light     人脸区域平均亮度 >= strong_light_mean，
                     或脸内很亮像素(>=bright_level)占比 >= strong_light_frac
    strong_backlight 背景平均亮度 - 人脸平均亮度 >= backlight_diff，
                     且背景很亮像素占比 >= backlight_bg_frac
    incomplete       模型检测到的未标注人脸（检测置信度 >= incomplete_score，
                     与所有已有标注框 IoU < incomplete_iou；当前为统一匹配阈值 0.45），
                     或图像没有任何标注框
    wrong            错误标注：某个已有标注框在模型检测结果中找不到对应人脸
                     （检测置信度 >= wrong_score 且与标注框 IoU >= wrong_iou 才认为确认）

亮度和亮像素比例在缩小 4 倍的灰度图上计算（速度足够且统计稳定）。
"""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / 'cache'
OVERRIDES_PATH = CACHE_DIR / 'incomplete_overrides.json'
WRONG_OVERRIDES_PATH = CACHE_DIR / 'wrong_overrides.json'
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

THRESHOLDS = dict(
    oob_tol=1.0,
    angle_rel=0.35,
    bright_level=230,
    strong_light_mean=180.0,
    strong_light_frac=0.20,
    backlight_diff=40.0,
    backlight_bg_frac=0.05,
    incomplete_score=0.5,
    incomplete_iou=0.45,
    wrong_score=0.3,
    wrong_iou=0.45,
)

FLAG_KEYS = ('oob', 'large_angle', 'strong_light', 'strong_backlight',
             'incomplete', 'wrong')




def _load_overrides():
    try:
        if OVERRIDES_PATH.is_file():
            obj = json.load(open(OVERRIDES_PATH, encoding='utf-8'))
            if isinstance(obj, dict):
                return obj
    except Exception:
        pass
    return {}


def set_incomplete_override(ann_path, image_id, value):
    """保存标注后把重新判定的 incomplete 结果持久化为小覆盖表。"""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        data = _load_overrides()
        key = cache_path(ann_path).name
        bucket = data.setdefault(key, {})
        bucket[str(image_id)] = bool(value)
        tmp = OVERRIDES_PATH.with_suffix('.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
        tmp.replace(OVERRIDES_PATH)
    except Exception:
        pass


def cache_path(ann_path):
    key = hashlib.sha1(
        str(Path(ann_path).resolve()).encode('utf-8')).hexdigest()[:20]
    return CACHE_DIR / (key + '.json')


def _load_reduced_gray(path):
    """读缩小 4 倍的灰度图，失败则退化为全分辨率灰度图。"""
    if path is None:
        return None
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if img is None:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return img


def _load_wrong_overrides():
    try:
        if WRONG_OVERRIDES_PATH.is_file():
            obj = json.load(open(WRONG_OVERRIDES_PATH, encoding='utf-8'))
            if isinstance(obj, dict):
                return obj
    except Exception:
        pass
    return {}


def set_wrong_overrides(ann_path, image_id, ann_wrong):
    """持久化保存后重新判定的逐标注 wrong 标记。"""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        data = _load_wrong_overrides()
        key = cache_path(ann_path).name
        data.setdefault(key, {})[str(image_id)] = {
            str(k): bool(v) for k, v in ann_wrong.items()}
        tmp = WRONG_OVERRIDES_PATH.with_suffix('.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
        tmp.replace(WRONG_OVERRIDES_PATH)
    except Exception:
        pass


def _geom_flags(a, W, H, th):
    x, y, w, h = [float(v) for v in a['bbox']]
    tol = th['oob_tol']
    bbox_oob = (x < -tol or y < -tol or x + w > W + tol or y + h > H + tol)
    kp = np.asarray(a.get('keypoints', []), dtype=np.float32).reshape(-1, 3)
    kp_oob = False
    for kx, ky, kv in kp:
        if kv > 0 and (kx < -tol or ky < -tol or kx > W + tol or ky > H + tol):
            kp_oob = True
            break
    large_angle = False
    yaw_proxy = None
    if len(kp) >= 3 and kp[0, 2] > 0 and kp[1, 2] > 0 and kp[2, 2] > 0:
        dx = float(kp[1, 0] - kp[0, 0])
        if dx > 1e-3:
            mid = (float(kp[0, 0]) + float(kp[1, 0])) / 2.0
            yaw_proxy = abs(float(kp[2, 0]) - mid) / dx
            large_angle = yaw_proxy >= th['angle_rel']
    return bbox_oob, kp_oob, large_angle, yaw_proxy


def compute_image_flags(im, anns, gray, th=None):
    """计算一张图及其中所有标注的标记。gray 可为 None（只看几何标记）。"""
    th = THRESHOLDS if th is None else th
    W, H = float(im['width']), float(im['height'])
    ann_flags = {}
    img_flags = {k: False for k in FLAG_KEYS}
    if not anns:
        # 没有任何标注框的图像视为标注不全
        img_flags['incomplete'] = True

    total_sum = total_count = total_bright = None
    ih = iw = 0
    if gray is not None and gray.size:
        g = gray
        ih, iw = g.shape[:2]
        total_sum = float(g.sum(dtype=np.float64))
        total_count = int(g.size)
        total_bright = int((g >= th['bright_level']).sum())

    for a in anns:
        bbox_oob, kp_oob, large_angle, yaw_proxy = _geom_flags(a, W, H, th)
        strong_light = False
        strong_backlight = False
        face_mean = bg_mean = None

        if gray is not None and gray.size:
            x, y, w, h = [float(v) for v in a['bbox']]
            sx = iw / W if W > 0 else 1.0
            sy = ih / H if H > 0 else 1.0
            x1 = max(0, int(round(x * sx)))
            y1 = max(0, int(round(y * sy)))
            x2 = min(iw, int(round((x + w) * sx)))
            y2 = min(ih, int(round((y + h) * sy)))
            if x2 > x1 and y2 > y1:
                face = gray[y1:y2, x1:x2]
                face_sum = float(face.sum(dtype=np.float64))
                face_count = int(face.size)
                face_bright = int((face >= th['bright_level']).sum())
                face_mean = face_sum / max(face_count, 1)
                face_frac = face_bright / max(face_count, 1)
                bg_count = total_count - face_count
                if bg_count > 0:
                    bg_mean = (total_sum - face_sum) / bg_count
                    bg_frac = (total_bright - face_bright) / bg_count
                else:
                    bg_mean = face_mean
                    bg_frac = 0.0
                strong_light = (face_mean >= th['strong_light_mean'] or
                                face_frac >= th['strong_light_frac'])
                strong_backlight = (
                    (bg_mean - face_mean) >= th['backlight_diff'] and
                    bg_frac >= th['backlight_bg_frac'])

        flags = dict(
            wrong=False,
            oob=bool(bbox_oob or kp_oob),
            bbox_oob=bool(bbox_oob),
            kp_oob=bool(kp_oob),
            large_angle=bool(large_angle),
            yaw_proxy=(round(float(yaw_proxy), 4)
                       if yaw_proxy is not None else None),
            strong_light=bool(strong_light),
            strong_backlight=bool(strong_backlight),
            face_mean=(round(float(face_mean), 2)
                       if face_mean is not None else None),
            bg_mean=(round(float(bg_mean), 2)
                     if bg_mean is not None else None),
        )
        ann_flags[str(a['id'])] = flags
        for k in FLAG_KEYS:
            if flags.get(k):
                img_flags[k] = True

    return dict(flags=img_flags, anns=ann_flags)


def build_image_index(images_dir):
    index = {}
    for dirpath, _, files in os.walk(images_dir):
        for fn in files:
            if fn.lower().endswith(IMAGE_EXTS):
                index.setdefault(fn, os.path.join(dirpath, fn))
    return index


def compute_all_flags(data, images_dir, workers=16, th=None):
    """对整个 COCO dataset 计算 flags，返回 {image_id(str): {flags, anns}}。"""
    th = THRESHOLDS if th is None else th
    anns_by_img = {}
    for a in data.get('annotations', []):
        anns_by_img.setdefault(a['image_id'], []).append(a)
    images_dir = Path(images_dir)
    index = None
    tasks = []
    for im in data.get('images', []):
        rel = str(im['file_name']).replace('\\', '/')
        p = images_dir / rel
        if not p.is_file():
            p = images_dir / os.path.basename(rel)
        if not p.is_file():
            if index is None:
                index = build_image_index(str(images_dir))
            hit = index.get(os.path.basename(rel))
            p = Path(hit) if hit else None
        tasks.append((im, anns_by_img.get(im['id'], []), p))

    def work(item):
        im, anns, path = item
        gray = _load_reduced_gray(path) if path is not None else None
        return im['id'], compute_image_flags(im, anns, gray, th)

    out = {}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for iid, fl in ex.map(work, tasks, chunksize=64):
            out[str(iid)] = fl
    return out


def cache_is_verified(ann_path):
    """缓存是否已完成过模型验证（incomplete / wrong 标记）。"""
    cp = cache_path(ann_path)
    try:
        if cp.is_file():
            obj = json.load(open(cp, encoding='utf-8'))
            return bool(obj.get('verified', True))
    except Exception:
        pass
    return True


def save_flags_cache(ann_path, flags_by_img, verified=True):
    """把内存中的 flags 全量写回缓存文件（保留 verif_sig 等扩展字段）。"""
    cp = cache_path(ann_path)
    images = {}
    for iid, entry in flags_by_img.items():
        if not isinstance(entry, dict):
            continue
        out = {'flags': entry.get('flags') or {},
               'anns': entry.get('anns') or {}}
        if 'verif_sig' in entry:
            out['verif_sig'] = entry.get('verif_sig')
        if entry.get('verif_missing_pred'):
            out['verif_missing_pred'] = True
        images[str(iid)] = out
    obj = {'version': 1, 'verified': bool(verified),
           'ann_path': str(Path(ann_path).resolve()),
           'images': images}
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix('.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, separators=(',', ':'))
        tmp.replace(cp)
        return True
    except Exception:
        return False


def load_or_compute_flags(ann_path, images_dir, data, workers=16):
    """优先读 labeltool/cache 缓存，不存在时现场计算并写回缓存。"""
    cp = cache_path(ann_path)
    flags = None
    if cp.is_file():
        try:
            obj = json.load(open(cp, encoding='utf-8'))
            if isinstance(obj, dict) and 'images' in obj:
                flags = {int(k): v for k, v in obj['images'].items()}
        except Exception:
            pass
    if flags is None:
        raw = compute_all_flags(data, images_dir, workers=workers)
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix('.tmp')
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump({'version': 1, 'verified': False,
                           'ann_path': str(Path(ann_path).resolve()),
                           'images': raw}, f, ensure_ascii=False,
                          separators=(',', ':'))
            tmp.replace(cp)
        except Exception:
            pass
        flags = {int(k): v for k, v in raw.items()}
    # 应用保存标注时写入的 incomplete / wrong 覆盖值
    ov = _load_overrides().get(cp.name, {})
    for iid_s, val in ov.items():
        try:
            iid = int(iid_s)
        except ValueError:
            continue
        if iid in flags:
            flags[iid].setdefault('flags', {})['incomplete'] = bool(val)
    wov = _load_wrong_overrides().get(cp.name, {})
    for iid_s, amap in wov.items():
        try:
            iid = int(iid_s)
        except ValueError:
            continue
        if iid not in flags or not isinstance(amap, dict):
            continue
        entry = flags[iid].setdefault('anns', {})
        wrong_any = False
        for aid, val in amap.items():
            af = entry.setdefault(str(aid), {})
            af['wrong'] = bool(val)
            if val:
                wrong_any = True
        if wrong_any:
            flags[iid].setdefault('flags', {})['wrong'] = True
    return flags
