#!/usr/bin/env python3
"""用训练好的 SCRFD 模型检测未标注/错误标注，为 labeltool 生成标记。

含义:
    - 标注不全：检测置信度 >= --score-thr（默认 0.5）的框，与所有已有标注框
      IoU 都 < --iou-thr（默认 0.45），或图像没有任何标注框
      -> image.flags.incomplete = True；
    - 错误标注：已有标注框找不到对应预测（检测置信度 >= --wrong-score-thr
      默认 0.3 且 IoU >= --wrong-iou-thr 默认 0.45） -> annotation.flags.wrong = True。

结果合并进 face_flags 的缓存文件，不会改动原始 COCO 标注。

用法:
    python precompute_incomplete.py --device cuda --batch-size 16
    python precompute_incomplete.py --datasets wider_face,AFLW --force
    python precompute_incomplete.py --datasets wider_face --limit 100 --dry-run
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

cv2.setNumThreads(1)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import face_flags
import web_app

SF_ROOT = HERE
if str(SF_ROOT) not in sys.path:
    sys.path.insert(0, str(SF_ROOT))
import config as SF_CONFIG  # noqa: E402
from model.detector import SCRFD  # noqa: E402
from model.checkpoint import load_weights  # noqa: E402
from scrfd_eval import fast_get_bboxes  # noqa: E402

_MEAN_RGB = np.asarray(SF_CONFIG.MEAN, dtype=np.float32)
_STD_RGB = np.asarray(SF_CONFIG.STD, dtype=np.float32)

DEFAULT_WEIGHTS = HERE / 'weights/scrfd_10g_epoch_077.pth'
DEFAULT_ARCH = '10g'


def preprocess_image(path, size=640):
    """与测试 pipeline 一致：keep-ratio resize -> RGB normalize -> pad 0。"""
    if path is None:
        return None
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw = int(w * scale + 0.5)
    nh = int(h * scale + 0.5)
    resized = cv2.resize(img, (nw, nh))
    x = resized[:, :, ::-1].astype(np.float32)
    x = (x - _MEAN_RGB) / _STD_RGB
    canvas = np.zeros((size, size, 3), np.float32)
    canvas[:nh, :nw] = x
    t = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1)))
    return t, nw / w, nh / h, nw, nh


def iou_boxes(a, b):
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M) IoU。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-6)


def load_or_init_cache(ann_path, images_dir, data, workers):
    cp = face_flags.cache_path(ann_path)
    if cp.is_file():
        try:
            obj = json.load(open(cp, encoding='utf-8'))
            if isinstance(obj, dict) and 'images' in obj:
                return obj, cp
        except Exception:
            pass
    flags = face_flags.compute_all_flags(data, images_dir, workers=workers)
    obj = {'version': 1, 'ann_path': str(Path(ann_path).resolve()),
           'images': flags}
    return obj, cp


def save_cache(cp, cache):
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, separators=(',', ':'))
    tmp.replace(cp)


def process_split(sp, model, args):
    ds_name = sp['dataset']
    split = sp['split']
    ann_path = Path(sp['ann'])
    img_root = Path(sp['images'])
    data = json.load(open(ann_path, encoding='utf-8'))
    cache, cp = load_or_init_cache(ann_path, img_root, data, args.workers)
    images_flags = cache.setdefault('images', {})
    anns_by_img = {}
    for a in data.get('annotations', []):
        anns_by_img.setdefault(a['image_id'], []).append(a)

    index = None

    def resolve(rel):
        nonlocal index
        rel = str(rel).replace('\\', '/')
        p = img_root / rel
        if p.is_file():
            return p
        p = img_root / os.path.basename(rel)
        if p.is_file():
            return p
        if index is None:
            index = face_flags.build_image_index(str(img_root))
        hit = index.get(os.path.basename(rel))
        return Path(hit) if hit else None

    todo = []
    for im in data.get('images', []):
        iid = str(im['id'])
        entry = images_flags.get(iid)
        if entry is None:
            entry = {'flags': {k: False for k in face_flags.FLAG_KEYS},
                     'anns': {}}
            images_flags[iid] = entry
        if (not args.force and 'incomplete' in entry.get('flags', {})
                and 'wrong' in entry.get('flags', {})):
            continue
        todo.append((im, anns_by_img.get(im['id'], []), resolve(im['file_name'])))
    if args.limit > 0:
        todo = todo[:args.limit]
    print('\n=== %s / %s: 待检测 %d 张（总 %d） ==='
          % (ds_name, split, len(todo), len(data.get('images', []))))

    pre_pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    device = torch.device(args.device)
    t0 = time.time()
    n_incomplete = 0
    n_wrong_images = 0
    n_wrong_anns = 0
    n_detected_images = 0
    bs = max(1, int(args.batch_size))
    pbar = tqdm(total=len(todo), desc='%s/%s' % (ds_name, split),
                unit='img', mininterval=1.0)
    try:
        with torch.inference_mode():
            for start in range(0, len(todo), bs):
                batch = todo[start:start + bs]
                pres = list(pre_pool.map(
                    lambda t: preprocess_image(t[2], args.input_size), batch))
                tensors, sizes, metas = [], [], []
                for task, pre in zip(batch, pres):
                    if pre is None:
                        iid = str(task[0]['id'])
                        images_flags.setdefault(iid, {}).setdefault(
                            'flags', {})['incomplete'] = not task[1]
                        continue
                    t, ws, hs, nw, nh = pre
                    tensors.append(t)
                    sizes.append((nw, nh))
                    metas.append((task, ws, hs))
                if not tensors:
                    pbar.update(len(batch))
                    continue
                tensor = torch.stack(tensors).to(device)
                infer_thr = min(args.score_thr, args.wrong_score_thr)
                outs = fast_get_bboxes(
                    model, tensor, score_thr=infer_thr,
                    nms_iou_thr=0.45, img_size=sizes)
                for (im, anns, path), ws, hs, (dets, _kps) in zip(
                        [m[0] for m in metas], [m[1] for m in metas],
                        [m[2] for m in metas], outs):
                    dets = dets.cpu().numpy()
                    if len(dets):
                        dets[:, [0, 2]] /= ws
                        dets[:, [1, 3]] /= hs
                    gt = []
                    for a in anns:
                        x, y, w, h = [float(v) for v in a['bbox']]
                        gt.append([x, y, x + w, y + h])
                    gt = np.asarray(gt, np.float32).reshape(-1, 4)
                    dets_inc = (dets[dets[:, 4] >= args.score_thr]
                                if len(dets) else dets.reshape(-1, 5))
                    if len(gt) == 0:
                        # 图像没有任何标注框，也视为标注不全
                        incomplete = True
                    elif len(dets_inc):
                        n_detected_images += 1
                        ious = iou_boxes(dets_inc[:, :4], gt)
                        matched = ious.max(axis=1) >= args.iou_thr
                        incomplete = bool((~matched).any())
                    else:
                        incomplete = False
                    # 逐标注判断是否错误标注：在检测结果里找不到对应人脸
                    dets_wrong = (dets[dets[:, 4] >= args.wrong_score_thr]
                                  if len(dets) else dets.reshape(-1, 5))
                    iid = str(im['id'])
                    entry = images_flags.setdefault(iid, {})
                    entry.setdefault('flags', {})['incomplete'] = incomplete
                    if incomplete:
                        n_incomplete += 1
                    ann_entries = entry.setdefault('anns', {})
                    wrong_any = False
                    for ai, a in enumerate(anns):
                        g = gt[ai:ai + 1]
                        if len(dets_wrong):
                            ious_w = iou_boxes(dets_wrong[:, :4], g)
                            matched_w = bool(
                                (ious_w.max(axis=1) >= args.wrong_iou_thr).any())
                        else:
                            matched_w = False
                        is_wrong = not matched_w
                        af = ann_entries.setdefault(str(a['id']), {})
                        af['wrong'] = is_wrong
                        if is_wrong:
                            wrong_any = True
                    entry['flags']['wrong'] = wrong_any
                    if wrong_any:
                        n_wrong_images += 1
                    n_wrong_anns += sum(
                        1 for a in anns
                        if ann_entries.get(str(a['id']), {}).get('wrong'))
                pbar.update(len(batch))
                del tensor, outs
    finally:
        pbar.close()
        pre_pool.shutdown(wait=True)

    elapsed = time.time() - t0
    print('%s/%s 完成: 检测 %d 张，标注不全 %d 张，错误标注图像 %d 张/%d 框，用时 %.1fs'
          % (ds_name, split, len(todo), n_incomplete,
             n_wrong_images, n_wrong_anns, elapsed))
    if args.dry_run:
        print('dry-run，未写缓存')
    else:
        save_cache(cp, cache)
        print('已更新缓存:', cp)
    return n_incomplete


def main():
    parser = argparse.ArgumentParser('预计算“标注不全”标记')
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS))
    parser.add_argument('--arch', default=DEFAULT_ARCH)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--input-size', type=int, default=640)
    parser.add_argument('--score-thr', type=float, default=0.5)
    parser.add_argument('--iou-thr', type=float,
                        default=face_flags.THRESHOLDS['incomplete_iou'])
    parser.add_argument('--wrong-score-thr', type=float, default=0.3)
    parser.add_argument('--wrong-iou-thr', type=float,
                        default=face_flags.THRESHOLDS['wrong_iou'])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--datasets', default='',
                        help='只处理指定数据集名称（逗号分隔），默认全部')
    parser.add_argument('--limit', type=int, default=0,
                        help='>0 时每个划分只处理前 N 张（配合 --dry-run 调试）')
    parser.add_argument('--force', action='store_true',
                        help='即使已有 incomplete 也重新计算')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    model = SCRFD(arch=args.arch)
    missing, unexpected = load_weights(model, args.weights, verbose=False)
    if missing or unexpected:
        raise RuntimeError('权重不匹配: missing=%d unexpected=%d'
                           % (len(missing), len(unexpected)))
    model = model.to(torch.device(args.device)).eval()
    wanted = [s.strip() for s in args.datasets.split(',') if s.strip()]
    if not wanted:
        # 先处理多人脸更常见的数据集；CelebA 单人脸放最后
        wanted = ['wider_face', 'AFLW', 'ENiqab-V2.1_dataset', 'CelebA', 'COCO-WholeBody']
    by_name = {d['name']: d for d in web_app.discover_datasets()}
    total = 0
    for name in wanted:
        ds = by_name.get(name)
        if ds is None:
            print('跳过未知数据集:', name)
            continue
        for sp in ds['splits']:
            total += process_split(sp, model, args)
    print('\n全部完成，标注不全图像总数:', total)


if __name__ == '__main__':
    main()
