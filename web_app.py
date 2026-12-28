#!/usr/bin/env python3
"""人脸标注工具（网页版，读取图片和 COCO 标注）。

启动后浏览器打开 http://127.0.0.1:8000 即可标注，保存回 COCO JSON。

用法:
    python web_app.py
    python web_app.py --ann ... --images ... --out ... --port 8000

参数:
    --ann     COCO JSON（读取）
    --images  图像目录
    --out     保存路径，默认覆盖 --ann（保存前自动备份 .bak）
    --port    端口，默认 8000
"""
import argparse
import atexit
import errno
import gzip
import json
import os
import re
import signal
import subprocess
import sys
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import face_flags
import predictor

HERE = Path(__file__).resolve().parent
STATIC = HERE / 'static'
BASE = HERE.parent

SPLIT_ORDER = ('train', 'val', 'test')
# 这些数据集在图像列表中不显示无标注图（如 COCO-WholeBody）；
# 不可用图仍返回给前端，由前端默认隐藏、勾选「不可用」筛选时显示。
HIDE_UNLABELED_DATASETS = {'COCO-WholeBody'}

# 数据集注册表：只列出实际存在 COCO 标注（且图像目录存在）的划分
DATASETS = [
    {
        'name': 'wider_face',
        'splits': {
            'train': ('01datas/wider_face/scrfd_label/coco/wider_train_coco.json',
                      '01datas/wider_face/WIDER_train/images'),
            'val': ('01datas/wider_face/scrfd_label/coco/wider_val_coco.json',
                    '01datas/wider_face/WIDER_val/images'),
            'test': ('01datas/wider_face/scrfd_label/coco/wider_test_coco.json',
                     '01datas/wider_face/WIDER_test/images'),
        },
    },
    {
        'name': 'CelebA',
        'splits': {
            'train': ('01datas/CelebA/coco/celeba_train_coco.json',
                      '01datas/CelebA/Img/img_celeba'),
            'val': ('01datas/CelebA/coco/celeba_val_coco.json',
                    '01datas/CelebA/Img/img_celeba'),
            'test': ('01datas/CelebA/coco/celeba_test_coco.json',
                     '01datas/CelebA/Img/img_celeba'),
        },
    },
    {
        'name': 'ENiqab-V2.1_dataset',
        'splits': {
            'train': ('01datas/ENiqab-V2.1_dataset/coco/eniqab_train_coco.json',
                      '01datas/ENiqab-V2.1_dataset/train/images'),
            'val': ('01datas/ENiqab-V2.1_dataset/coco/eniqab_val_coco.json',
                    '01datas/ENiqab-V2.1_dataset/val/images'),
            'test': ('01datas/ENiqab-V2.1_dataset/coco/eniqab_test_coco.json',
                     '01datas/ENiqab-V2.1_dataset/test/images'),
        },
    },
    {
        'name': 'AFLW',
        'splits': {
            'train': ('01datas/AFLW/coco/aflw_train_coco.json',
                      '01datas/AFLW/aflw/data/flickr'),
            'val': ('01datas/AFLW/coco/aflw_val_coco.json',
                    '01datas/AFLW/aflw/data/flickr'),
            'test': ('01datas/AFLW/coco/aflw_test_coco.json',
                     '01datas/AFLW/aflw/data/flickr'),
        },
    },
    {
        'name': 'COCO-WholeBody',
        'splits': {
            'train': ('01datas/COCO-WholeBody/1/annotations/face5/coco_wholebody_train_v1.0_face5.json',
                      '01datas/COCO-WholeBody/1/train2017'),
            'val': ('01datas/COCO-WholeBody/1/annotations/face5/coco_wholebody_val_v1.0_face5.json',
                    '01datas/COCO-WholeBody/1/val2017'),
        },
    },
    {
        'name': 'tik_tok_2615',
        'splits': {
            'train': ('01datas/tik_tok_2615/coco/tik_tok_2615_coco.json',
                      '01datas/tik_tok_2615/images'),
        },
    },
]


def _json_version_key(path):
    m = re.search(r'v(\d+(?:\.\d+)*)', path.name.lower())
    ver = tuple(int(x) for x in m.group(1).split('.')) if m else ()
    try:
        mt = path.stat().st_mtime_ns
    except OSError:
        mt = 0
    return (ver, mt, path.name)


def discover_datasets():
    """返回存在 COCO 标注的数据集及划分列表。

    同一划分目录下匹配的多个 JSON（如 v1.0 / v1.1）都会列出来，
    默认选版本号/修改时间最新的那个，并可通过前端 JSON 下拉框切换。
    """
    out = []
    for ds in DATASETS:
        splits = []
        for sp in SPLIT_ORDER:
            cfg = ds['splits'].get(sp)
            if not cfg:
                continue
            ann_cfg = (BASE / cfg[0])
            images = (BASE / cfg[1])
            if not images.is_dir():
                continue
            cands = []
            if ann_cfg.is_file():
                cands.append(ann_cfg)
            folder = ann_cfg.parent
            if folder.is_dir():
                token = sp.lower()
                for p in folder.glob('*.json'):
                    try:
                        if not p.is_file() or p == ann_cfg:
                            continue
                    except OSError:
                        continue
                    if token in p.name.lower():
                        cands.append(p)
            # 去重并按版本号 + 修改时间倒序（最新在前）
            uniq = {}
            for c in cands:
                try:
                    uniq[str(c.resolve())] = c
                except OSError:
                    pass
            jsons = sorted(uniq.values(), key=_json_version_key, reverse=True)
            if not jsons:
                continue
            splits.append(dict(split=sp, dataset=ds['name'],
                               ann=str(jsons[0]),
                               jsons=[str(p) for p in jsons],
                               images=str(images)))
        if splits:
            out.append(dict(name=ds['name'], splits=splits))
    return out


def find_split(dataset_name, split_name):
    for ds in discover_datasets():
        if ds['name'] == dataset_name:
            for sp in ds['splits']:
                if sp['split'] == split_name:
                    return sp
    return None


def default_split():
    sp = find_split('wider_face', 'train')
    if sp:
        return sp
    for ds in discover_datasets():
        if ds['splits']:
            return ds['splits'][0]
    return None


DEFAULT_ANN = (BASE / '01datas/wider_face/scrfd_label/coco/wider_train_coco.json')
DEFAULT_IMAGES = (BASE / '01datas/wider_face/WIDER_train/images')

CTYPES = {
    '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png',
    '.bmp': 'image/bmp', '.webp': 'image/webp',
}
IMAGE_EXTS = tuple(CTYPES.keys())


def _iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    w = max(0.0, x2 - x1); h = max(0.0, y2 - y1)
    inter = w * h
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


def _ann_signature(anns):
    """标注内容签名，用于判断本次保存是否修改了 GT。"""
    out = []
    for a in sorted(anns, key=lambda x: x.get('id', 0)):
        b = tuple(round(float(v), 3) for v in a.get('bbox', []))
        kp = tuple(round(float(v), 3) for v in a.get('keypoints', []))
        out.append((a.get('id'), b, kp))
    return tuple(out)


def _gt_signature(gt_boxes):
    """GT 框签名：GT 一变化签名就变，用于判断差异指标是否过期。"""
    if not gt_boxes:
        return ''
    return ';'.join(
        '%.3f,%.3f,%.3f,%.3f' % (float(b[0]), float(b[1]),
                                   float(b[2]), float(b[3]))
        for b in gt_boxes)


def _bbox_diff_metrics(gt_boxes, pred_boxes):
    """计算 GT 与预测框差异，返回 (iou_min, coord_px_max, size_px_max)。

    每个 GT 框选 IoU 最高的预测框配对：
    - iou_min: 所有 GT 中最低的最佳 IoU（越小越不贴合）
    - coord_px_max: 所有 GT 中最大坐标差 max(|dx1|,|dy1|,|dx2|,|dy2|)
    - size_px_max: 所有 GT 中最大宽高差 max(|dw|,|dh|)
    没有 GT 或没有预测框时返回 None。
    """
    if not gt_boxes:
        return None
    if not pred_boxes:
        # 有 GT 但模型没有预测框：IoU 默认记 0，便于低 IoU 筛选发现漏检图
        return 0.0, 0.0, 0.0
    iou_min = 1.0
    coord_max = 0.0
    size_max = 0.0
    for g in gt_boxes:
        gx1, gy1, gx2, gy2 = [float(v) for v in g]
        gw = max(0.0, gx2 - gx1)
        gh = max(0.0, gy2 - gy1)
        area_g = gw * gh
        best_iou = -1.0
        best_p = None
        for p in pred_boxes:
            px1, py1, px2, py2 = [float(v) for v in p]
            ix1 = max(gx1, px1); iy1 = max(gy1, py1)
            ix2 = min(gx2, px2); iy2 = min(gy2, py2)
            iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter > 0:
                pw = max(0.0, px2 - px1); ph = max(0.0, py2 - py1)
                iou = inter / (area_g + pw * ph - inter + 1e-6)
            else:
                iou = 0.0
            if iou > best_iou:
                best_iou = iou
                best_p = (px1, py1, px2, py2)
        if best_iou < 0:
            best_iou = 0.0
        if best_iou < iou_min:
            iou_min = best_iou
        if best_p is not None:
            coord = max(abs(gx1 - best_p[0]), abs(gy1 - best_p[1]),
                        abs(gx2 - best_p[2]), abs(gy2 - best_p[3]))
            if coord > coord_max:
                coord_max = coord
            pw = best_p[2] - best_p[0]
            ph = best_p[3] - best_p[1]
            sdiff = max(abs(gw - pw), abs(gh - ph))
            if sdiff > size_max:
                size_max = sdiff
    return round(iou_min, 4), round(coord_max, 2), round(size_max, 2)


def _gt_boxes_xyxy(anns):
    out = []
    for a in anns or []:
        try:
            x, y, w, h = [float(v) for v in a['bbox']]
        except Exception:
            continue
        out.append((x, y, x + w, y + h))
    return out


def _verification_sig(anns):
    """由 GT 框和验证阈值组成的签名，阈值或 GT 变化时重新计算标记。"""
    boxes = sorted(_gt_boxes_xyxy(anns))
    prefix = ('v3|inc-score=%.3f|match-iou=%.3f|wrong-score=%.3f|empty=incomplete;' % (
        predictor.INCOMPLETE_SCORE_THR,
        predictor.PRED_GT_IOU_THR,
        predictor.LOW_SCORE_THR))
    return prefix + ';'.join('%.2f,%.2f,%.2f,%.2f' % b for b in boxes)


def _apply_verification(entry, anns, objs):
    """用缓存的预测结果与当前 GT 重算 incomplete / wrong 标记。"""
    gt = _gt_boxes_xyxy(anns)
    preds = []
    for o in objs or []:
        if not isinstance(o, dict):
            continue
        bb = o.get('bbox')
        if not bb or len(bb) != 4:
            continue
        try:
            sc = float(o.get('_raw_score', o.get('score', 0.0)))
            box = [float(v) for v in bb]
        except Exception:
            continue
        preds.append((sc, box))

    dets_inc = [b for sc, b in preds
                if sc >= predictor.INCOMPLETE_SCORE_THR]
    if not gt:
        # 图像没有任何标注框，也视为标注不全
        incomplete = True
    elif dets_inc:
        incomplete = any(
            max(_iou_xyxy(b, g) for g in gt) < predictor.PRED_GT_IOU_THR
            for b in dets_inc)
    else:
        incomplete = False

    dets_wrong = [b for sc, b in preds
                  if sc >= predictor.LOW_SCORE_THR]
    entry.setdefault('flags', {})['incomplete'] = bool(incomplete)
    wrong_any = False
    ann_entries = entry.setdefault('anns', {})
    for a in anns or []:
        gb = _gt_boxes_xyxy([a])
        if not gb:
            continue
        g = gb[0]
        matched = any(_iou_xyxy(b, g) >= predictor.PRED_GT_IOU_THR
                      for b in dets_wrong)
        is_wrong = not matched
        ann_entries.setdefault(str(a['id']), {})['wrong'] = bool(is_wrong)
        if is_wrong:
            wrong_any = True
    entry['flags']['wrong'] = bool(wrong_any)
    return incomplete, wrong_any


class State:
    def __init__(self, ann_path, images_dir, out_path=None,
                 dataset=None, split=None):
        self.ann_path = Path(ann_path)
        self.out_path = Path(out_path) if out_path else self.ann_path
        self.images_dir = Path(images_dir)
        self.dataset = dataset
        self.split = split
        self.hide_empty = dataset in HIDE_UNLABELED_DATASETS
        self.lock = threading.Lock()

        data = json.load(open(self.ann_path, encoding='utf-8'))
        self.data = data
        self.images = data['images']
        for im in self.images:
            im.setdefault('usable', True)
        self.by_name = {im['file_name']: im for im in self.images}
        self.by_id = {im['id']: im for im in self.images}
        cats = data.get('categories') or [{'id': 1}]
        self.cat_id = cats[0]['id']
        self.next_id = max((a['id'] for a in data['annotations']), default=0) + 1

        self.anns_by_img = {}
        for a in data['annotations']:
            self.anns_by_img.setdefault(a['image_id'], []).append(a)
        self._image_index = None
        self._list_json = None
        # 属性筛选标记（越界/大角度/强光/强背光），优先从 cache 读取
        self.flags_by_img = face_flags.load_or_compute_flags(
            self.ann_path, self.images_dir, self.data)
        # 每次快速保存只更新内存 + 追加小 journal，显式保存/切库/退出时
        # 才重新序列化整个 COCO JSON
        cp = face_flags.cache_path(self.out_path)
        self.journal_path = cp.parent / (cp.stem + '.journal.jsonl')
        self._pending_ids = set()
        self._pending_corrected = set()
        self._pending_usable = {}
        self._replay_journal()
        # 打开数据集/启动软件时自动刷新模型验证标记（标注不全/错误标注）
        try:
            self.refresh_verification_flags()
        except Exception:
            pass

    def _replay_journal(self):
        """启动/重开数据集时恢复上次未写入 COCO JSON 的缓存修改。"""
        jp = self.journal_path
        if not jp.is_file():
            return
        changed = {}
        try:
            with open(jp, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    im = self.by_name.get(rec.get('name'))
                    if im is None:
                        continue
                    iid = im['id']
                    if 'usable' in rec:
                        # 未显式保存前只记为待保存值，不立即改变列表筛选状态
                        self._pending_usable[iid] = bool(rec['usable'])
                    if rec.get('corrected'):
                        self._pending_corrected.add(iid)
                    anns = rec.get('annotations')
                    if isinstance(anns, list):
                        changed[iid] = anns
        except Exception:
            return
        if not changed:
            return
        keep = [a for a in self.data['annotations']
                if a['image_id'] not in changed]
        max_id = self.next_id - 1
        for iid, anns in changed.items():
            keep.extend(anns)
            self.anns_by_img[iid] = anns
            for a in anns:
                try:
                    aid = int(a.get('id', 0))
                except (TypeError, ValueError):
                    continue
                if aid > max_id:
                    max_id = aid
        self.data['annotations'] = keep
        self.next_id = max(self.next_id, max_id + 1)
        self._pending_ids = set(changed.keys())

    def _append_journal_locked(self, name, usable, anns, corrected=False):
        jp = self.journal_path
        jp.parent.mkdir(parents=True, exist_ok=True)
        rec = {'name': name, 'usable': bool(usable),
               'corrected': bool(corrected), 'annotations': anns}
        line = json.dumps(rec, ensure_ascii=False,
                          separators=(',', ':')) + '\n'
        with open(jp, 'a', encoding='utf-8') as f:
            f.write(line)
            f.flush()

    def _clear_journal_locked(self):
        try:
            self.journal_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _write_coco_locked(self):
        """把内存中的完整 COCO 序列化到磁盘（调用方需持有 self.lock）。"""
        out = self.out_path
        tmp = out.with_suffix(out.suffix + '.tmp')
        bak = out.with_suffix(out.suffix + '.bak')
        # 用 json.dumps 一次生成字符串再写入：比 json.dump 直接写文件
        # 少大量小 fragment write 调用（48MB 约 1.5s -> 0.35s）
        text = json.dumps(self.data, ensure_ascii=False,
                          separators=(',', ':'))
        with open(tmp, 'w', encoding='utf-8') as f:
            f.write(text)
        # 用 rename 保留旧文件为 .bak，避免每次保存复制 48MB
        if out.exists():
            os.replace(out, bak)
        os.replace(tmp, out)

    def flush(self):
        """把缓存的修改一次性写入 COCO JSON，返回是否实际写出了文件。"""
        with self.lock:
            if not self._pending_ids:
                self._clear_journal_locked()
                return False
            for iid, val in self._pending_usable.items():
                im = self.by_id.get(iid)
                if im is not None:
                    im['usable'] = bool(val)
            self._pending_usable.clear()
            for iid in self._pending_corrected:
                im = self.by_id.get(iid)
                if im is not None:
                    im['corrected'] = True
            self._write_coco_locked()
            self._pending_ids.clear()
            self._pending_corrected.clear()
            self._clear_journal_locked()
            return True

    def pred_gt_metrics(self, score_thr=None):
        """返回当前数据集的预测-GT bbox 差异指标。

        每次调用都会用当前 GT 签名检查缓存：GT 改过或新预推理出的图
        才重新计算，没变化直接读 SQLite 缓存。
        """
        if score_thr is None:
            score_thr = predictor.DEFAULT_SCORE_THR
        img_root = str(self.images_dir.resolve())
        name_by_path = {}
        gt_by_name = {}
        sig_by_name = {}
        for im in self.images:
            name = im['file_name']
            rel = str(name).replace('\\', '/')
            path = (rel if os.path.isabs(rel)
                    else os.path.normpath(os.path.join(img_root, rel)))
            name_by_path[path] = name
            gts = []
            for a in self.anns_by_img.get(im['id']) or []:
                x, y, w, h = a['bbox']
                gts.append([float(x), float(y),
                            float(x) + float(w), float(y) + float(h)])
            gt_by_name[name] = gts
            sig_by_name[name] = _gt_signature(gts)

        ann_resolved = str(self.ann_path.resolve())
        pred_index = predictor.disk_prediction_index()
        metric_sigs = predictor.disk_metric_sigs(self.ann_path)
        stale = []
        for key, path in pred_index.items():
            name = name_by_path.get(os.path.normpath(path))
            if name is None:
                continue        # 其他数据集的预测记录
            if metric_sigs.get(key) != sig_by_name.get(name, ''):
                stale.append((key, name))
        if stale:
            objs_by_key = predictor.disk_load_prediction_objects(
                [k for k, _ in stale])
            rows = []
            for key, name in stale:
                objs = objs_by_key.get(key)
                if objs is None:
                    continue
                pred_boxes = []
                for o in objs:
                    sc = o.get('_raw_score', o.get('score', 0.0))
                    if float(sc) > score_thr:
                        bb = o.get('bbox')
                        if bb and len(bb) == 4:
                            pred_boxes.append(bb)
                m = _bbox_diff_metrics(gt_by_name.get(name) or [],
                                       pred_boxes)
                sig = sig_by_name.get(name, '')
                if m is None:
                    rows.append((key, name, ann_resolved, sig,
                                 None, None, None))
                else:
                    rows.append((key, name, ann_resolved, sig,
                                 m[0], m[1], m[2]))
            if rows:
                predictor.disk_save_metrics(rows)
        metrics = predictor.disk_get_metrics(
            set(self.by_name.keys()), self.ann_path)
        return dict(metrics=metrics, computed=len(metrics),
                    total=len(self.images), score_thr=score_thr)

    def resolve_image(self, rel):
        """在图像目录（含子目录）中查找图像文件，找不到返回 None。"""
        root = self.images_dir.resolve()
        rel = rel.replace('\\', '/')
        for cand in (self.images_dir / rel,
                     self.images_dir / os.path.basename(rel)):
            try:
                p = cand.resolve()
            except Exception:
                continue
            try:
                p.relative_to(root)
            except ValueError:
                continue
            if p.is_file():
                return p
        # 子目录递归索引（如 WIDER 的 event/xxx.jpg，或选择的是根目录）
        if self._image_index is None:
            index = {}
            for dirpath, _, files in os.walk(root):
                for fn in files:
                    if fn.lower().endswith(IMAGE_EXTS):
                        index.setdefault(fn, os.path.join(dirpath, fn))
            self._image_index = index
        hit = self._image_index.get(os.path.basename(rel))
        if hit:
            return Path(hit).resolve()
        return None

    def _image_flags(self, image_id):
        fl = self.flags_by_img.get(image_id) or {}
        flags = fl.get('flags') or {}
        return {k: bool(flags.get(k, False))
                for k in face_flags.FLAG_KEYS}

    def _ann_flags(self, image_id):
        fl = self.flags_by_img.get(image_id) or {}
        return fl.get('anns') or {}

    def refresh_verification_flags(self, force=False, retry_missing=False):
        """根据当前 GT 和磁盘预测缓存自动更新 incomplete / wrong 标记。

        打开数据集、刷新页面或全量推理完成后调用；只对 GT 框变化或尚未
        验证过的图片重算，避免每次都全量读取预测缓存。
        """
        with self.lock:
            return self._refresh_verification_flags_locked(force, retry_missing)

    def _refresh_verification_flags_locked(self, force=False, retry_missing=False):
        cache_verified = face_flags.cache_is_verified(self.ann_path)
        to_compute = []
        changed_empty = False
        for i, im in enumerate(self.images):
            if im['id'] in self._pending_ids:
                # 有未保存修改的图片：筛选标记保持旧值，等按 S 显式保存后再更新
                continue
            anns = self.anns_by_img.get(im['id']) or []
            sig = _verification_sig(anns)
            entry = self.flags_by_img.get(im['id'])
            created = not isinstance(entry, dict)
            if created:
                entry = {'flags': {k: False for k in face_flags.FLAG_KEYS},
                         'anns': {}}
                self.flags_by_img[im['id']] = entry
            if not anns:
                # 没有任何标注框的图像直接视为标注不全（不依赖模型预测）
                flags = entry.setdefault('flags', {})
                if created or not flags.get('incomplete') or flags.get('wrong'):
                    changed_empty = True
                flags['incomplete'] = True
                flags['wrong'] = False
                entry['verif_sig'] = sig
                entry.pop('verif_missing_pred', None)
                continue
            if created:
                to_compute.append((im, anns, sig, entry))
                continue
            old_sig = entry.get('verif_sig')
            missing_pred = bool(entry.get('verif_missing_pred'))
            if old_sig is None:
                if force or not cache_verified:
                    to_compute.append((im, anns, sig, entry))
                else:
                    # 旧缓存（已验证）无签名：沿用现有验证标记，补上签名
                    entry['verif_sig'] = sig
                continue
            if force or old_sig != sig or (retry_missing and missing_pred):
                to_compute.append((im, anns, sig, entry))

        if not to_compute:
            if changed_empty:
                face_flags.save_flags_cache(self.ann_path, self.flags_by_img,
                                            verified=True)
                self._list_json = None
            return dict(checked=0, updated=0, incomplete=0, wrong=0,
                        total=len(self.images))
        paths = []
        metas = []
        for im, anns, sig, entry in to_compute:
            p = self.resolve_image(im['file_name'])
            if p is None:
                continue
            paths.append(p)
            metas.append((im, anns, sig, entry))
        pred_map = predictor.disk_load_predictions(paths)
        updated = 0
        n_inc = n_wrong = 0
        for j, (im, anns, sig, entry) in enumerate(metas):
            objs = pred_map.get(j)
            if objs is None:
                entry['verif_missing_pred'] = True
                entry['verif_sig'] = sig
                continue
            inc, wr = _apply_verification(entry, anns, objs)
            entry['verif_sig'] = sig
            entry.pop('verif_missing_pred', None)
            updated += 1
            if inc:
                n_inc += 1
            if wr:
                n_wrong += 1
        if updated or changed_empty or (to_compute and not cache_verified):
            face_flags.save_flags_cache(self.ann_path, self.flags_by_img,
                                        verified=True)
            self._list_json = None
        return dict(checked=len(to_compute), updated=updated,
                    incomplete=n_inc, wrong=n_wrong,
                    total=len(self.images))

    def list_images(self):
        out = []
        for im in self.images:
            anns = self.anns_by_img.get(im['id'])
            if self.hide_empty and not anns:
                continue                # COCO-WholeBody 等：跳过无标注图
            # 每张图所有标注框的 [宽, 高]（像素取整），供前端按 bbox 尺寸筛选
            boxes = [[int(round(float(a['bbox'][2]))),
                      int(round(float(a['bbox'][3])))] for a in anns] \
                if anns else []
            out.append(dict(name=im['file_name'], width=im['width'],
                            height=im['height'],
                            has_ann=bool(anns),
                            usable=bool(im.get('usable', True)),
                            corrected=bool(im.get('corrected', False)),
                            boxes=boxes,
                            flags=self._image_flags(im['id'])))
        return out

    def list_images_json(self):
        """缓存 /api/list 的 JSON 字符串，避免重复序列化大列表。"""
        if self._list_json is None:
            self._list_json = json.dumps(self.list_images(),
                                         ensure_ascii=False)
        return self._list_json

    def info(self):
        num_images = len(self.images)
        if self.hide_empty:
            num_images = sum(1 for im in self.images
                             if self.anns_by_img.get(im['id']))
        return dict(ann=str(self.ann_path), images=str(self.images_dir),
                    out=str(self.out_path), num_images=num_images,
                    dataset=self.dataset, split=self.split,
                    pending=len(self._pending_ids))

    def load_ann(self, name):
        im = self.by_name.get(name)
        if im is None:
            return dict(width=0, height=0, objects=[], usable=True)
        objects = []
        for a in self.anns_by_img.get(im['id'], []):
            x, y, w, h = a['bbox']
            kp = a['keypoints']
            points = [[kp[i], kp[i + 1], kp[i + 2]]
                      for i in range(0, len(kp), 3)]
            af = self._ann_flags(im['id']).get(str(a['id']), {})
            objects.append(dict(id=a['id'], name='face',
                                bbox=[x, y, x + w, y + h], points=points,
                                flags=af))
        return dict(width=im['width'], height=im['height'], objects=objects,
                    usable=bool(self._pending_usable.get(
                        im['id'], im.get('usable', True))),
                    corrected=bool(im.get('corrected', False)),
                    flags=self._image_flags(im['id']))

    def save_ann(self, payload, flush=False):
        name = payload['name']
        im = self.by_name.get(name)
        if im is None:
            raise ValueError('unknown image: %s' % name)
        image_id = im['id']

        # 第一阶段：锁内解析并更新内存中的标注与待保存状态（不做模型推理）
        with self.lock:
            old = self.anns_by_img.get(image_id, [])
            old_sig = _ann_signature(old)
            old_by_id = {a['id']: a for a in old}
            new_list = []
            for obj in payload.get('objects', []):
                x1, y1, x2, y2 = [float(v) for v in obj['bbox']]
                aid = obj.get('id')
                a = old_by_id.get(aid)
                if a is None:
                    a = dict(id=self.next_id, image_id=image_id,
                             category_id=self.cat_id, iscrowd=0,
                             segmentation=[])
                    self.next_id += 1
                a['bbox'] = [x1, y1, max(x2 - x1, 1.0), max(y2 - y1, 1.0)]
                a['area'] = round(a['bbox'][2] * a['bbox'][3], 2)
                kps = []
                for x, y, v in obj.get('points', []):
                    kps.extend([float(x), float(y), int(v)])
                a['keypoints'] = kps
                a['num_keypoints'] = sum(
                    1 for i in range(2, len(kps), 3) if kps[i] > 0)
                new_list.append(a)

            self.data['annotations'] = [
                a for a in self.data['annotations']
                if a['image_id'] != image_id] + new_list
            self.anns_by_img[image_id] = new_list
            gt_changed = _ann_signature(new_list) != old_sig
            if gt_changed:
                self._pending_corrected.add(image_id)
            if 'usable' in payload:
                # 未显式保存前只记为待保存值，不立即改变列表筛选状态
                self._pending_usable[image_id] = bool(payload['usable'])
            cur_usable = self._pending_usable.get(
                image_id, bool(im.get('usable', True)))
            # 立即让 /api/list 缓存失效，避免保存/刷新并发时读到旧列表
            self._list_json = None

            jobs = []
            pending_usable = {}
            pending_corrected = set()
            if flush:
                # 显式保存：取出所有待保存图片的快照，稍后在锁外计算筛选标记
                pending_ids = set(self._pending_ids) | {image_id}
                for iid in pending_ids:
                    self._pending_ids.discard(iid)
                    im_i = self.by_id.get(iid)
                    if im_i is None:
                        continue
                    jobs.append((iid, list(self.anns_by_img.get(iid, [])),
                                 im_i))
                pending_usable = dict(self._pending_usable)
                self._pending_usable.clear()
                pending_corrected = set(self._pending_corrected)
                self._pending_corrected.clear()
            else:
                # 快速保存：只更新内存 + 追加小 journal，不改筛选标记；
                # 点击保存（S）后才更新筛选并写入 JSON。
                self._append_journal_locked(
                    name, cur_usable, new_list,
                    bool(im.get('corrected', False)) or
                    image_id in self._pending_corrected)
                self._pending_ids.add(image_id)
                flushed = False

        if flush:
            # 第二阶段：模型验证可能较慢，放在锁外执行，避免阻塞其他请求
            results = []
            for iid, anns_i, im_i in jobs:
                results.append((iid, anns_i,
                                self._compute_verification(iid, anns_i, im_i)))
            # 第三阶段：锁内应用结果并一次性写入 COCO JSON
            with self.lock:
                applied = False
                for iid, anns_i, res in results:
                    if res is None:
                        continue
                    # 计算期间该图若又被修改，跳过本次结果，等下次保存再算
                    if _verification_sig(self.anns_by_img.get(iid, [])) != \
                            _verification_sig(anns_i):
                        continue
                    new_fl, incomplete, wrong_map, pred_ok = res
                    self.flags_by_img[iid] = new_fl
                    face_flags.set_incomplete_override(
                        self.ann_path, iid, bool(incomplete))
                    if pred_ok:
                        face_flags.set_wrong_overrides(
                            self.ann_path, iid, wrong_map)
                    applied = True
                if applied:
                    face_flags.save_flags_cache(
                        self.ann_path, self.flags_by_img, verified=True)
                for iid, uv in pending_usable.items():
                    if iid in self._pending_usable:
                        continue        # 期间又有更新的修改，留给下次保存
                    im_i = self.by_id.get(iid)
                    if im_i is not None:
                        im_i['usable'] = bool(uv)
                for iid in pending_corrected:
                    im_i = self.by_id.get(iid)
                    if im_i is not None:
                        im_i['corrected'] = True
                # 若计算期间没有新的快速保存写入 journal，则清空 journal
                if not self._pending_ids:
                    self._clear_journal_locked()
                self._write_coco_locked()
                self._list_json = None
                flushed = True

        with self.lock:
            return dict(objects=len(new_list),
                        ann_ids=[a.get('id') for a in new_list],
                        flags=self._image_flags(image_id),
                        anns=self._ann_flags(image_id),
                        pending=len(self._pending_ids),
                        flushed=flushed,
                        corrected=bool(im.get('corrected', False)))

    def _compute_verification(self, image_id, new_list, im):
        """计算一张图的筛选标记，不修改共享状态（模型验证可能较慢）。"""
        name = im.get('file_name')
        old_entry = self.flags_by_img.get(image_id) or {}
        old_incomplete = bool(
            (old_entry.get('flags') or {}).get('incomplete', False))
        try:
            p = self.resolve_image(name)
            gray = face_flags._load_reduced_gray(p) if p is not None else None
            new_fl = face_flags.compute_image_flags(im, new_list, gray)
            incomplete = old_incomplete
            wrong_map = {}
            pred_ok = False
            if p is not None:
                try:
                    # 使用统一匹配阈值判断“标注不全”和“错误标注”。
                    preds = predictor.predict_image(
                        p, score_thr=min(predictor.INCOMPLETE_SCORE_THR,
                                          predictor.LOW_SCORE_THR))
                    gt = []
                    for a in new_list:
                        x, y, w, h = a['bbox']
                        gt.append([float(x), float(y),
                                   float(x + w), float(y + h)])
                    dets_inc = [d for d in preds
                                if d['score'] >= predictor.INCOMPLETE_SCORE_THR]
                    if not gt:
                        incomplete = True
                    elif not dets_inc:
                        incomplete = False
                    else:
                        unmatched = False
                        for det in dets_inc:
                            bb = det['bbox']
                            if max(_iou_xyxy(bb, g) for g in gt) < predictor.PRED_GT_IOU_THR:
                                unmatched = True
                                break
                        incomplete = unmatched
                    for a, g in zip(new_list, gt):
                        matched = False
                        for det in preds:
                            if (det['score'] >= predictor.LOW_SCORE_THR and
                                    _iou_xyxy(det['bbox'], g) >= predictor.PRED_GT_IOU_THR):
                                matched = True
                                break
                        wrong_map[str(a['id'])] = not matched
                    pred_ok = True
                except Exception:
                    pass
            if not pred_ok:
                old_anns = old_entry.get('anns', {})
                for a in new_list:
                    aid = str(a['id'])
                    wrong_map[aid] = bool(
                        old_anns.get(aid, {}).get('wrong', False))
            if not new_list:
                # 标注全部删光后也属于标注不全
                incomplete = True
            new_fl['flags']['incomplete'] = bool(incomplete)
            new_ann_flags = new_fl.setdefault('anns', {})
            for aid, wv in wrong_map.items():
                new_ann_flags.setdefault(aid, {})['wrong'] = bool(wv)
            new_fl['flags']['wrong'] = bool(any(wrong_map.values()))
            if pred_ok:
                new_fl['verif_sig'] = _verification_sig(new_list)
        except Exception:
            return None
        try:
            predictor.disk_delete_metric(name, self.ann_path)
        except Exception:
            pass
        return new_fl, bool(incomplete), wrong_map, pred_ok

def browse_dir(path_str):
    """列出目录下的子文件夹和标注候选文件（.json/.txt）。"""
    if path_str:
        p = Path(path_str).expanduser()
        try:
            p = p.resolve()
        except Exception:
            pass
        if p.is_file():
            p = p.parent
    else:
        p = None
    if p is None or not p.exists() or not p.is_dir():
        p = Path.home()

    dirs, files = [], []
    try:
        entries = sorted(p.iterdir(),
                         key=lambda x: (not x.is_dir(), x.name.lower()))
    except (PermissionError, OSError):
        entries = []
    for e in entries:
        if e.name.startswith('.'):
            continue
        try:
            if e.is_dir():
                dirs.append(e.name)
            elif e.suffix.lower() in ('.json', '.txt'):
                files.append(e.name)
        except OSError:
            continue
    return dict(path=str(p), parent=str(p.parent), dirs=dirs, files=files)


# ---------------------------------------------------------------- 全量推理
_PC_PROGRESS_RE = re.compile(
    r'^\[(?P<tag>[^\]]+)\]\s+(?P<step>\d+)/(?P<todo>\d+)\s+'
    r'\((?P<pct>[\d.]+)%\)\s+(?P<rate>[\d.]+)\s+img/s ETA '
    r'(?P<eta>[\d.]+)\s+min')
_PC_TOTAL_RE = re.compile(
    r'^\[(?P<tag>[^\]]+)\]\s+total=(?P<total>\d+)\s+'
    r'missing=(?P<missing>\d+)\s+cached=(?P<cached>\d+)\s+'
    r'todo=(?P<todo>\d+)')

_PC_LOCK = threading.Lock()
_PC_PROC = None
_PC_JOB = {
    'id': 0, 'status': 'idle', 'ann': '', 'images': '',
    'dataset': '', 'split': '', 'total': 0, 'cached': 0,
    'step': 0, 'step_total': 0, 'done': 0, 'percent': 0.0,
    'rate': 0.0, 'eta_min': 0.0, 'message': '', 'log': '',
    'started_at': 0.0, 'finished_at': 0.0, 'returncode': None,
    'error': '',
}


def _pc_snapshot_locked():
    snap = {k: v for k, v in _PC_JOB.items() if not k.startswith('_')}
    proc = _PC_PROC
    snap['running'] = bool(
        snap.get('status') == 'running' and proc is not None
        and proc.poll() is None)
    return snap


def _precompute_snapshot():
    with _PC_LOCK:
        return _pc_snapshot_locked()


def _precompute_reader(proc, logf, job_id):
    """读取预推理子进程日志，解析进度并写日志文件。"""
    exc_msg = None
    try:
        for raw in proc.stdout:
            line = raw.rstrip('\r\n')
            try:
                logf.write(line + '\n')
                logf.flush()
            except Exception:
                pass
            with _PC_LOCK:
                if _PC_JOB.get('id') != job_id:
                    continue
                m = _PC_TOTAL_RE.match(line)
                if m:
                    total = int(m.group('total'))
                    cached = int(m.group('cached'))
                    _PC_JOB.update(
                        total=total, cached=cached, step=0,
                        step_total=int(m.group('todo')), done=cached,
                        percent=round(100.0 * cached / total, 1)
                        if total else 0.0,
                        message=line)
                    continue
                m = _PC_PROGRESS_RE.match(line)
                if m:
                    step = int(m.group('step'))
                    todo = int(m.group('todo'))
                    total = int(_PC_JOB.get('total') or 0)
                    cached = int(_PC_JOB.get('cached') or 0)
                    done = min(total, cached + step) if total else cached + step
                    pct = (100.0 * done / total) if total else (
                        100.0 if todo == 0 else float(m.group('pct')))
                    _PC_JOB.update(
                        step=step, step_total=todo, done=done,
                        percent=round(pct, 1),
                        rate=float(m.group('rate')),
                        eta_min=float(m.group('eta')),
                        message=line)
                    continue
                if ('完成，用时' in line or '没有图像可处理' in line):
                    _PC_JOB['message'] = line
                elif ('Traceback' in line or 'Error' in line
                      or '失败' in line):
                    _PC_JOB['message'] = line
        rc = proc.wait()
        try:
            logf.close()
        except Exception:
            pass
    except Exception as exc:
        exc_msg = str(exc)
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            rc = proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            rc = proc.poll()
        try:
            logf.close()
        except Exception:
            pass
    with _PC_LOCK:
        if _PC_JOB.get('id') == job_id:
            _PC_JOB['returncode'] = rc
            _PC_JOB['finished_at'] = time.time()
            if rc == 0 and exc_msg is None:
                _PC_JOB['status'] = 'done'
                _PC_JOB['percent'] = 100.0
                if _PC_JOB.get('total'):
                    _PC_JOB['done'] = _PC_JOB['total']
                if not _PC_JOB.get('message'):
                    _PC_JOB['message'] = '全量推理完成'
            else:
                _PC_JOB['status'] = 'error'
                _PC_JOB['error'] = exc_msg or (
                    '推理进程异常退出（returncode=%s）' % rc)


def start_precompute(state, force=False):
    """启动全量推理子进程（对当前数据集所有图像写入预测缓存）。"""
    global _PC_PROC
    if state is None:
        raise ValueError('没有打开的数据集')
    ann = str(state.ann_path.resolve())
    images = str(state.images_dir.resolve())
    if not Path(ann).is_file():
        raise ValueError('标注文件不存在: %s' % ann)
    if not Path(images).is_dir():
        raise ValueError('图像目录不存在: %s' % images)
    with _PC_LOCK:
        if (_PC_PROC is not None and _PC_PROC.poll() is None
                and _PC_JOB.get('status') == 'running'):
            snap = _pc_snapshot_locked()
            snap['already_running'] = True
            return snap
        cfg = predictor.get_config()
        tag = '%s_%s' % (state.dataset or 'manual',
                         state.split or 'manual')
        tag_safe = re.sub(r'[^0-9A-Za-z_.-]+', '_', tag).strip('_')
        tag_safe = tag_safe or 'manual'
        logs = HERE / 'logs'
        logs.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y-%m-%d_%H%M%S')
        log_path = logs / ('precompute_%s_%s.log' % (tag_safe, stamp))
        cmd = [
            sys.executable, str(HERE / 'precompute_predictions.py'),
            '--ann', ann, '--images', images,
            '--weights', cfg['weights'], '--arch', cfg['arch'],
            '--batch-size', '16', '--log-every', '5',
        ]
        if force:
            cmd.append('--force')
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        logf = open(log_path, 'w', encoding='utf-8')
        try:
            proc = subprocess.Popen(
                cmd, cwd=str(HERE), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        except Exception:
            logf.close()
            raise
        _PC_JOB.update(
            id=_PC_JOB.get('id', 0) + 1, status='running',
            ann=ann, images=images, dataset=state.dataset or '',
            split=state.split or '',
            total=len(getattr(state, 'images', None) or []),
            cached=0, step=0, step_total=0, done=0, percent=0.0,
            rate=0.0, eta_min=0.0,
            message='正在启动全量推理…', log=str(log_path),
            started_at=time.time(), finished_at=0.0,
            returncode=None, error='')
        _PC_PROC = proc
        job_id = _PC_JOB['id']
        threading.Thread(target=_precompute_reader,
                         args=(proc, logf, job_id),
                         daemon=True).start()
        return _pc_snapshot_locked()


def stop_precompute_on_exit():
    proc = _PC_PROC
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    state = None

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype='application/json', no_store=False,
              gzip_ok=False, cache_seconds=0):
        if isinstance(body, str):
            body = body.encode('utf-8')
        use_gzip = (gzip_ok and len(body) > 1024 and
                    'gzip' in self.headers.get('Accept-Encoding', ''))
        if use_gzip:
            body = gzip.compress(body, compresslevel=5)
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        if use_gzip:
            self.send_header('Content-Encoding', 'gzip')
            self.send_header('Vary', 'Accept-Encoding')
        self.send_header('Content-Length', str(len(body)))
        if no_store:
            self.send_header('Cache-Control', 'no-store')
        elif cache_seconds:
            self.send_header('Cache-Control',
                             'public, max-age=%d' % cache_seconds)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False),
                   'application/json; charset=utf-8', no_store=True,
                   gzip_ok=True)

    def do_GET(self):
        p = urlparse(self.path)
        st = self.state
        if p.path in ('/', '/index.html'):
            return self._send(200, (STATIC / 'index.html').read_bytes(),
                              'text/html; charset=utf-8', no_store=True)
        if p.path == '/api/info':
            return self._json(st.info())
        if p.path == '/api/datasets':
            return self._json(discover_datasets())
        if p.path == '/api/browse':
            path = parse_qs(p.query).get('path', [''])[0]
            return self._json(browse_dir(path))
        if p.path == '/api/list':
            return self._send(200, st.list_images_json(),
                              'application/json; charset=utf-8',
                              no_store=True, gzip_ok=True)
        if p.path == '/api/pred_gt_metrics':
            try:
                return self._json(st.pred_gt_metrics())
            except Exception as exc:
                return self._json({'error': '指标计算失败: %s' % exc}, 500)
        if p.path == '/api/precompute_status':
            return self._json(_precompute_snapshot())
        if p.path == '/api/refresh_verification':
            q = parse_qs(p.query)
            force = q.get('force', ['0'])[0].lower() in ('1', 'true', 'yes')
            retry_missing = q.get('retry_missing', ['0'])[0].lower() in (
                '1', 'true', 'yes')
            try:
                res = st.refresh_verification_flags(
                    force=force, retry_missing=retry_missing)
                return self._json(dict(ok=True, **res))
            except Exception as exc:
                return self._json({'error': '验证标记刷新失败: %s' % exc}, 500)
        if p.path == '/api/ann':
            name = parse_qs(p.query).get('name', [''])[0]
            if not name:
                return self._json({'error': 'missing name'}, 400)
            return self._json(st.load_ann(name))
        if p.path == '/api/predict':
            q = parse_qs(p.query)
            name = q.get('name', [''])[0]
            if not name:
                return self._json({'error': 'missing name'}, 400)
            path = st.resolve_image(name)
            if path is None:
                return self._json({'error': 'image not found: %s' % name}, 404)
            try:
                thr = float(q.get('thr', [predictor.DEFAULT_SCORE_THR])[0])
            except (TypeError, ValueError):
                thr = predictor.DEFAULT_SCORE_THR
            try:
                objs = predictor.predict_image(path, score_thr=thr)
                return self._json({'objects': objs, 'score_thr': thr})
            except Exception as exc:
                return self._json({'error': '预测失败: %s' % exc}, 500)
        if p.path.startswith('/images/'):
            rel = unquote(p.path[len('/images/'):])
            path = st.resolve_image(rel)
            if path is None:
                return self._send(404, 'not found', 'text/plain')
            ctype = CTYPES.get(path.suffix.lower(), 'application/octet-stream')
            return self._send(200, path.read_bytes(), ctype,
                              cache_seconds=120)
        self._send(404, 'not found', 'text/plain')

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get('Content-Length', 0))
        if path == '/api/open':
            try:
                payload = json.loads(self.rfile.read(length).decode('utf-8'))
            except Exception:
                return self._json({'error': 'bad json'}, 400)
            ds_name = str(payload.get('dataset', '')).strip()
            sp_name = str(payload.get('split', '')).strip()
            if ds_name or sp_name:
                sp = find_split(ds_name, sp_name)
                if sp is None:
                    return self._json({
                        'error': '数据集/划分不存在或没有 COCO 标注: %s/%s'
                                 % (ds_name, sp_name)}, 400)
                ann_req = str(payload.get('ann', '')).strip()
                if ann_req:
                    # 允许在当前数据集/划分下切换 JSON 文件，同时保留 dataset/split
                    allowed = set(sp.get('jsons') or [sp['ann']])
                    try:
                        ann_req_res = str(Path(ann_req).resolve())
                    except OSError:
                        ann_req_res = ann_req
                    allowed_res = set()
                    for a in allowed:
                        try:
                            allowed_res.add(str(Path(a).resolve()))
                        except OSError:
                            allowed_res.add(a)
                    if ann_req_res not in allowed_res:
                        return self._json({
                            'error': '该 JSON 不属于当前数据集/划分: %s' % ann_req},
                            400)
                    ann = ann_req_res
                else:
                    ann = sp['ann']
                images = sp['images']
            else:
                ann = str(payload.get('ann', '')).strip()
                images = str(payload.get('images', '')).strip()
            out = str(payload.get('out', '')).strip() or None
            if not ann or not images:
                return self._json({'error': '请填写标注文件和图像文件夹'}, 400)
            if not Path(ann).is_file():
                return self._json({'error': '标注文件不存在: %s' % ann}, 400)
            if not Path(images).is_dir():
                return self._json({'error': '图像文件夹不存在: %s' % images}, 400)
            # 打开新数据集前先把当前数据集缓存的修改写入 COCO JSON
            old_state = Handler.state
            if old_state is not None:
                try:
                    old_state.flush()
                except Exception as exc:
                    return self._json({
                        'error': '当前数据集保存失败: %s' % exc}, 500)
            try:
                new_state = State(ann, images, out,
                                  dataset=ds_name or None,
                                  split=sp_name or None)
            except Exception as exc:
                return self._json({'error': '加载标注失败: %s' % exc}, 400)
            # 抽查前 20 张，提示标注与图像目录是否匹配
            sample = new_state.images[:20]
            found, missing_example = 0, None
            for im in sample:
                if new_state.resolve_image(im['file_name']) is not None:
                    found += 1
                elif missing_example is None:
                    missing_example = im['file_name']
            if sample and found == 0:
                return self._json({
                    'error': '图像目录下找不到标注中的图像（例如 %s）。'
                             '请检查图像目录是否与标注匹配。' % missing_example
                }, 400)
            warning = None
            if sample and found < len(sample):
                warning = ('部分图像找不到：示例 %s（%d/%d 可找到）'
                           % (missing_example, found, len(sample)))
            Handler.state = new_state
            resp = {'ok': True, 'info': new_state.info()}
            if warning:
                resp['warning'] = warning
            return self._json(resp)
        if path == '/api/precompute':
            payload = {}
            if length > 0:
                try:
                    payload = json.loads(
                        self.rfile.read(length).decode('utf-8'))
                except Exception:
                    payload = {}
            st = self.state
            if st is None:
                return self._json({'error': '没有打开的数据集'}, 400)
            if _precompute_snapshot().get('running'):
                return self._json({'ok': True,
                                   'job': _precompute_snapshot()})
            # 先把未写入的 GT 修改落盘，保证子进程算出的差异指标用最新 GT
            try:
                st.flush()
            except Exception as exc:
                return self._json({'error': '保存当前标注失败: %s' % exc}, 500)
            try:
                job = start_precompute(
                    st, force=bool(payload.get('force', False)))
            except Exception as exc:
                return self._json({'error': '启动全量推理失败: %s' % exc}, 500)
            return self._json({'ok': True, 'job': job})
        if path == '/api/predict_batch':
            try:
                payload = json.loads(self.rfile.read(length).decode('utf-8'))
            except Exception:
                return self._json({'error': 'bad json'}, 400)
            names = payload.get('names')
            if not isinstance(names, list) or not names:
                return self._json({'error': 'missing names'}, 400)
            try:
                thr = float(payload.get('thr', predictor.DEFAULT_SCORE_THR))
            except (TypeError, ValueError):
                thr = predictor.DEFAULT_SCORE_THR
            st = self.state
            results = {}
            valid_names, paths = [], []
            seen = set()
            for raw_name in names:
                nm = str(raw_name)
                if nm in seen:
                    continue
                seen.add(nm)
                p = st.resolve_image(nm)
                if p is None:
                    results[nm] = {'error': 'image not found: %s' % nm}
                else:
                    valid_names.append(nm)
                    paths.append(p)
            if paths:
                try:
                    objs_list = predictor.predict_batch(paths, score_thr=thr)
                    for nm, objs in zip(valid_names, objs_list):
                        results[nm] = {'objects': objs}
                except Exception:
                    # 整批失败（如某张图损坏）时逐张兜底，避免影响其他图
                    for nm, p in zip(valid_names, paths):
                        try:
                            results[nm] = {
                                'objects': predictor.predict_image(p, score_thr=thr)}
                        except Exception as exc:
                            results[nm] = {'error': '预测失败: %s' % exc}
            return self._json({'results': results, 'score_thr': thr})
        if path == '/api/flush':
            if length > 0:
                try:
                    self.rfile.read(length)
                except Exception:
                    pass
            try:
                flushed = self.state.flush() if self.state is not None else False
            except Exception as exc:
                return self._json({'ok': False, 'error': str(exc)}, 500)
            pending = len(self.state._pending_ids) if self.state is not None else 0
            out = str(self.state.out_path) if self.state is not None else ''
            return self._json({'ok': True, 'flushed': bool(flushed),
                               'pending': pending, 'out': out})
        if path != '/api/save':
            return self._send(404, 'not found', 'text/plain')
        try:
            payload = json.loads(self.rfile.read(length).decode('utf-8'))
        except Exception:
            return self._json({'error': 'bad json'}, 400)
        try:
            res = self.state.save_ann(
                payload, flush=bool(payload.get('flush', False)))
        except Exception as exc:
            return self._json({'error': str(exc)}, 400)
        return self._json({'ok': True, 'objects': res['objects'],
                           'out': str(self.state.out_path),
                           'flags': res['flags'], 'anns': res['anns'],
                           'pending': res.get('pending', 0),
                           'flushed': bool(res.get('flushed', False)),
                           'corrected': bool(res.get('corrected', False)),
                           'ann_ids': res.get('ann_ids', [])})


def main():
    parser = argparse.ArgumentParser('网页版 COCO 标注工具')
    parser.add_argument('--ann', default=None,
                        help='COCO JSON（默认使用 wider_face/train）')
    parser.add_argument('--images', default=None,
                        help='图像目录（默认使用 wider_face/train）')
    parser.add_argument('--out', default=None,
                        help='保存路径，默认覆盖 --ann')
    parser.add_argument('--dataset', default=None,
                        help='注册数据集名（如 AFLW），未指定 --ann 时用于定位划分')
    parser.add_argument('--split', default=None,
                        help='划分名（train/val/test），配合 --dataset 使用')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--predict-weights', default=None,
                        help='“显示预测”使用的模型权重，默认 weights/scrfd_10g_epoch_077.pth')
    parser.add_argument('--predict-arch', default=None,
                        help='预测模型规模，默认 10g')
    args = parser.parse_args()
    predictor.configure(weights=args.predict_weights, arch=args.predict_arch)

    ds_name = sp_name = None
    if args.ann or args.images:
        ann = args.ann or str(DEFAULT_ANN)
        images = args.images or str(DEFAULT_IMAGES)
    elif args.dataset:
        sp = None
        for ds in discover_datasets():
            if ds['name'] != args.dataset:
                continue
            for item in ds['splits']:
                if not args.split or item['split'] == args.split:
                    sp = item
                    break
            break
        if sp is None:
            sp = default_split()
        if sp is None:
            ann, images = str(DEFAULT_ANN), str(DEFAULT_IMAGES)
        else:
            ann, images = sp['ann'], sp['images']
            ds_name, sp_name = sp['dataset'], sp['split']
    else:
        sp = default_split()
        if sp is None:
            ann, images = str(DEFAULT_ANN), str(DEFAULT_IMAGES)
        else:
            ann, images = sp['ann'], sp['images']
            ds_name, sp_name = sp['dataset'], sp['split']

    state = State(ann, images, args.out,
                  dataset=ds_name, split=sp_name)
    Handler.state = state

    def _flush_current_state():
        st = Handler.state
        if st is not None:
            try:
                st.flush()
            except Exception:
                pass

    atexit.register(_flush_current_state)
    atexit.register(stop_precompute_on_exit)

    def _handle_term(signum, frame):
        raise SystemExit(0)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _handle_term)
        except Exception:
            pass

    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            sys.exit('端口 %d 已被占用：可能已有一个 labeltool 在运行。\n'
                     '可关闭已有进程，或使用 --port 指定其他端口，例如：\n'
                     '  python web_app.py --port 8001' % args.port)
        raise
    print('标注工具已启动: http://127.0.0.1:%d' % args.port)
    print('标注: %s' % ann)
    print('图像: %s' % images)
    print('保存: %s' % state.out_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
