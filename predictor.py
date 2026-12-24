#!/usr/bin/env python3
"""labeltool 按需推理：给当前图片返回 SCRFD 预测框（10g 含 5 个关键点）。

模型默认使用 10g 训练最佳权重
scrfd_pytorch/log/10g/2026-12-23_192128/ckpt/epoch_077.pth（use_kps=True）。
有 CUDA 时优先在 GPU 上推理（可用环境变量 LABELTOOL_DEVICE=cpu 强制 CPU），
首次请求时加载模型，之后复用；支持多张图一次 batch 推理、内存 LRU 缓存，
以及磁盘 SQLite 预测缓存（precompute_predictions.py 可预先推理全部图像）。
"""
import hashlib
import json
import os
import sqlite3
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
try:
    torch.set_num_threads(8)
except Exception:
    pass

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import config as SF_CONFIG  # noqa: E402

_MEAN_RGB = np.asarray(SF_CONFIG.MEAN, dtype=np.float32)
_STD_RGB = np.asarray(SF_CONFIG.STD, dtype=np.float32)

DEFAULT_WEIGHTS = (
    HERE.parent / 'scrfd_pytorch/log/10g/2026-12-23_192128/ckpt/epoch_077.pth')
DEFAULT_ARCH = '10g'
DEFAULT_SCORE_THR = 0.5          # 前端「显示预测」默认阈值
INCOMPLETE_SCORE_THR = 0.5        # 判定「标注不全」使用的置信度阈值
INCOMPLETE_IOU_THR = 0.5          # 判定「标注不全」使用的 IoU 阈值（与所有 GT IoU < 该值）
LOW_SCORE_THR = 0.3               # 保存后重算 wrong/incomplete 用的最低阈值

DB_PATH = HERE / 'cache' / 'predictions.sqlite'

_LOCK = threading.Lock()
_MODEL = None
_MODEL_ARCH = DEFAULT_ARCH
_MODEL_WEIGHTS = DEFAULT_WEIGHTS
_MODEL_DEVICE = None
_FORCE_CPU = False

# 预测结果 LRU 缓存：前端显示用 0.5 阈值时也按 0.3 推理并缓存，
# 保存标注（save_ann 用 0.3 阈值重算 flags）和预取切换直接复用。
_PRED_CACHE = OrderedDict()
_PRED_CACHE_MAX = 8


def configure(weights=None, arch=None):
    global _MODEL_ARCH, _MODEL_WEIGHTS, _MODEL, _MODEL_DEVICE, _FORCE_CPU
    if weights:
        _MODEL_WEIGHTS = Path(weights)
    if arch:
        _MODEL_ARCH = arch
    _MODEL = None
    _MODEL_DEVICE = None
    _FORCE_CPU = False
    _PRED_CACHE.clear()


def get_config():
    """返回当前预测模型配置，供全量推理子进程使用同一权重/模型规模。"""
    return dict(weights=str(Path(_MODEL_WEIGHTS).resolve()),
                arch=_MODEL_ARCH)


def _model_id():
    return '%s|%s' % (str(Path(_MODEL_WEIGHTS).resolve()), _MODEL_ARCH)


def _target_device():
    if _FORCE_CPU:
        return torch.device('cpu')
    pref = os.environ.get('LABELTOOL_DEVICE', '').strip()
    if pref:
        try:
            return torch.device(pref)
        except Exception:
            pass
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _fallback_cpu():
    global _MODEL, _MODEL_DEVICE, _FORCE_CPU
    _FORCE_CPU = True
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    if (_MODEL is not None and _MODEL_DEVICE is not None
            and _MODEL_DEVICE.type == 'cuda'):
        _MODEL = _MODEL.cpu().eval()
    _MODEL_DEVICE = torch.device('cpu')


def _get_model():
    global _MODEL, _MODEL_DEVICE
    if _MODEL is not None:
        return _MODEL
    from model.checkpoint import load_weights
    from model.detector import SCRFD
    if not Path(_MODEL_WEIGHTS).is_file():
        raise FileNotFoundError('预测模型不存在: %s' % _MODEL_WEIGHTS)
    model = SCRFD(arch=_MODEL_ARCH)
    missing, unexpected = load_weights(model, _MODEL_WEIGHTS, verbose=False)
    if missing or unexpected:
        raise RuntimeError('预测模型权重不匹配: missing=%d unexpected=%d'
                           % (len(missing), len(unexpected)))
    target = _target_device()
    if target.type == 'cuda':
        try:
            model = model.to(target).eval()
        except Exception:
            _fallback_cpu()
            target = torch.device('cpu')
            model = model.cpu().eval()
    else:
        model = model.to(target).eval()
    _MODEL = model
    _MODEL_DEVICE = target
    return _MODEL


def _preprocess(path, size=640):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw = int(w * scale + 0.5)
    nh = int(h * scale + 0.5)
    resized = cv2.resize(img, (nw, nh))
    x = resized[:, :, ::-1].astype(np.float32)
    x = (x - _MEAN_RGB) / _STD_RGB
    canvas = np.zeros((size, size, 3), np.float32)
    canvas[:nh, :nw] = x
    t = torch.from_numpy(
        np.ascontiguousarray(canvas.transpose(2, 0, 1)))
    return t, nw / w, nh / h, nw, nh


def _cache_key(path):
    try:
        st = os.stat(path)
        return (str(Path(path).resolve()), st.st_mtime_ns, st.st_size,
                str(_MODEL_WEIGHTS), _MODEL_ARCH)
    except OSError:
        return (str(path), str(_MODEL_WEIGHTS), _MODEL_ARCH)


def _disk_key(path):
    try:
        st = os.stat(path)
        raw = '%s|%d|%d|%s' % (
            str(Path(path).resolve()), st.st_mtime_ns, st.st_size,
            _model_id())
        return hashlib.sha1(raw.encode('utf-8')).hexdigest()
    except OSError:
        return None


def _chunks(seq, n=400):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _db_connect(create=True):
    if create:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    elif not DB_PATH.is_file():
        return None
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.execute('PRAGMA busy_timeout=30000')
    if create:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA synchronous=NORMAL')
        conn.execute(
            'CREATE TABLE IF NOT EXISTS predictions ('
            'key TEXT PRIMARY KEY, base_thr REAL NOT NULL, '
            'objects TEXT NOT NULL, path TEXT)')
        cols = [r[1] for r in conn.execute('PRAGMA table_info(predictions)')]
        if 'path' not in cols:
            conn.execute('ALTER TABLE predictions ADD COLUMN path TEXT')
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_predictions_path '
            'ON predictions(path)')
        conn.execute(
            'CREATE TABLE IF NOT EXISTS pred_gt_metrics ('
            'key TEXT PRIMARY KEY, name TEXT, ann TEXT, gt_sig TEXT, '
            'iou REAL, coord_px REAL, size_px REAL)')
        mcols = [r[1] for r in conn.execute(
            'PRAGMA table_info(pred_gt_metrics)')]
        if 'ann' not in mcols:
            conn.execute('ALTER TABLE pred_gt_metrics ADD COLUMN ann TEXT')
            mcols.append('ann')
        if 'gt_sig' not in mcols:
            conn.execute('ALTER TABLE pred_gt_metrics ADD COLUMN gt_sig TEXT')
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_metrics_name '
            'ON pred_gt_metrics(name)')
        conn.execute(
            'CREATE INDEX IF NOT EXISTS idx_metrics_ann '
            'ON pred_gt_metrics(ann)')
        conn.commit()
    return conn


def _disk_load(paths):
    """从磁盘缓存加载，返回 {index: (base_thr, raw_objects)}。"""
    keys = [_disk_key(p) for p in paths]
    pairs = [(i, k) for i, k in enumerate(keys) if k]
    if not pairs:
        return {}
    try:
        conn = _db_connect(create=False)
        if conn is None:
            return {}
    except Exception:
        return {}
    found = {}
    try:
        uniq = list({k for _, k in pairs})
        for part in _chunks(uniq):
            q = ('SELECT key, base_thr, objects FROM predictions '
                 'WHERE key IN (%s)' % ','.join('?' * len(part)))
            for key, base_thr, txt in conn.execute(q, part):
                try:
                    objs = json.loads(txt)
                except Exception:
                    continue
                if isinstance(objs, list):
                    found[key] = (float(base_thr), objs)
    except Exception:
        return {}
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return {i: found[k] for i, k in pairs if k in found}


def _disk_save(entries):
    """写入磁盘缓存，entries: [(path, base_thr, raw_objects), ...]。"""
    rows = []
    for path, base_thr, objs in entries:
        key = _disk_key(path)
        if not key:
            continue
        try:
            txt = json.dumps(objs, ensure_ascii=False,
                             separators=(',', ':'))
        except Exception:
            continue
        rows.append((key, float(base_thr), txt,
                     str(Path(path).resolve())))
    if not rows:
        return
    try:
        conn = _db_connect(create=True)
    except Exception:
        return
    try:
        conn.executemany(
            'INSERT OR REPLACE INTO predictions('
            'key, base_thr, objects, path) VALUES(?, ?, ?, ?)', rows)
        conn.commit()
    except Exception:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def disk_key(path):
    return _disk_key(path)


def disk_load_predictions(paths):
    """读取一批图片的磁盘预测缓存，返回 {index: raw_objects}。

    仅查询缓存，不触发推理，供自动验证标记（标注不全/错误标注）使用。
    """
    paths = [Path(p) for p in paths]
    if not paths:
        return {}
    res = _disk_load(paths)
    return {i: v[1] for i, v in res.items() if v and v[1] is not None}


def disk_save_metrics(rows):
    """写入预测-GT 对比指标。

    rows: [(key, name, ann_path, gt_sig, iou, coord_px, size_px), ...]，
    指标可为 None。
    """
    if not rows:
        return
    try:
        conn = _db_connect(create=True)
    except Exception:
        return
    try:
        conn.executemany(
            'INSERT OR REPLACE INTO pred_gt_metrics('
            'key, name, ann, gt_sig, iou, coord_px, size_px) '
            'VALUES(?, ?, ?, ?, ?, ?, ?)', rows)
        conn.commit()
    except Exception:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def disk_delete_metric(name, ann_path):
    """删除某张图的预测-GT 指标缓存（GT 修改后需要重算）。"""
    try:
        conn = _db_connect(create=True)
    except Exception:
        return
    try:
        conn.execute(
            'DELETE FROM pred_gt_metrics WHERE name = ? AND ann = ?',
            (name, str(Path(ann_path).resolve())))
        conn.commit()
    except Exception:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def disk_prediction_index():
    """返回 {key: 图片绝对路径}（只含已缓存预测）。"""
    try:
        conn = _db_connect(create=False)
        if conn is None:
            return {}
    except Exception:
        return {}
    out = {}
    try:
        for key, path in conn.execute(
                'SELECT key, path FROM predictions WHERE path IS NOT NULL'):
            out[key] = path
    except Exception:
        out = {}
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return out


def disk_metric_sigs(ann_path):
    """返回该数据集已缓存指标对应的 GT 签名 {key: gt_sig}。"""
    try:
        conn = _db_connect(create=False)
        if conn is None:
            return {}
    except Exception:
        return {}
    out = {}
    try:
        for key, sig in conn.execute(
                'SELECT key, gt_sig FROM pred_gt_metrics WHERE ann = ?',
                (str(Path(ann_path).resolve()),)):
            out[key] = sig or ''
    except Exception:
        out = {}
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return out


def disk_load_prediction_objects(keys):
    """按 prediction key 批量读取原始预测对象，返回 {key: objects}。"""
    keys = list(keys)
    if not keys:
        return {}
    try:
        conn = _db_connect(create=False)
        if conn is None:
            return {}
    except Exception:
        return {}
    out = {}
    try:
        for part in _chunks(keys):
            q = ('SELECT key, objects FROM predictions WHERE key IN (%s)'
                 % ','.join('?' * len(part)))
            for key, txt in conn.execute(q, part):
                try:
                    objs = json.loads(txt)
                except Exception:
                    continue
                if isinstance(objs, list):
                    out[key] = objs
    except Exception:
        out = {}
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return out


def disk_unmeasured_predictions():
    """返回还没有计算预测-GT指标的缓存预测 [(key, path, raw_objects), ...]。"""
    try:
        conn = _db_connect(create=False)
        if conn is None:
            return []
    except Exception:
        return []
    out = []
    try:
        rows = conn.execute(
            'SELECT p.key, p.path, p.objects FROM predictions p '
            'LEFT JOIN pred_gt_metrics m ON m.key = p.key '
            'WHERE p.path IS NOT NULL AND m.key IS NULL').fetchall()
        for key, path, txt in rows:
            try:
                objs = json.loads(txt)
            except Exception:
                continue
            if isinstance(objs, list):
                out.append((key, path, objs))
    except Exception:
        out = []
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return out


def disk_get_metrics(names=None, ann_path=None):
    """读取指标缓存，返回 {name: [iou, coord_px, size_px]}（仅有效指标）。"""
    try:
        conn = _db_connect(create=False)
        if conn is None:
            return {}
    except Exception:
        return {}
    name_set = set(names) if names is not None else None
    out = {}
    try:
        if ann_path is not None:
            rows = conn.execute(
                'SELECT name, iou, coord_px, size_px FROM pred_gt_metrics '
                'WHERE iou IS NOT NULL AND ann = ?',
                (str(Path(ann_path).resolve()),))
        else:
            rows = conn.execute(
                'SELECT name, iou, coord_px, size_px FROM pred_gt_metrics '
                'WHERE iou IS NOT NULL')
        for name, iou, coord, size in rows:
            if name_set is not None and name not in name_set:
                continue
            out[name] = [iou, coord, size]
    except Exception:
        out = {}
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return out


# 全量推理复用的缓存阈值：base_thr <= 该值即视为已有结果，跳过重算
PRECOMPUTE_CACHE_THR = 0.8


def cached_mask(paths, score_thr=None):
    """返回与 paths 等长的 bool 列表：磁盘是否已有足够低阈值的结果。"""
    if score_thr is None:
        score_thr = LOW_SCORE_THR
    keys = [_disk_key(p) for p in paths]
    uniq = list({k for k in keys if k})
    if not uniq:
        return [False] * len(paths)
    try:
        conn = _db_connect(create=False)
        if conn is None:
            return [False] * len(paths)
    except Exception:
        return [False] * len(paths)
    present = set()
    try:
        for part in _chunks(uniq):
            q = ('SELECT key FROM predictions WHERE base_thr <= ? '
                 'AND key IN (%s)' % ','.join('?' * len(part)))
            for row in conn.execute(q, [float(score_thr)] + part):
                present.add(row[0])
    except Exception:
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return [bool(k and k in present) for k in keys]


def _filter_raw(objs, score_thr):
    """按原始分数过滤并去掉内部字段（阈值比较与 fast_get_bboxes 一致：>）。"""
    out = []
    for o in objs:
        if o['_raw_score'] > score_thr:
            d = dict(o)
            d.pop('_raw_score', None)
            out.append(d)
    return out


def _objects_from_dets(dets, kps, ws, hs, has_kps):
    dets = dets.cpu().numpy()
    if has_kps:
        kps = kps.cpu().numpy().reshape(-1, 5, 2)
    else:
        kps = None
    if len(dets):
        dets[:, [0, 2]] /= ws
        dets[:, [1, 3]] /= hs
        if has_kps:
            kps[:, :, 0] /= ws
            kps[:, :, 1] /= hs
    out = []
    for i in range(len(dets)):
        points = []
        if has_kps:
            points = [[round(float(kps[i, j, 0]), 2),
                       round(float(kps[i, j, 1]), 2)]
                      for j in range(5)]
        out.append(dict(
            bbox=[round(float(dets[i, 0]), 2),
                  round(float(dets[i, 1]), 2),
                  round(float(dets[i, 2]), 2),
                  round(float(dets[i, 3]), 2)],
            score=round(float(dets[i, 4]), 4),
            points=points,
            _raw_score=float(dets[i, 4]),
        ))
    return out


def _infer_objects_batch(paths, score_thr):
    """对多张图做一次 batch 推理（GPU 优先），返回带 _raw_score 的列表。"""
    model = _get_model()
    has_kps = bool(getattr(model.bbox_head, 'use_kps', True))
    if len(paths) >= 4:
        with ThreadPoolExecutor(max_workers=min(4, len(paths))) as ex:
            pre = list(ex.map(_preprocess, paths))
    else:
        pre = [_preprocess(p) for p in paths]
    tensors = [x[0] for x in pre]
    metas = [(x[1], x[2], x[3], x[4]) for x in pre]
    batch = torch.stack(tensors, dim=0)
    img_sizes = [(m[2], m[3]) for m in metas]
    device = _MODEL_DEVICE or torch.device('cpu')

    def _run(dev, mdl):
        with torch.inference_mode():
            from scrfd_eval import fast_get_bboxes
            outs = fast_get_bboxes(mdl, batch.to(dev), score_thr=score_thr,
                                   nms_iou_thr=0.45, img_size=img_sizes)
        return outs

    try:
        outs = _run(device, model)
    except RuntimeError as exc:
        if device.type == 'cuda' and 'out of memory' in str(exc).lower():
            _fallback_cpu()
            model = _MODEL
            outs = _run(_MODEL_DEVICE, model)
        else:
            raise
    res = []
    for (ws, hs, nw, nh), (dets, kps) in zip(metas, outs):
        res.append(_objects_from_dets(dets, kps, ws, hs, has_kps))
    return res


def predict_batch(paths, score_thr=DEFAULT_SCORE_THR, write_disk=True,
                  force=False):
    """批量预测，返回与 paths 顺序一致的 list[list[dict]]。

    命中顺序：内存 LRU -> 磁盘 SQLite 缓存 -> GPU batch 推理（结果写回缓存）。
    force=True 时忽略缓存强制重新推理并覆盖缓存。
    """
    score_thr = float(score_thr)
    paths = [Path(p) for p in paths]
    if not paths:
        return []
    with _LOCK:
        results = [None] * len(paths)
        keys = [_cache_key(p) for p in paths]
        miss_paths = []
        miss_idx = []
        if force:
            miss_paths = list(paths)
            miss_idx = list(range(len(paths)))
        else:
            for i, (p, k) in enumerate(zip(paths, keys)):
                ent = _PRED_CACHE.get(k)
                if ent is not None and ent['base_thr'] <= score_thr + 1e-9:
                    _PRED_CACHE.move_to_end(k)
                    results[i] = _filter_raw(ent['objects'], score_thr)
                else:
                    miss_paths.append(p)
                    miss_idx.append(i)
            if not miss_paths:
                return results

        base_thr = min(score_thr, LOW_SCORE_THR)
        disk = {} if force else _disk_load(miss_paths)
        remaining_paths = []
        remaining_idx = []
        for j, p in enumerate(miss_paths):
            ent = disk.get(j)
            if ent is not None and ent[0] <= score_thr + 1e-9:
                d_thr, objs = ent
                idx = miss_idx[j]
                k = keys[idx]
                _PRED_CACHE[k] = dict(base_thr=d_thr, objects=objs)
                _PRED_CACHE.move_to_end(k)
                results[idx] = _filter_raw(objs, score_thr)
            else:
                remaining_paths.append(p)
                remaining_idx.append(miss_idx[j])
        while len(_PRED_CACHE) > _PRED_CACHE_MAX:
            _PRED_CACHE.popitem(last=False)

        if remaining_paths:
            raw_list = _infer_objects_batch(remaining_paths, base_thr)
            if write_disk:
                _disk_save([(p, base_thr, objs)
                            for p, objs in zip(remaining_paths, raw_list)])
            for idx, objs in zip(remaining_idx, raw_list):
                k = keys[idx]
                _PRED_CACHE[k] = dict(base_thr=base_thr, objects=objs)
                _PRED_CACHE.move_to_end(k)
                results[idx] = _filter_raw(objs, score_thr)
            while len(_PRED_CACHE) > _PRED_CACHE_MAX:
                _PRED_CACHE.popitem(last=False)
        return results


def predict_image(path, score_thr=DEFAULT_SCORE_THR):
    """返回 [{'bbox':[x1,y1,x2,y2], 'score': float, 'points': [[x,y]*5]}, ...]。

    前端显示（0.5）与保存后重算 flags（0.3）复用同一份预测缓存。
    """
    return predict_batch([path], score_thr=score_thr)[0]


def device_name():
    """返回当前推理设备名（调试/验证用）。"""
    with _LOCK:
        _get_model()
        return str(_MODEL_DEVICE)
