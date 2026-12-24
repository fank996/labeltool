#!/usr/bin/env python3
"""预先用 SCRFD 推理 labeltool 数据集的所有图像并写入磁盘预测缓存。

缓存位置: labeltool/cache/predictions.sqlite
缓存后 labeltool 打开/切换图像时直接读取缓存，不再现场推理，切换无卡顿。
支持中断后重跑续传：已缓存的图片会自动跳过。

用法:
    python precompute_predictions.py --dataset CelebA --split train
    python precompute_predictions.py --dataset CelebA --split train --batch-size 16
    python precompute_predictions.py --all
    python precompute_predictions.py --ann xxx.json --images imgs/
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def load_image_items(ann_path, images_dir):
    """读取 COCO 的 images，返回 ([(name, path)], missing_names)。"""
    data = json.load(open(ann_path, encoding='utf-8'))
    root = Path(images_dir).resolve()
    items = []
    missing = []
    index = None
    for im in data.get('images', []):
        name = im.get('file_name')
        if not name:
            continue
        cand = root / name
        hit = None
        try:
            if cand.is_file():
                hit = cand.resolve()
        except OSError:
            pass
        if hit is None:
            cand2 = root / os.path.basename(name)
            try:
                if cand2.is_file():
                    hit = cand2.resolve()
            except OSError:
                pass
        if hit is None:
            if index is None:
                index = {}
                for dp, _, files in os.walk(root):
                    for fn in files:
                        if fn.lower().endswith(IMAGE_EXTS):
                            index.setdefault(fn, os.path.join(dp, fn))
            h = index.get(os.path.basename(name))
            if h:
                hit = Path(h).resolve()
        if hit is None:
            missing.append(name)
        else:
            items.append((name, hit))
    return items, missing


def load_gt_boxes(ann_path):
    """返回 {file_name: [[x1,y1,x2,y2], ...]}。"""
    data = json.load(open(ann_path, encoding='utf-8'))
    id_to_name = {im['id']: im.get('file_name')
                  for im in data.get('images', [])}
    out = {}
    for a in data.get('annotations', []):
        name = id_to_name.get(a.get('image_id'))
        if not name:
            continue
        try:
            x, y, w, h = [float(v) for v in a['bbox']]
        except Exception:
            continue
        out.setdefault(name, []).append([x, y, x + w, y + h])
    return out


def process_split(predictor, task, args):
    tag = task['tag']
    ann = task['ann']
    images = task['images']
    if not Path(ann).is_file() or not Path(images).is_dir():
        print('[%s] 跳过：标注或图像目录不存在' % tag, flush=True)
        return
    items, missing = load_image_items(ann, images)
    if args.limit and args.limit > 0:
        items = items[:args.limit]
    gt_by_name = load_gt_boxes(ann)
    name_by_path = {str(p): name for name, p in items}
    ann_resolved = str(Path(ann).resolve())
    paths = [p for _, p in items]
    if not paths:
        print('[%s] 没有图像可处理 (missing=%d)' % (tag, len(missing)),
              flush=True)
        return
    if args.force:
        cached = [False] * len(paths)
    else:
        # 复用 base_thr <= PRECOMPUTE_CACHE_THR 的已有结果，只重算低阈值缺失的图
        cached = predictor.cached_mask(
            paths, score_thr=predictor.PRECOMPUTE_CACHE_THR)
    todo = [p for p, c in zip(paths, cached) if not c]
    total_done = sum(1 for c in cached if c)
    print('[%s] total=%d missing=%d cached=%d todo=%d'
          % (tag, len(paths), len(missing), total_done, len(todo)),
          flush=True)

    errors = []
    bs = max(1, args.batch_size)
    t_start = time.time()
    last_log = t_start
    processed = 0
    for start in range(0, len(todo), bs):
        batch = todo[start:start + bs]
        if not args.force:
            # 跳过运行期间被 labeltool 服务端写入缓存的图片
            mask = predictor.cached_mask(
                batch, score_thr=predictor.PRECOMPUTE_CACHE_THR)
            batch = [p for p, ok in zip(batch, mask) if not ok]
        if batch:
            objs_list = None
            try:
                objs_list = predictor.predict_batch(
                    batch, score_thr=predictor.LOW_SCORE_THR,
                    write_disk=True, force=args.force)
            except Exception:
                objs_list = []
                for p in batch:
                    try:
                        res = predictor.predict_batch(
                            [p], score_thr=predictor.LOW_SCORE_THR,
                            write_disk=True, force=args.force)
                        objs_list.append(res[0])
                    except Exception as exc:
                        objs_list.append(None)
                        errors.append((str(p), str(exc)))
            if not args.no_metrics and objs_list:
                try:
                    from web_app import _bbox_diff_metrics, _gt_signature
                    metric_rows = []
                    for p, objs in zip(batch, objs_list):
                        if objs is None:
                            continue
                        name = name_by_path.get(str(p))
                        key = predictor.disk_key(p)
                        if name is None or key is None:
                            continue
                        gts = gt_by_name.get(name) or []
                        sig = _gt_signature(gts)
                        pred_boxes = [o['bbox'] for o in objs
                                      if o.get('score', 0.0) >
                                      predictor.DEFAULT_SCORE_THR]
                        m = _bbox_diff_metrics(gts, pred_boxes)
                        if m is None:
                            metric_rows.append((key, name, ann_resolved, sig,
                                                None, None, None))
                        else:
                            metric_rows.append((key, name, ann_resolved, sig,
                                                m[0], m[1], m[2]))
                    predictor.disk_save_metrics(metric_rows)
                except Exception:
                    pass
        processed += len(batch)
        actual_done = min(start + bs, len(todo))
        now = time.time()
        if (now - last_log >= args.log_every or
                actual_done >= len(todo)):
            elapsed = max(now - t_start, 1e-6)
            rate = processed / elapsed
            remain = len(todo) - actual_done
            eta = remain / rate if rate > 0 else 0.0
            print('[%s] %d/%d (%.1f%%) %.1f img/s ETA %.1f min'
                  % (tag, actual_done, len(todo),
                     100.0 * actual_done / max(1, len(todo)),
                     rate, eta / 60.0), flush=True)
            last_log = now
    if errors:
        print('[%s] 失败 %d 张，示例: %s'
              % (tag, len(errors), errors[:3]), flush=True)
        try:
            err_path = HERE / 'logs' / (
                'precompute_errors_%s.txt' % tag.replace('/', '_'))
            err_path.parent.mkdir(parents=True, exist_ok=True)
            with open(err_path, 'a', encoding='utf-8') as f:
                for p, e in errors:
                    f.write('%s\t%s\n' % (p, e))
        except Exception:
            pass
    print('[%s] 完成，用时 %.1f 秒' % (tag, time.time() - t_start),
          flush=True)


def build_tasks(args):
    import web_app
    if args.ann and args.images:
        tag = args.dataset or 'manual'
        if args.dataset:
            tag += '_' + (args.split or '')
        return [dict(tag=tag.strip('_'), ann=args.ann, images=args.images)]
    splits = []
    if args.dataset:
        for ds in web_app.discover_datasets():
            if ds['name'] != args.dataset:
                continue
            for sp in ds['splits']:
                if args.split and sp['split'] != args.split:
                    continue
                splits.append(sp)
    elif args.all:
        for ds in web_app.discover_datasets():
            splits.extend(ds['splits'])
    if not splits:
        raise SystemExit('请指定 --dataset/--split、--all 或 --ann/--images')
    return [dict(tag='%s_%s' % (sp['dataset'], sp['split']),
                 ann=sp['ann'], images=sp['images']) for sp in splits]


def main():
    parser = argparse.ArgumentParser('预推理 labeltool 所有图像并缓存')
    parser.add_argument('--dataset', default=None, help='数据集名，如 CelebA')
    parser.add_argument('--split', default=None, help='划分: train/val/test')
    parser.add_argument('--all', action='store_true', help='处理所有数据集划分')
    parser.add_argument('--ann', default=None, help='COCO JSON 路径')
    parser.add_argument('--images', default=None, help='图像目录')
    parser.add_argument('--weights', default=None, help='模型权重（默认 10g）')
    parser.add_argument('--arch', default=None, help='模型规模（默认 10g）')
    parser.add_argument('--device', default=None,
                        help='推理设备（默认自动 cuda，可设 cpu）')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0, help='仅处理前 N 张（测试）')
    parser.add_argument('--force', action='store_true',
                        help='忽略已有缓存重新推理')
    parser.add_argument('--log-every', type=float, default=10.0,
                        help='进度打印间隔秒数')
    parser.add_argument('--no-metrics', action='store_true',
                        help='不计算预测-GT 差异指标')
    args = parser.parse_args()

    if args.device:
        os.environ['LABELTOOL_DEVICE'] = args.device
    import predictor
    if args.weights or args.arch:
        predictor.configure(weights=args.weights, arch=args.arch)
    tasks = build_tasks(args)
    print('device:', predictor.device_name(), flush=True)
    print('disk cache:', predictor.DB_PATH, flush=True)
    print('tasks:', [t['tag'] for t in tasks], flush=True)
    for task in tasks:
        process_split(predictor, task, args)


if __name__ == '__main__':
    main()
