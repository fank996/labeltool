#!/usr/bin/env python3
"""为四个数据集的全部 train/test/val COCO 标注预计算属性筛选缓存。

用法:
    python precompute_flags.py
    python precompute_flags.py --force   # 重新计算已有缓存
"""
import argparse
import time
from pathlib import Path

import cv2

cv2.setNumThreads(1)

from face_flags import (CACHE_DIR, cache_path, compute_all_flags,
                        load_or_compute_flags)
from web_app import discover_datasets


def main():
    parser = argparse.ArgumentParser('预计算标注属性筛选缓存')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for ds in discover_datasets():
        for sp in ds['splits']:
            ann = Path(sp['ann'])
            cp = cache_path(ann)
            if cp.is_file() and not args.force:
                print('已有缓存，跳过:', ds['name'], sp['split'], cp.name)
                continue
            t0 = time.time()
            import json
            data = json.load(open(ann, encoding='utf-8'))
            flags = compute_all_flags(data, sp['images'], workers=args.workers)
            # 保留之前由 precompute_incomplete.py 写入的“标注不全”标记
            if cp.is_file():
                try:
                    old = json.load(open(cp, encoding='utf-8'))
                    old_images = old.get('images', {})
                    for iid, fl in flags.items():
                        old_entry = old_images.get(str(iid), {})
                        old_fl = old_entry.get('flags', {})
                        if 'incomplete' in old_fl:
                            fl['flags']['incomplete'] = bool(old_fl['incomplete'])
                        if 'wrong' in old_fl:
                            fl['flags']['wrong'] = bool(old_fl['wrong'])
                        old_anns = old_entry.get('anns', {})
                        new_anns = fl.setdefault('anns', {})
                        for aid, old_af in old_anns.items():
                            if isinstance(old_af, dict) and 'wrong' in old_af:
                                new_anns.setdefault(aid, {})['wrong'] = bool(
                                    old_af['wrong'])
                except Exception:
                    pass
            tmp = cp.with_suffix('.tmp')
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump({'version': 1,
                           'ann_path': str(ann.resolve()),
                           'images': flags}, f, ensure_ascii=False,
                          separators=(',', ':'))
            tmp.replace(cp)
            n_img = len(flags)
            counts = {k: 0 for k in ('oob', 'large_angle', 'strong_light',
                                     'strong_backlight', 'incomplete', 'wrong')}
            for v in flags.values():
                for k in counts:
                    if v['flags'].get(k):
                        counts[k] += 1
            print('%-24s %-5s images=%d  越界=%d 大角度=%d 强光=%d 强背光=%d 不全=%d 错标=%d  %.1fs -> %s'
                  % (ds['name'], sp['split'], n_img, counts['oob'],
                     counts['large_angle'], counts['strong_light'],
                     counts['strong_backlight'], counts['incomplete'],
                     counts['wrong'], time.time() - t0, cp.name))


if __name__ == '__main__':
    main()
