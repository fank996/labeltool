#!/usr/bin/env python3
"""COCO 人脸标注工具（tkinter + Pillow）。

功能:
    - 读取 COCO JSON（images / annotations / categories）
    - 显示人脸框和 5 个关键点
    - 拖动框整体移动、拖动关键点修改
    - 画新框新增标注、删除标注
    - 保存回 COCO JSON（自动备份 .bak）

默认以 COCO-WholeBody face5 val 为例。

用法:
    python label_tool.py
    python label_tool.py \
        --ann  /path/to/coco_wholebody_train_v1.0_face5.json \
        --images /path/to/train2017 \
        --out  /path/to/saved.json

快捷键:
    A / ←   上一张
    D / →   下一张
    N       新增标注（拖拽画框）
    S       保存
    Delete  删除选中的标注
"""
import argparse
import json
import shutil
import sys
import tkinter as tk
from collections import defaultdict
from pathlib import Path
from tkinter import messagebox
from tkinter import ttk

from PIL import Image, ImageTk

DEFAULT_ANN = ('/run/media/pc/02EBFEA4C626C037/01datas/01datas/COCO-WholeBody/1/'
               'annotations/face5/coco_wholebody_val_v1.0_face5.json')
DEFAULT_IMAGES = ('/run/media/pc/02EBFEA4C626C037/01datas/01datas/COCO-WholeBody/1/'
                  'val2017')

KP_COLORS = ['#ff3b30', '#ff9500', '#ffd60a', '#0a84ff', '#ff2d95']
SEL_COLOR = '#ffd60a'
BOX_COLOR = '#34c759'
HIT_RADIUS = 8
MIN_BOX = 5


class LabelTool(tk.Tk):
    def __init__(self, ann_path, images_dir, out_path):
        super().__init__()
        self.title('COCO 标注工具')
        self.geometry('1400x900')

        self.ann_path = Path(ann_path)
        self.out_path = Path(out_path) if out_path else self.ann_path
        self.images_dir = Path(images_dir)
        self.data = json.load(open(self.ann_path, encoding='utf-8'))

        self.images = self.data['images']
        self.anns_by_img = defaultdict(list)
        for a in self.data['annotations']:
            self.anns_by_img[a['image_id']].append(a)
        cats = self.data.get('categories') or [{'id': 1}]
        self.cat_id = cats[0]['id']
        self.next_ann_id = (max((a['id'] for a in self.data['annotations']),
                                default=0) + 1)

        self.img_index = 0
        self.pil_img = None
        self.img_w = self.img_h = 0
        self.scale = 1.0
        self.ox = self.oy = 0.0
        self.sel_ann = None
        self.sel_kp = None
        self.drag = None
        self.add_mode = False
        self.photo = None

        self._build_ui()
        self.show_image(0)

    # ------------------------------------------------------------ UI
    def _build_ui(self):
        self.canvas = tk.Canvas(self, bg='#1e1e1e', highlightthickness=0)
        self.canvas.pack(side='left', fill='both', expand=True)

        side = tk.Frame(self, width=300)
        side.pack(side='right', fill='y')
        side.pack_propagate(False)

        tk.Label(side, text='图片', anchor='w').pack(fill='x', padx=6, pady=(6, 2))
        img_frame = tk.Frame(side)
        img_frame.pack(fill='both', expand=True, padx=6)
        self.img_list = tk.Listbox(img_frame, exportselection=False)
        img_scroll = ttk.Scrollbar(img_frame, orient='vertical',
                                   command=self.img_list.yview)
        self.img_list.configure(yscrollcommand=img_scroll.set)
        self.img_list.pack(side='left', fill='both', expand=True)
        img_scroll.pack(side='right', fill='y')
        self.img_list.bind('<<ListboxSelect>>', self.on_img_select)

        tk.Label(side, text='标注', anchor='w').pack(fill='x', padx=6, pady=(8, 2))
        ann_frame = tk.Frame(side)
        ann_frame.pack(fill='x', padx=6)
        self.ann_list = tk.Listbox(ann_frame, height=8, exportselection=False)
        ann_scroll = ttk.Scrollbar(ann_frame, orient='vertical',
                                   command=self.ann_list.yview)
        self.ann_list.configure(yscrollcommand=ann_scroll.set)
        self.ann_list.pack(side='left', fill='x', expand=True)
        ann_scroll.pack(side='right', fill='y')
        self.ann_list.bind('<<ListboxSelect>>', self.on_ann_select)

        btns = tk.Frame(side)
        btns.pack(fill='x', padx=6, pady=8)
        tk.Button(btns, text='◀ 上一张 (A)', command=self.prev_image).pack(
            side='left', expand=True, fill='x')
        tk.Button(btns, text='下一张 (D) ▶', command=self.next_image).pack(
            side='left', expand=True, fill='x')

        btns2 = tk.Frame(side)
        btns2.pack(fill='x', padx=6)
        self.add_btn = tk.Button(btns2, text='新增标注 (N)',
                                 command=self.toggle_add)
        self.add_btn.pack(side='left', expand=True, fill='x')
        tk.Button(btns2, text='删除 (Del)',
                  command=self.delete_selected).pack(side='left',
                                                     expand=True, fill='x')

        tk.Button(side, text='保存 (S)', command=self.save).pack(
            fill='x', padx=6, pady=8)

        self.status = tk.StringVar(value='')
        tk.Label(side, textvariable=self.status, anchor='w',
                 justify='left', fg='#555').pack(fill='x', padx=6)

        tk.Label(side, anchor='w', justify='left', fg='#777',
                 text=('提示:\n'
                       '· 点击框选中，拖动框移动\n'
                       '· 拖动彩色圆点修改关键点\n'
                       '· N 进入画框模式后拖拽\n'
                       '· S 保存（自动生成 .bak 备份）')).pack(
            side='bottom', fill='x', padx=6, pady=8)

        self.canvas.bind('<ButtonPress-1>', self.on_press)
        self.canvas.bind('<B1-Motion>', self.on_motion)
        self.canvas.bind('<ButtonRelease-1>', self.on_release)
        self.canvas.bind('<Configure>', lambda e: self.after(30, self.render_image))
        self.bind_all('<Key>', self.on_key)

    # ------------------------------------------------------------ 数据
    def current_anns(self):
        return self.anns_by_img[self.images[self.img_index]['id']]

    def show_image(self, idx):
        if not self.images:
            return
        self.img_index = idx % len(self.images)
        im = self.images[self.img_index]
        path = self.images_dir / im['file_name']
        try:
            self.pil_img = Image.open(path).convert('RGB')
        except Exception as exc:
            messagebox.showerror('打开失败', '%s\n%s' % (path, exc))
            self.pil_img = None
            return
        self.img_w, self.img_h = im['width'], im['height']
        if self.pil_img.size != (self.img_w, self.img_h):
            self.pil_img = self.pil_img.resize((self.img_w, self.img_h))

        self.sel_ann = None
        self.sel_kp = None
        self.drag = None
        self.add_mode = False
        self.add_btn.configure(relief='raised')
        self.render_image()
        self.refresh_ann_list()

        self.img_list.selection_clear(0, 'end')
        self.img_list.selection_set(self.img_index)
        self.img_list.see(self.img_index)

    def prev_image(self):
        self.show_image(self.img_index - 1)

    def next_image(self):
        self.show_image(self.img_index + 1)

    def refresh_ann_list(self):
        self.ann_list.delete(0, 'end')
        for a in self.current_anns():
            x, y, w, h = a['bbox']
            self.ann_list.insert(
                'end', '#%d  %.0f,%.0f %.0fx%.0f' % (a['id'], x, y, w, h))

    def on_img_select(self, _event):
        sel = self.img_list.curselection()
        if sel and sel[0] != self.img_index:
            self.show_image(sel[0])

    def on_ann_select(self, _event):
        sel = self.ann_list.curselection()
        anns = self.current_anns()
        if sel and sel[0] < len(anns):
            self.sel_ann = anns[sel[0]]
            self.sel_kp = None
            self.render_anns()

    # ------------------------------------------------------------ 坐标
    def to_disp(self, x, y):
        return x * self.scale + self.ox, y * self.scale + self.oy

    def to_img(self, sx, sy):
        return (sx - self.ox) / self.scale, (sy - self.oy) / self.scale

    # ------------------------------------------------------------ 绘制
    def render_image(self):
        if self.pil_img is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw <= 2 or ch <= 2:
            return
        self.scale = min(cw / self.img_w, ch / self.img_h)
        self.ox = (cw - self.img_w * self.scale) / 2
        self.oy = (ch - self.img_h * self.scale) / 2
        disp = self.pil_img.resize(
            (max(1, round(self.img_w * self.scale)),
             max(1, round(self.img_h * self.scale))),
            Image.BILINEAR)
        self.photo = ImageTk.PhotoImage(disp)
        self.canvas.delete('all')
        self.canvas.create_image(self.ox, self.oy, anchor='nw',
                                 image=self.photo)
        self.render_anns()
        self.update_status()

    def render_anns(self):
        self.canvas.delete('ann')
        if not self.images:
            return
        for ann in self.current_anns():
            x, y, w, h = ann['bbox']
            p1 = self.to_disp(x, y)
            p2 = self.to_disp(x + w, y + h)
            color = SEL_COLOR if ann is self.sel_ann else BOX_COLOR
            self.canvas.create_rectangle(p1[0], p1[1], p2[0], p2[1],
                                         outline=color, width=2, tags='ann')
            kp = ann['keypoints']
            for j in range(5):
                kx, ky, v = kp[j * 3], kp[j * 3 + 1], kp[j * 3 + 2]
                if v <= 0:
                    continue
                px, py = self.to_disp(kx, ky)
                r = 6 if (ann is self.sel_ann and self.sel_kp == j) else 4
                self.canvas.create_oval(px - r, py - r, px + r, py + r,
                                        fill=KP_COLORS[j], outline='white',
                                        width=1, tags='ann')
                self.canvas.create_text(px + 8, py - 8, text=str(j),
                                        fill=KP_COLORS[j], tags='ann')
        if self.drag and self.drag['mode'] == 'new':
            x0, y0 = self.drag['start']
            x1, y1 = self.drag['cur']
            p1 = self.to_disp(min(x0, x1), min(y0, y1))
            p2 = self.to_disp(max(x0, x1), max(y0, y1))
            self.canvas.create_rectangle(p1[0], p1[1], p2[0], p2[1],
                                         outline=SEL_COLOR, dash=(4, 2),
                                         tags='ann')
        self.update_status()

    def update_status(self):
        n = len(self.current_anns())
        sel = ('#%d' % self.sel_ann['id']) if self.sel_ann else '-'
        kp = '-' if self.sel_kp is None else '点%d' % self.sel_kp
        self.status.set('%d/%d  %s\n标注 %d  选中 %s %s\n缩放 %.2f' % (
            self.img_index + 1, len(self.images),
            self.images[self.img_index]['file_name'], n, sel, kp,
            self.scale))

    # ------------------------------------------------------------ 鼠标
    def on_press(self, event):
        x, y = self.to_img(event.x, event.y)
        if self.add_mode:
            self.drag = dict(mode='new', start=(x, y), cur=(x, y))
            return

        # 优先命中关键点
        for ann in reversed(self.current_anns()):
            kp = ann['keypoints']
            for j in range(5):
                kx, ky, v = kp[j * 3], kp[j * 3 + 1], kp[j * 3 + 2]
                if v <= 0:
                    continue
                px, py = self.to_disp(kx, ky)
                if abs(px - event.x) <= HIT_RADIUS and abs(py - event.y) <= HIT_RADIUS:
                    self.sel_ann = ann
                    self.sel_kp = j
                    self.drag = dict(mode='point', ann=ann, k=j)
                    self.render_anns()
                    self.refresh_ann_list()
                    return

        # 再命中框
        for ann in reversed(self.current_anns()):
            bx, by, bw, bh = ann['bbox']
            if bx <= x <= bx + bw and by <= y <= by + bh:
                self.sel_ann = ann
                self.sel_kp = None
                self.drag = dict(mode='box', ann=ann, x0=x, y0=y,
                                 bbox0=list(ann['bbox']),
                                 kps0=list(ann['keypoints']))
                self.render_anns()
                self.refresh_ann_list()
                return

        self.sel_ann = None
        self.sel_kp = None
        self.render_anns()
        self.refresh_ann_list()

    def on_motion(self, event):
        if not self.drag:
            return
        x, y = self.to_img(event.x, event.y)
        mode = self.drag['mode']
        if mode == 'point':
            ann = self.drag['ann']
            j = self.drag['k']
            ann['keypoints'][j * 3] = min(max(x, 0.0), self.img_w)
            ann['keypoints'][j * 3 + 1] = min(max(y, 0.0), self.img_h)
            self.render_anns()
        elif mode == 'box':
            dx = x - self.drag['x0']
            dy = y - self.drag['y0']
            b0 = self.drag['bbox0']
            ann = self.drag['ann']
            ann['bbox'] = [b0[0] + dx, b0[1] + dy, b0[2], b0[3]]
            k0 = self.drag['kps0']
            for j in range(5):
                ann['keypoints'][j * 3] = k0[j * 3] + dx
                ann['keypoints'][j * 3 + 1] = k0[j * 3 + 1] + dy
            self.render_anns()
        elif mode == 'new':
            self.drag['cur'] = (x, y)
            self.render_anns()

    def on_release(self, _event):
        if self.drag and self.drag['mode'] == 'new':
            x0, y0 = self.drag['start']
            x1, y1 = self.drag['cur']
            bw, bh = abs(x1 - x0), abs(y1 - y0)
            if bw >= MIN_BOX and bh >= MIN_BOX:
                x, y = min(x0, x1), min(y0, y1)
                im = self.images[self.img_index]
                ann = dict(
                    id=self.next_ann_id,
                    image_id=im['id'],
                    category_id=self.cat_id,
                    bbox=[x, y, bw, bh],
                    area=round(bw * bh, 2),
                    iscrowd=0,
                    segmentation=[],
                    keypoints=[x + bw / 2, y + bh / 2, 1] * 5,
                    num_keypoints=5,
                )
                self.next_ann_id += 1
                self.data['annotations'].append(ann)
                self.current_anns().append(ann)
                self.sel_ann = ann
                self.sel_kp = None
            self.add_mode = False
            self.add_btn.configure(relief='raised')
        self.drag = None
        self.render_anns()
        self.refresh_ann_list()

    # ------------------------------------------------------------ 操作
    def toggle_add(self):
        self.add_mode = not self.add_mode
        self.add_btn.configure(relief='sunken' if self.add_mode else 'raised')

    def delete_selected(self):
        if self.sel_ann is None:
            return
        ann = self.sel_ann
        if ann in self.data['annotations']:
            self.data['annotations'].remove(ann)
        if ann in self.current_anns():
            self.current_anns().remove(ann)
        self.sel_ann = None
        self.sel_kp = None
        self.render_anns()
        self.refresh_ann_list()

    def save(self, out=None):
        out = Path(out) if out else self.out_path
        for anns in self.anns_by_img.values():
            for a in anns:
                x, y, w, h = a['bbox']
                a['area'] = round(w * h, 2)
                kp = a['keypoints']
                a['num_keypoints'] = sum(
                    1 for i in range(2, len(kp), 3) if kp[i] > 0)
        if out.exists():
            shutil.copy2(out, out.with_suffix(out.suffix + '.bak'))
        tmp = out.with_suffix(out.suffix + '.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        tmp.replace(out)
        self.status.set('已保存: %s\n(.bak 为保存前备份)' % out)

    def on_key(self, event):
        k = event.keysym.lower()
        if k in ('d', 'right'):
            self.next_image()
        elif k in ('a', 'left'):
            self.prev_image()
        elif k == 's':
            self.save()
        elif k == 'n':
            self.toggle_add()
        elif k in ('delete', 'backspace'):
            self.delete_selected()


def run_selftest(ann_path, images_dir):
    data = json.load(open(ann_path, encoding='utf-8'))
    print('images:', len(data['images']),
          'annotations:', len(data['annotations']))
    assert data['images'] and 'categories' in data
    im = data['images'][0]
    img_path = Path(images_dir) / im['file_name']
    print('first image:', img_path, 'exists:', img_path.exists())
    with Image.open(img_path) as pil:
        print('image size:', pil.size, 'anno size:', im['width'], im['height'])
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix='.json', delete=False)
    tmp.close()
    with open(tmp.name, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    json.load(open(tmp.name, encoding='utf-8'))
    Path(tmp.name).unlink()
    print('selftest OK')


def main():
    parser = argparse.ArgumentParser('COCO 标注工具')
    parser.add_argument('--ann', default=DEFAULT_ANN)
    parser.add_argument('--images', default=DEFAULT_IMAGES)
    parser.add_argument('--out', default=None, help='保存路径，默认覆盖 --ann')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()

    if args.selftest:
        run_selftest(args.ann, args.images)
        return

    app = LabelTool(args.ann, args.images, args.out)
    app.mainloop()


if __name__ == '__main__':
    main()
