# labeltool — Face Annotation Tool

[中文文档](README.zh-CN.md)

![labeltool annotation interface](docs/labeltool-interface.png)

## Release Date

Initial release: **2026-12-24**.

## Overview

`labeltool` is a browser-based face annotation tool for viewing and editing face bounding boxes and five facial keypoints in COCO JSON format.

Main features:

- Create, move, resize, and delete face bounding boxes.
- Edit five facial keypoints by dragging them or entering coordinates.
- Use SCRFD predictions to assist annotation.
- Search images, filter difficult samples, and mark images as usable or unusable.
- Save annotations back to COCO JSON with automatic `.bak` backups.

## Environment and Startup

### Requirements

- Python 3.11 and a modern web browser.
- Dependencies listed in `requirements.txt`.
- A CUDA-compatible PyTorch installation is required for GPU inference; CPU inference is also supported.
- COCO annotation JSON and the corresponding image directory.
- This project uses `weights/scrfd_10g_epoch_077.pth` as its SCRFD model weight. Datasets are not included in this repository.

### Install and run

Run the following commands from the project directory. The virtual environment is created outside the project directory:

```bash
python3.11 -m venv ../labeltool-venv
source ../labeltool-venv/bin/activate
python -m pip install -r requirements.txt

python web_app.py \
  --ann /path/to/annotations.json \
  --images /path/to/images
```

Open <http://127.0.0.1:8000> in your browser.

To run the server in the background:

```bash
./run.sh              # port 8000
./run.sh 8001         # use port 8001
```

Command-line options:

| Option | Description |
|---|---|
| `--ann` | COCO annotation JSON path |
| `--images` | Image directory |
| `--out` | Output JSON path; defaults to overwriting `--ann` |
| `--port` | Server port; default is `8000` |
| `--dataset` / `--split` | Select a registered dataset and split |
| `--predict-weights` | SCRFD model weight path |
| `--predict-arch` | SCRFD model architecture, such as `10g` |

If the registered local datasets are available, the default dataset is `wider_face / train`. You can also enter a JSON path and an image directory directly in the top bar.

Example with prediction weights:

```bash
python web_app.py \
  --ann /path/to/annotations.json \
  --images /path/to/images \
  --predict-weights weights/scrfd_10g_epoch_077.pth \
  --predict-arch 10g
```

The model architecture must match the weight file. Without valid weights, manual annotation still works, but prediction features are unavailable.

## Annotation Format

The tool reads and writes **COCO JSON with face bounding boxes and five facial keypoints**.

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "000001.jpg",
      "width": 640,
      "height": 480
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [100, 80, 200, 200],
      "area": 40000,
      "iscrowd": 0,
      "segmentation": [],
      "keypoints": [
        160, 140, 2,
        240, 140, 2,
        200, 180, 2,
        170, 220, 2,
        230, 220, 2
      ],
      "num_keypoints": 5
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "face",
      "keypoints": [
        "left_eye", "right_eye", "nose", "mouth_left", "mouth_right"
      ]
    }
  ]
}
```

### Required fields

- `images[].id`, `file_name`, `width`, and `height` are required.
- `file_name` must identify an image inside the selected image directory. Relative paths with subdirectories are supported.
- Each face requires one `annotations[]` item. `image_id` must match an image `id`.
- `bbox` is `[x, y, width, height]` in absolute pixel coordinates of the original image.
- `keypoints` contains five `[x, y, v]` triplets, for a total of 15 numbers.
- `area` and `num_keypoints` are recalculated automatically when saving.
- `categories` is optional; if omitted, the tool uses category ID `1`.
- `images[].usable` is optional and defaults to `true`. The tool writes `false` for images marked unusable.

### Keypoint order and visibility

The keypoint order uses the **viewer’s perspective**:

| Index | Name | Location |
|---:|---|---|
| 0 | `left_eye` | Eye on the left side of the image |
| 1 | `right_eye` | Eye on the right side of the image |
| 2 | `nose` | Nose tip |
| 3 | `mouth_left` | Mouth corner on the left side of the image |
| 4 | `mouth_right` | Mouth corner on the right side of the image |

Visibility `v`:

| Value | Meaning |
|---:|---|
| `2` | Visible |
| `1` | Occluded or estimated, but annotated |
| `0` | Not annotated; normally use `0, 0, 0` for the coordinates |

Even a face without visible keypoints must contain 15 numbers in `keypoints`; all five points may be `[0, 0, 0]`.

Supported image formats are `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`. YOLO `.txt`, VOC XML, labelme, CSV, and detection-only COCO files without `keypoints` are not supported. Polygon segmentation is not edited.

## Usage

1. Start the server and select a dataset/split, or enter a JSON path and image directory in the top bar.
2. Select an image from the left panel. Click a bounding box or an annotation in the list to select it.
3. Press `N` and drag on the canvas to create a box. A new box starts with all five keypoints set to `v=0`.
4. Drag the box, resize handles, or colored keypoints. You can also edit keypoint coordinates in the right panel.
5. Use prediction and filtering features when needed.
6. Press `S` to write all edited images to COCO JSON. Switching images caches the current image's edits automatically.

### Editing annotations

- Drag inside a box to move the box and its keypoints together.
- Hold `Alt` or `Shift` while dragging to move only the box.
- Select a box and drag one of its eight handles to resize it; keypoints do not move.
- Drag a colored keypoint, or edit its `x` / `y` values in the right panel.
- Enable a keypoint in the right panel to set `v=1`; if its coordinates are zero, it is initially placed at the box center.
- The `Reset 5 points to box center` button places all five points at the box center with `v=1`.
- Press `Delete` or `Backspace` to delete a selected annotation. If a keypoint is selected, the keypoint is hidden by setting `v=0` instead.
- Use the `Usable` checkbox or press `U` to mark the current image usable or unusable.

### Model predictions

When an image is opened, SCRFD prediction is loaded automatically if valid weights are available. The default display threshold is `0.5`.

- Orange dashed boxes are predictions without a matching GT box.
- Blue dashed boxes are predictions matched to an existing GT box.
- A yellow solid box is the selected prediction.
- Click a prediction on the canvas or in the prediction list to select it.

| Key | Action |
|---|---|
| `Q` | Convert prediction to annotation; when replacing an existing annotation, update only the box and keep existing keypoints |
| `E` | Convert prediction to annotation; update the box and available predicted keypoints |
| `W` | Convert all predictions, keep existing keypoints for matched GT boxes, then move to the next image |
| `R` | Convert all predictions, use available predicted keypoints for matched GT boxes, then move to the next image |

Predictions are matched to GT boxes when IoU is at least `0.45`. The same IoU threshold is used for the `incomplete` and `wrong` checks. Unmatched predictions are added as new annotations. Prediction keypoints are written with `v=2`; points outside the image are written as `[0, 0, 0]` with `v=0`.

### Search and filters

The left panel supports:

- File-name search.
- Flags for out-of-bounds boxes/points, strong light, strong backlight, large angle, incomplete annotations, unusable images, and corrected images. An image with no annotations is also flagged as incomplete.
- Filtering by bounding-box area percentage.
- Filtering by prediction/GT difference using IoU, coordinate difference, or width/height difference.
- `Any`, `All`, and `Exclude` matching modes.

These flags are heuristic results calculated from annotations, image brightness, and model predictions; they are not manual labels.

### Saving

- Press `S` or click `Save` to write cached changes to COCO JSON.
- Before writing, the existing output file is backed up as `.json.bak`; the previous backup is replaced.
- The default output overwrites the input JSON. Use `--out` to write to another path.
- Switching images automatically caches the current image's unsaved edits on the server. `Q`, `E`, `W`, `R`, and `U` also update the cache. Press `S` to write all cached edits to JSON.
- Filter flags such as `incomplete` and the `usable` state are reflected in the filter/list only after saving with `S`, not during editing or image switching.

> When an input box or dropdown has focus, single-key shortcuts are disabled.

### Keyboard and mouse shortcuts

| Shortcut | Action |
|---|---|
| `A` / `Left Arrow` | Previous image |
| `D` / `Right Arrow` | Next image |
| `N` | Enter box-drawing mode and create an annotation by dragging |
| `Delete` / `Backspace` | Delete the selected annotation, or hide the selected keypoint |
| `S` | Save changes to COCO JSON |
| `U` | Toggle image usability |
| `Q` / `E` | Convert prediction to annotation |
| `W` / `R` | Convert all predictions and move to the next image |
| `+` / `-` | Zoom in / zoom out |
| `0` | Fit the image to the window |
| `V` | Toggle the selected face box's five keypoint visibility values: first set them to `v=0`, press again to restore the previous values |
| `H` | Open or close the help dialog |
| `Esc` | Close the help dialog |
| Mouse wheel | Zoom around the cursor |
| Right mouse button + drag | Pan the view |
| `Alt` / `Shift` + drag inside a box | Move only the box |
