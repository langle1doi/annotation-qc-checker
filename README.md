# annotation-qc-checker

Automated quality checks for computer vision annotations, so reviewers spend their time on the
labels that are actually suspicious instead of scrolling through every image.

Supports **YOLO detection labels** and **MOT tracking labels**. Pure Python standard library, no install needed.

## Checks

| Mode | Issue | Severity | What it catches |
|---|---|---|---|
| yolo | `missing_label` / `orphan_label` | error | image without labels, labels without image |
| yolo | `malformed` | error | wrong number of fields, non-numeric values |
| yolo | `bad_class` | error | class id outside the class list |
| yolo | `degenerate_box` | error | zero or negative width/height |
| yolo | `out_of_bounds` | error | box extends outside the image |
| yolo | `duplicate_box` | error | same object labeled twice (IoU >= 0.9, same class) |
| yolo | `class_conflict` | error | same object labeled with two different classes |
| yolo | `tiny_box` | warning | box smaller than `--min-area` (may be a mis-click) |
| yolo | `empty_label` | warning | no objects (fine only for true negatives) |
| mot | `duplicate_id` | error | one track id used twice in the same frame |
| mot | `id_jump` | error | track centre moves more than `--max-jump` px per frame: likely an ID switch |
| mot | `track_gap` | warning | track disappears for some frames (occlusion or missed label) |

## Usage

```bash
python qc.py yolo --images data/images --labels data/labels --classes 2 --out report.csv
python qc.py mot  --gt data/gt.txt --max-jump 50 --out report.csv
```

Exit code is `1` when any error is found, so it can gate a CI or data pipeline.

Example output:

```
4 issues (4 errors, 0 warnings) -> report.csv
  missing_label   1
  duplicate_box   1
  bad_class       1
  out_of_bounds   1
```

`report.csv`:

```
file,line,severity,issue,detail
c.jpg,0,error,missing_label,image has no label file
a.txt,2,error,duplicate_box,overlaps line 1 (IoU >= 0.9)
a.txt,3,error,bad_class,class 3 not in 0..1
a.txt,3,error,out_of_bounds,box extends outside the image
```

Tracking example:

```
gt.txt,3,error,id_jump,id 1 moved 796px in 1 frame(s): possible ID switch
gt.txt,5,error,duplicate_id,id 2 appears twice in frame 3
```

## Tests

```bash
python -m unittest -v test_qc
```

## Limits

- `id_jump` uses a fixed pixel threshold; tune `--max-jump` to frame rate and object speed.
- Duplicate detection is O(n²) per image, fine for typical label files (< 1,000 boxes).
- Checks label consistency, not semantic correctness: a box drawn on the wrong object still needs a human.
