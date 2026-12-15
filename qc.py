"""Annotation QC checker for YOLO detection labels and MOT tracking labels.

Usage:
    python qc.py yolo --images data/images --labels data/labels --classes 3 --out report.csv
    python qc.py mot  --gt data/gt.txt --max-jump 80 --out report.csv
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
# Issues that may be legitimate (true negatives, far objects, occlusion): reviewed, not auto-rejected.
WARNINGS = {"empty_label", "tiny_box", "track_gap"}


def iou(a, b):
    """IoU of two boxes given as (x1, y1, x2, y2)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def check_yolo_file(text, num_classes, min_area=1e-4, dup_iou=0.9):
    """Check one YOLO label file. Returns [(line_no, issue, detail)]."""
    lines = text.splitlines()
    if not any(l.strip() for l in lines):
        return [(0, "empty_label", "no objects (fine only for true negatives)")]
    issues, boxes = [], []
    for n, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            issues.append((n, "malformed", f"expected 5 fields, got {len(parts)}"))
            continue
        try:
            c = int(parts[0])
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            issues.append((n, "malformed", line.strip()))
            continue
        if not 0 <= c < num_classes:
            issues.append((n, "bad_class", f"class {c} not in 0..{num_classes - 1}"))
        if w <= 0 or h <= 0:
            issues.append((n, "degenerate_box", f"w={w} h={h}"))
            continue
        box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if min(box) < 0 or max(box) > 1:
            issues.append((n, "out_of_bounds", "box extends outside the image"))
        if w * h < min_area:
            issues.append((n, "tiny_box", f"area={w * h:.6f}"))
        for m, c2, b2 in boxes:
            if iou(box, b2) >= dup_iou:
                kind = "duplicate_box" if c == c2 else "class_conflict"
                issues.append((n, kind, f"overlaps line {m} (IoU >= {dup_iou})"))
        boxes.append((n, c, box))
    return issues


def check_yolo_dataset(images_dir, labels_dir, num_classes, **kw):
    """Yield (file, line_no, issue, detail) for a YOLO dataset."""
    images = {p.stem: p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMG_EXT}
    labels = {p.stem: p for p in Path(labels_dir).glob("*.txt")}
    for stem in sorted(images.keys() - labels.keys()):
        yield images[stem].name, 0, "missing_label", "image has no label file"
    for stem in sorted(labels.keys() - images.keys()):
        yield labels[stem].name, 0, "orphan_label", "label file has no image"
    for stem in sorted(labels.keys() & images.keys()):
        for n, issue, detail in check_yolo_file(labels[stem].read_text(encoding="utf-8"), num_classes, **kw):
            yield labels[stem].name, n, issue, detail


def check_mot(text, max_jump=100.0):
    """Check MOT-format tracks (frame,id,x,y,w,h,... in pixels). Returns [(line_no, issue, detail)]."""
    issues, rows = [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        p = line.split(",")
        try:
            f, i = int(float(p[0])), int(float(p[1]))
            x, y, w, h = map(float, p[2:6])
        except (ValueError, IndexError):
            issues.append((n, "malformed", line.strip()))
            continue
        rows.append((f, i, x, y, w, h, n))

    seen, last = defaultdict(set), {}  # frame -> ids; id -> (frame, cx, cy)
    for f, i, x, y, w, h, n in sorted(rows):
        if w <= 0 or h <= 0:
            issues.append((n, "degenerate_box", f"id {i} frame {f}: w={w} h={h}"))
            continue
        if i in seen[f]:
            issues.append((n, "duplicate_id", f"id {i} appears twice in frame {f}"))
            continue
        seen[f].add(i)
        cx, cy = x + w / 2, y + h / 2
        if i in last:
            pf, px, py = last[i]
            gap = f - pf
            if gap > 1:
                issues.append((n, "track_gap", f"id {i} missing in frames {pf + 1}..{f - 1}"))
            dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            if dist / gap > max_jump:
                issues.append((n, "id_jump", f"id {i} moved {dist:.0f}px in {gap} frame(s): possible ID switch"))
        last[i] = (f, cx, cy)
    return sorted(issues)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    y = sub.add_parser("yolo", help="check YOLO detection labels")
    y.add_argument("--images", required=True)
    y.add_argument("--labels", required=True)
    y.add_argument("--classes", type=int, required=True, help="number of classes")
    y.add_argument("--min-area", type=float, default=1e-4, help="normalized area below which a box is 'tiny'")
    y.add_argument("--dup-iou", type=float, default=0.9)
    m = sub.add_parser("mot", help="check MOT tracking labels")
    m.add_argument("--gt", required=True, help="MOT gt.txt")
    m.add_argument("--max-jump", type=float, default=100.0, help="max px a track centre may move per frame")
    for p in (y, m):
        p.add_argument("--out", default="qc_report.csv")
    a = ap.parse_args(argv)

    if a.mode == "yolo":
        rows = list(check_yolo_dataset(a.images, a.labels, a.classes, min_area=a.min_area, dup_iou=a.dup_iou))
    else:
        name = Path(a.gt).name
        rows = [(name, *r) for r in check_mot(Path(a.gt).read_text(encoding="utf-8"), a.max_jump)]

    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "line", "severity", "issue", "detail"])
        for file, n, issue, detail in rows:
            w.writerow([file, n, "warning" if issue in WARNINGS else "error", issue, detail])

    counts = Counter(r[2] for r in rows)
    errors = sum(v for k, v in counts.items() if k not in WARNINGS)
    print(f"{len(rows)} issues ({errors} errors, {len(rows) - errors} warnings) -> {a.out}")
    for issue, cnt in counts.most_common():
        print(f"  {issue:<16}{cnt}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
