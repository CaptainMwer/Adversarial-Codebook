"""Person metrics for scored detections. GT and detections use pixel xyxy."""

import numpy as np


def iou(a, b):
    def area(q):
        return max(0, q[2] - q[0]) * max(0, q[3] - q[1])

    r = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return r / max(1e-12, area(a) + area(b) - r)


def evaluate(gt, pred):
    """Positive images, post-NMS boxes on the 640 canvas, confidence and IoU >= 0.5."""
    if not gt or set(gt) != set(pred):
        raise ValueError("Missing or unexpected image IDs")
    tp = []
    anydet = []
    total = 0
    for key in sorted(gt):
        boxes = gt[key]
        if not boxes:
            raise ValueError("This protocol expects positive images only")
        if any(
            len(b) != 4 or not (0 <= b[0] < b[2] <= 640 and 0 <= b[1] < b[3] <= 640) for b in boxes
        ):
            raise ValueError(f"Invalid ground truth for {key}")
        total += len(boxes)
        used = set()
        if any(len(row) != 5 for row in pred[key]):
            raise ValueError(f"Expected five numbers per detection for {key}")
        anydet.append(any(x[4] >= 0.5 for x in pred[key]))
        for det in sorted(pred[key], key=lambda v: -v[4]):
            if not (
                0 <= det[4] <= 1 and 0 <= det[0] < det[2] <= 640 and 0 <= det[1] < det[3] <= 640
            ):
                raise ValueError("Invalid scored detection")
            if det[4] < 0.5:
                continue
            jacc, j = max(
                ((iou(det, b), -idx) for idx, b in enumerate(boxes) if idx not in used),
                default=(0, 0),
            )
            ok = jacc >= 0.5
            if ok:
                used.add(-j)
            tp.append((det[4], int(ok)))
    tp.sort(key=lambda d: -d[0])
    h = np.array([v[1] for v in tp], np.int64)
    cum = h.cumsum()
    envelope = np.maximum.accumulate((cum / np.arange(1, len(h) + 1))[::-1])[::-1]
    ap = float(envelope[h == 1].sum() / total)
    return dict(
        images=len(gt),
        people=total,
        retained=len(tp),
        matched=int(h.sum()),
        ASR_pct=100 * (len(gt) - sum(anydet)) / len(gt),
        AP50=ap,
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("predictions", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            evaluate(json.loads(args.gt.read_bytes()), json.loads(args.predictions.read_bytes()))
        )
    )
