"""Generate reproducible batches and load RGB, editable-region masks and quadrangles."""

import json

import cv2
import numpy as np

PROMPTS = {
    258: "a photo of a Samoyed",
    388: "a photo of a giant panda.",
    333: "a photo of a hamster.",
}


def plan(n, epochs, batch_size, seed):
    """Use independent streams for order, class, seed and augmentation."""
    order, cls, sampler, aug = [
        np.random.default_rng(np.random.SeedSequence([seed, i])) for i in range(4)
    ]
    limits = [(-30, 30), (90, 110), (-10, 10), (-30, 30), (-30, 30), (-40, 40), (35, 50)]
    step = 0
    for epoch in range(1, epochs + 1):
        ids = order.permutation(n).tolist()
        for i in range(0, n, batch_size):
            yield dict(
                index=step,
                epoch=epoch,
                batch=i // batch_size + 1,
                ids=ids[i : i + batch_size],
                cls=int(cls.choice(list(PROMPTS))),
                seed=int(sampler.integers(5000)),
                aug=[int(aug.integers(a, b + 1)) for a, b in limits],
            )
            step += 1


def records(path):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("The training manifest must be a non-empty JSON list")
    return rows


def read_image(path, mode):
    image = cv2.imdecode(np.fromfile(path, np.uint8), mode)
    if image is None or image.shape[:2] != (640, 640):
        raise ValueError(f"Expected a 640 x 640 input at {path}")
    return image


def load(root, record):
    """The mask is 255 inside the allowed region and zero over foreground."""
    rgb = read_image(root / record["image"], cv2.IMREAD_COLOR)[:, :, ::-1]
    mask = read_image(root / record["mask"], cv2.IMREAD_GRAYSCALE)
    array = np.dstack((rgb, mask, mask, mask))
    quad = np.asarray(record["quad"], dtype=np.float32)
    if array.shape != (640, 640, 6) or array.dtype != np.uint8 or not array[..., 3:].any():
        raise ValueError("Expected uint8 RGB and nonempty editable mask on a 640 x 640 canvas")
    if quad.shape != (4, 2) or not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        raise ValueError("Expected four convex poster corners in order")
    return array, quad
