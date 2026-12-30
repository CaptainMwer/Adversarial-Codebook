"""Prepare one input from the astronaut example packaged with scikit-image 0.24."""

import argparse
import json
from importlib.metadata import distribution
from pathlib import Path

import cv2
import numpy as np


def prepare(output):
    source = distribution("scikit-image").locate_file("skimage/data/astronaut.png")
    image = cv2.imdecode(np.fromfile(source, np.uint8), cv2.IMREAD_COLOR)
    image = cv2.resize(image, (640, 640))
    mask = np.zeros((640, 640), np.uint8)
    mask[76:352, 406:610] = 255
    output.mkdir(parents=True, exist_ok=False)
    cv2.imencode(".png", image)[1].tofile(output / "image.png")
    cv2.imencode(".png", mask)[1].tofile(output / "mask.png")
    manifest = [
        dict(
            image="image.png", mask="mask.png", quad=[[406, 76], [610, 76], [610, 352], [406, 352]]
        )
    ]
    (output / "train.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)
