"""Project the editable region and augment views for V3t and V5s."""

import cv2
import numpy as np
import torch


def Perspective(org, dst):
    return cv2.getPerspectiveTransform((2 * dst - 640) / 640, (2 * org - 640) / 640)


def trans_pers(ax, ay, az, fov):
    x, y, z = np.radians([ax, ay, az])
    a, b, c = np.cos([x, y, z])
    s, t, u = np.sin([x, y, z])
    rx = np.float32([[1, 0, 0], [0, a, -s], [0, -s, a]])
    ry = np.float32([[b, 0, t], [0, 1, 0], [-t, 0, b]])
    rz = np.float32([[c, u, 0], [-u, c, 0], [0, 0, 1]])
    corners = np.float32([[0, 0], [640, 0], [0, 640], [640, 640]])
    vectors = np.column_stack((corners - 320, np.zeros(4, np.float32)))
    rotated = vectors @ (rx @ ry @ rz).T
    distance = np.sqrt(2) * 320 / np.tan(np.radians(fov / 2))
    projected = rotated[:, :2] * distance / (distance - rotated[:, 2:]) + 320
    return torch.from_numpy(Perspective(corners, projected.astype(np.float32)))[None]


def Transform(img, satur, contr, beta):
    lo, hi = img.amin(1, keepdim=True), img.amax(1, keepdim=True)
    span = (hi - lo).clamp_min(1e-5)
    total = (hi + lo).clamp(1e-5, 2 - 1e-5)
    factor = satur
    if satur >= 0:
        ratio = span / torch.minimum(total, 2 - total)
        factor = 1 / ratio.clamp_min(1 - satur) - 1
    return ((img + (img - total / 2) * factor) * contr + beta).clamp(0, 1)


def grid_generator(height, width, theta):
    y, x = torch.meshgrid(
        torch.arange(-1, 1, 2 / height, device=theta.device),
        torch.arange(-1, 1, 2 / width, device=theta.device),
        indexing="ij",
    )
    points = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1)
    warped = theta.float() @ points
    grid = (warped[:, :2] / warped[:, 2:]).transpose(1, 2).reshape(-1, height, width, 2)
    if not torch.isfinite(grid).all():
        raise ValueError("Degenerate projection")
    return grid
