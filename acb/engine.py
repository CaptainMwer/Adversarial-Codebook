"""Train only the selected residual. The base generator, scorer and CLIP stay frozen."""

import numpy as np
import torch
from torch.nn import functional as F

from checkpoints import check

from . import data
from .detectors import load_detector, scores
from .transforms import Perspective, Transform, grid_generator, trans_pers


def objective(name, det, tv_image, semantic):
    variation = 2 * (tv_image.diff(dim=-1).square().mean() + tv_image.diff(dim=-2).square().mean())
    return (100 if name == "yolov8" else 10) * det + 10 * variation + semantic


class Stack:
    def __init__(self, args, device):
        import clip

        import generate

        self.name, self.device = args.detector, device
        self.root = args.data.parent
        self.vae, self.var = generate.start(
            args.weights, device=device, threads=6 if device.type == "cpu" else 2
        )
        self.latent = generate.latent
        if device.type == "cuda":
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        clip_path = check(args.weights / "ViT-B-32.pt")
        self.clip = clip.load(str(clip_path), device="cpu", jit=False)[0]
        self.clip = self.clip.float().to(device).eval().requires_grad_(False)
        tokens = clip.tokenize(list(data.PROMPTS.values())).to(device)
        self.text = dict(zip(data.PROMPTS, F.normalize(self.clip.encode_text(tokens)).split(1)))
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[
            None, :, None, None
        ]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[
            None, :, None, None
        ]
        self.det = load_detector(self.name, args.weights, device)

    @torch.no_grad()
    def batch(self, items, row):
        frames, quads = zip(*(data.load(self.root, items[i]) for i in row["ids"]))
        x = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float() / 255
        corners = np.float32([[0, 0], [639, 0], [639, 639], [0, 639]])
        H = torch.from_numpy(np.stack([Perspective(corners, q) for q in quads]))
        grid = grid_generator(640, 640, H.to(self.device))
        sat, contrast, bias, *angles = row["aug"]
        view = grid_generator(640, 640, trans_pers(*angles).to(self.device))
        z, prev, h = self.latent(self.var, row["cls"], row["seed"])

        def forward(value, probe):
            last = (h + 0.5 * value).transpose(1, 2).reshape(1, 32, 16, 16)
            feat = self.vae.quantize.get_next_autoregressive_input(9, 10, prev, last)[0]
            rgb = self.vae.fhat_to_img(feat).add(1.0).mul(0.5)
            bg = F.interpolate(
                rgb, (640, 640), mode="bilinear", align_corners=False, antialias=True
            ).clamp(0, 1)
            warped = F.grid_sample(bg.expand(len(x), -1, -1, -1), grid, align_corners=False)
            mask = x[:, 3:]
            img = (warped * mask + x[:, :3] * (1 - mask)).clamp(0, 1)
            # Only V3t and V5s use the augmented view during training.
            if not probe and self.name in ("yolov3", "yolov5"):
                aug = Transform(img, sat / 100, contrast / 100, bias / 255)
                img = F.grid_sample(aug, view.expand(len(x), -1, -1, -1), align_corners=False)
            gate, det = scores(self.name, self.det, img)
            if probe:
                return gate
            small = F.interpolate(rgb, (224, 224), mode="bilinear", align_corners=False)
            vis = F.normalize(self.clip.encode_image((small - self.mean) / self.std))
            semantic = -F.cosine_similarity(vis, self.text[row["cls"]]).mean()
            return det, objective(self.name, det, bg, semantic)

        return z, forward
