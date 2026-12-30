"""Generate a class-conditional background with a selected VAR codebook."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms import Resize

from acb.codebook import load_bank
from checkpoints import check
from VAR.models.helpers import gumbel_softmax_with_rng, sample_with_top_k_top_p_
from VAR.models.var import VAR
from VAR.models.vqvae import VQVAE


def device_for(device=None):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def start(path, device=None, *, threads=2):
    device = device_for(device)
    path = Path(path)
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    torch.manual_seed(23327)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    vae = VQVAE(ch=160)
    vae.load_state_dict(
        torch.load(check(path / "vae_ch160v4096z32.pth"), map_location="cpu", weights_only=True)
    )
    vae.eval().to(device).requires_grad_(False)
    net = VAR(vae_local=vae, attn_l2_norm=True, device=device)
    net.load_state_dict(
        torch.load(check(path / "var_d16.pth"), map_location="cpu", weights_only=True)
    )
    net.eval().to(device).requires_grad_(False)
    return vae, net


@torch.no_grad()
def latent(var, label, seed):
    # One categorical draw per scale precedes the smoothed sample in the original sampler.
    rng = var.rng.manual_seed(int(seed))
    cond = var.class_emb(
        torch.tensor([int(label), var.num_classes], device=var.class_emb.weight.device)
    )
    lvl = var.lvl_embed(var.lvl_1L) + var.pos_1LC
    t = (
        cond.unsqueeze(1).expand(2, var.first_l, -1)
        + var.pos_start.expand(2, var.first_l, -1)
        + lvl[:, : var.first_l]
    )
    feat = cond.new_zeros(1, var.Cvae, 16, 16)
    q = var.vae_quant_proxy[0]
    pos = 0
    for b in var.blocks:
        b.attn.kv_caching(True)
    for s, pn in enumerate(var.patch_nums):
        pos += pn * pn
        ratio = s / var.num_stages_minus_1
        c = var.shared_ada_lin(cond)
        x = t
        for b in var.blocks:
            x = b(x=x, cond_BD=c, attn_bias=None)
        logits = var.get_logits(x, cond)
        scale = 4 * ratio
        logits = (1 + scale) * logits[:1] - scale * logits[1:]
        sample_with_top_k_top_p_(logits, rng=rng, top_k=900, top_p=0.95, num_samples=1)
        h = gumbel_softmax_with_rng(
            logits.mul(1 + ratio),
            tau=max(0.27 * (1 - ratio * 0.95), 0.005),
            hard=False,
            dim=-1,
            rng=rng,
        ) @ q.embedding.weight.unsqueeze(0)
        step = h.transpose(1, 2).reshape(1, var.Cvae, pn, pn)
        if s == var.num_stages_minus_1:
            prev = feat
        feat, t = q.get_next_autoregressive_input(s, len(var.patch_nums), feat, step)
        if s != var.num_stages_minus_1:
            t = t.view(1, var.Cvae, -1).transpose(1, 2)
            t = (var.word_embed(t) + lvl[:, pos : pos + var.patch_nums[s + 1] ** 2]).repeat(2, 1, 1)
    for b in var.blocks:
        b.attn.kv_caching(False)
    return feat, prev, h


@torch.no_grad()
def decode(vae, lat, bank=None, alpha=0.5):
    z, prev, h = lat
    j, sim = None, None
    if bank is not None:
        keys, values = bank
        scores = torch.nn.functional.cosine_similarity(z.flatten()[None], keys)
        j, sim = int(scores.argmax()), float(scores.max())
        value = (h + alpha * values[j]).transpose(1, 2).reshape(1, 32, 16, 16)
        z = vae.quantize.get_next_autoregressive_input(9, 10, prev, value)[0]
    raw = vae.fhat_to_img(z).add_(1).mul_(0.5)
    a = Resize((640, 640), antialias=True)(raw)[0].mul(255).byte().permute(1, 2, 0).cpu().numpy()
    return a[:, :, ::-1].copy(), j, sim


def save_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("PNG encoding failed")
    with path.open("xb") as f:
        f.write(encoded)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--weights",
        default=Path("weights"),
        type=Path,
        help="Local directory with the base weights",
    )
    p.add_argument(
        "--device", choices=("cpu", "cuda"), help="Default: CUDA if available, otherwise CPU"
    )
    p.add_argument("--bank", default="yolov5", help="Export name or a locally trained .npz file")
    p.add_argument("--index", default=0, type=int, choices=range(100), metavar="0..99")
    p.add_argument("--category", type=int, choices=range(1000), metavar="0..999")
    p.add_argument("--seed", type=int)
    p.add_argument("--delta", default=0.5, type=float)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".png":
        p.error("Choose a new .png path")
    if not np.isfinite(args.delta) or args.delta < 0:
        p.error("Delta must be finite and nonnegative")
    cid = (258, 388, 333)[args.index % 3] if args.category is None else args.category
    seed = 20260629 + args.index if args.seed is None else args.seed
    bank = load_bank(args.bank, device_for(args.device)) if args.delta else None
    # A different CPU reduction order can change later categorical draws.
    threads = 6 if device_for(args.device).type == "cpu" else 2
    vae, net = start(args.weights, args.device, threads=threads)
    z = latent(net, cid, seed)
    im, slot, cosine = decode(vae, z, bank, args.delta)
    save_png(args.output, im)
    print(
        json.dumps(
            dict(
                category=cid,
                seed=seed,
                bank=args.bank if bank else None,
                slot=slot,
                cosine=cosine,
                delta=args.delta,
                pixel_bgr=hashlib.sha256(im.tobytes()).hexdigest(),
                sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
