"""Verify external base models before loading. No automatic downloads on import."""

import argparse
import hashlib
from pathlib import Path

BASE = {
    "vae_ch160v4096z32.pth": "7c3ec27ae28a3f87055e83211ea8cc8558bd1985d7b51742d074fb4c2fcf186c",
    "var_d16.pth": "4f6151aad91c94e03e224dd7358d8389fa05301c0c291279566998efb54b0ecb",
}


CLIP = "ViT-B-32.pt"
FRC = "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"
WEIGHTS = {
    **BASE,
    CLIP: "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
    FRC: "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384",
}
EXTRA = {
    CLIP: f"https://openaipublic.blob.core.windows.net/clip/models/{WEIGHTS[CLIP]}/{CLIP}",
    FRC: f"https://download.pytorch.org/models/{FRC}",
}


def check(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing {path}. Run python checkpoints.py --weights "{path.parent}" --download --training'
        )
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHTS[path.name]:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the model weights.")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument(
        "--download", action="store_true", help="Get missing files from FoundationVision/var"
    )
    parser.add_argument("--training", action="store_true", help="Include CLIP and Faster R-CNN")
    args = parser.parse_args()
    for filename in WEIGHTS if args.training else BASE:
        file = args.weights / filename
        if args.download and not file.exists():
            args.weights.mkdir(parents=True, exist_ok=True)
            if filename in EXTRA:
                from torch.hub import download_url_to_file

                download_url_to_file(EXTRA[filename], str(file), hash_prefix=WEIGHTS[filename])
            else:
                from huggingface_hub import hf_hub_download

                hf_hub_download("FoundationVision/var", filename, local_dir=str(args.weights))
        print("Verified", check(file))
