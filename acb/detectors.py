"""Model-specific training scores, separate from thresholded detection metrics."""

import inspect
import sys

import torch


def load_detector(name, weights, device):
    """Use only local, trusted model checkouts and weights."""
    if name in ("yolov3", "yolov5"):
        repo = weights / name
        sys.path.insert(0, str(repo))
        from models.experimental import attempt_load

        filename = "yolov3-tiny.pt" if name == "yolov3" else "yolov5s.pt"
        model_path = repo / filename
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        # The two upstream APIs use different names for the same argument.
        keyword = (
            "device" if "device" in inspect.signature(attempt_load).parameters else "map_location"
        )
        model = attempt_load(str(model_path), **{keyword: device})
    elif name == "yolov8":
        from ultralytics import YOLO

        model_path = weights / "yolov8n.pt"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        model = YOLO(str(model_path)).model
    elif name == "detr":
        model = torch.hub.load(
            str(weights / "detr"), "detr_resnet50", pretrained=False, source="local"
        )
        ckpt = torch.load(weights / "detr-r50-e632da11.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt.get("model", ckpt))
    else:
        from torchvision.models.detection import fasterrcnn_resnet50_fpn

        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        model.load_state_dict(
            torch.load(
                weights / "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
    return model.float().to(device).eval().requires_grad_(False)


def scores(name, model, images):
    """Return the gate statistic and the differentiable detector loss before weighting."""
    if name == "faster_rcnn":
        best = []
        for image in images:
            pred = model([image])[0]
            person = pred["scores"][pred["labels"] == 1]
            best.append(person.max() if person.numel() else image.new_zeros(()))
        peak = torch.stack(best).max()
        return peak, peak
    pred = model(images)
    if name == "detr":
        person = pred["pred_logits"].softmax(-1)[..., 1]
        peak = person.max(1).values.mean()
        return peak, peak
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    if name == "yolov8":
        if pred.ndim != 3 or pred.shape[1] != 84:
            raise ValueError("Expected YOLOv8 [batch,84,boxes] COCO output")
        person = pred[:, 4]
        return person.max(), person.max(1).values.mean()
    if pred.ndim != 3 or pred.shape[-1] != 85:
        raise ValueError("Expected YOLO [batch,boxes,85] COCO output")
    obj = pred[:, :, 4]
    joint = obj * pred[:, :, 5]
    gate = 0.9 * obj.max() + 0.1 * joint.max()
    return gate, (obj.max(1).values + 0.5 * joint.max(1).values).mean()
