# Adversarial Codebook · VAR

Train a residual codebook or use one of the five supplied codebooks to generate backgrounds with a frozen VAR-d16. The method retrieves a residual from the clean feature map and adds it at the final generation scale. No detector is needed for generation.

**Licensing.** The original code is available under the [MIT license](LICENSE). The five trained codebooks are provided [for academic research only](banks/LICENSE).

## Quick start

Run in a fresh Python 3.10 environment from this directory. CPU works. For CUDA, install the matching PyTorch and torchvision wheels first.

~~~sh
python -m pip install -r requirements.txt
python test_core.py
python checkpoints.py --download
python generate.py --bank yolov5 --index 0 --output outputs/ours.png
python generate.py --delta 0 --index 0 --output outputs/plain.png
~~~

The tests need no model downloads. The next command downloads and verifies VAR-d16 and its VAE. Each generation command writes a new 640 × 640 PNG. Indices 0–99 cycle through ImageNet classes 258, 388 and 333, starting at seed 20260629. Use `--category` and `--seed` for other inputs. Sampling can vary across devices.

| Bank | Detector | Entries |
| --- | --- | ---: |
| yolov3 | YOLOv3-tiny | 6 |
| yolov5 | YOLOv5s | 8 |
| yolov8 | YOLOv8n | 8 |
| faster_rcnn | Faster R-CNN | 7 |
| detr | DETR | 11 |

Each bank contains keys, residuals and source indices. In the [checksum manifest](banks/checksums.json), `source_sha` identifies the original training checkpoint in Table S4 and `export_sha` verifies the corresponding NPZ file. The filtering and scaling have already been applied. For retraining, CLIP prompts are keyed by ImageNet class ID. The training example uses a new random stream. Use the supplied banks for inference with the paper’s trained residuals.

## Train on a public example

This example performs one gradient update with VAR-d16, CLIP ViT-B/32 and Faster R-CNN, then loads the resulting codebook. The sample comes from the installed scikit-image package. Use a new output directory for every run.

~~~sh
python -m pip install openai-clip==1.0.1
python -m pip install --no-deps scikit-image==0.24.0
python checkpoints.py --download --training
python example.py --output sample
python train.py --data sample/train.json --detector faster_rcnn --batch-size 1 --epochs 1 --output runs/example
python generate.py --bank runs/example/epoch_001.npz --category 388 --seed 1402 --output outputs/example.png
~~~

For your own training data, follow `sample/train.json`. Each record contains a 640 × 640 image, a grayscale editable-region mask (white allows changes, black protects the foreground) and four poster corners in pixel coordinates, clockwise from the upper left. Paths are relative to the manifest. The [training loop](train.py) logs updates in `steps.jsonl` and exports a generation bank each epoch. The one-image example checks the pipeline. Use the supplied banks to evaluate the trained models.

For other detectors, install their upstream dependencies and place trusted code and checkpoints under `weights/`. See the [detector adapters](acb/detectors.py).

- YOLOv3 and YOLOv5 use the [v3](https://github.com/ultralytics/yolov3) and [v5](https://github.com/ultralytics/yolov5) checkouts at `yolov3/` and `yolov5/`, each exposing `models.experimental.attempt_load`. Put `yolov3-tiny.pt` or `yolov5s.pt` in the corresponding checkout.
- YOLOv8 uses `ultralytics` and `yolov8n.pt`.
- DETR uses a local [DETR checkout](https://github.com/facebookresearch/detr) at `detr/` and `detr-r50-e632da11.pth` in the weights root. Its builder may require a cached backbone.

## Data split

[splits.csv](splits.csv) lists 3,829 optimization IDs and 1,533 test IDs. The last two columns flag the nested test subsets in Table S10. These IDs identify images. Participants can occur in both splits. Images and masks remain private.

## Evaluate detections

~~~sh
python evaluate.py --gt boxes.json predictions.json
~~~

Both JSON files map the same positive-image IDs to lists of person boxes. Supply ground truth as `[x1,y1,x2,y2]` and postprocessed predictions as `[x1,y1,x2,y2,score]` on the 640-pixel canvas. An empty list indicates no detections. The script retains scores ≥ 0.5, matches boxes at IoU ≥ 0.5, and reports all-point AP50 and the percentage of images without a retained detection.

See [distribution and attribution](NOTICE.md) for dependencies and terms.
