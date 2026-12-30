"""Train a VAR codebook on a JSON manifest of foreground images, masks and quads."""

import argparse
import json
from pathlib import Path

import torch

from acb import data
from acb.codebook import MODELS, Codebook
from acb.engine import Stack


def update(bank, query, forward, batch):
    # Both the initial confidence check and the periodic preview count as queries.
    with torch.no_grad():
        gate = forward(bank.route(query), True)
    if not torch.isfinite(gate):
        raise FloatingPointError("Invalid score")
    stats = dict(updated=False, gate=float(gate))
    if gate > 0.20:
        value = bank.route(query)
        det, loss = forward(value, False)
        if not torch.isfinite(loss):
            raise FloatingPointError("Invalid objective")
        stats.update(score=float(det.detach()), loss=float(loss.detach()))
        if stats["score"] > 0.08:
            loss.backward()
            if value.grad is None or not torch.isfinite(value.grad).all():
                raise FloatingPointError("Missing or invalid gradient")
            stats.update(updated=True, grad=float(value.grad.norm()))
            bank.step(value)
    counter = batch if bank.model == "yolov5" else 2 * batch - 1
    if counter % 5 == 0:
        bank.route(query)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--detector", choices=MODELS, default="faster_rcnn")
    p.add_argument("--seed", type=int, default=23327)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()
    if args.seed < 0 or min(args.epochs, args.batch_size) < 1:
        p.error("Choose positive epochs and batch size and a nonnegative seed")
    if args.output.exists():
        p.error("Choose a new output directory")
    records = data.records(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stack = Stack(args, device)
    bank = Codebook(args.detector, args.seed)
    args.output.mkdir(parents=True)
    with (args.output / "steps.jsonl").open("x", encoding="utf-8") as log:
        for row in data.plan(len(records), args.epochs, args.batch_size, args.seed):
            query, forward = stack.batch(records, row)
            stats = update(bank, query, forward, row["batch"])
            log.write(json.dumps(dict(**row, **stats), allow_nan=False) + "\n")
            if row["batch"] * args.batch_size >= len(records):
                path = args.output / f"epoch_{row['epoch']:03d}.npz"
                bank.export(path)
                log.flush()
                print(path, stats, flush=True)


if __name__ == "__main__":
    main()
