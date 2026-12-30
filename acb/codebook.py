"""Global feature lookup, incremental parameter updates and inference exports."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1] / "banks"
MODELS = {x["name"]: x for x in json.loads((ROOT / "checksums.json").read_bytes())}


def load_bank(name, device="cpu"):
    meta = MODELS.get(str(name))
    path = ROOT / (name + ".npz") if meta else Path(name)
    if meta and hashlib.sha256(path.read_bytes()).hexdigest() != meta["export_sha"]:
        raise ValueError(f"Unexpected digest for {name}")
    with np.load(path, allow_pickle=False) as f:
        keys = torch.as_tensor(f["keys"], device=device, dtype=torch.float32)
        values = torch.as_tensor(f["values"], device=device, dtype=torch.float32)
    n = len(keys)
    if n == 0 or keys.shape != (n, 8192) or values.shape != (n, 256, 32):
        raise ValueError("Expected K keys of size 8192 and K values of size 256 x 32")
    if not torch.isfinite(keys).all() or not torch.isfinite(values).all() or not keys.any(1).all():
        raise ValueError("Non-finite entry or zero key")
    return keys, values


@dataclass
class Entry:
    key: torch.Tensor
    value: torch.nn.Parameter
    count: int = 1


class Codebook:
    def __init__(self, model, seed):
        self.model = model
        self.threshold = MODELS[model]["threshold"]
        self.seed = seed
        self.entries = []
        self.calls = 0
        self.created = 0
        self.optimizer = None

    def filtered(self, cutoff, append=True):
        """Retain frequent entries plus the first low-count entry scaled once."""
        low = None
        for i, entry in enumerate(self.entries):
            if entry.count >= cutoff:
                yield i, entry
            elif low is None:
                low = i, entry
        if append and low:
            i, entry = low
            scale = entry.count / len(self.entries)
            yield (
                -(i + 1),
                Entry(entry.key * scale, torch.nn.Parameter(entry.value.detach() * scale)),
            )

    @torch.no_grad()
    def route(self, query):
        q = query.detach().flatten()
        self.calls += 1
        if self.calls % 1500 == 0:
            self.entries = [e for _, e in self.filtered(3, append=self.model != "yolov5")]
        if self.entries:
            keys = torch.stack([e.key for e in self.entries])
            best, idx = F.cosine_similarity(keys, q[None]).max(0)
            entry = self.entries[int(idx)]
            if best >= self.threshold and entry.count < 6000:
                entry.key = (entry.key * entry.count + q) / (entry.count + 1)
                entry.count += 1
                return entry.value

        rng = torch.Generator().manual_seed(100003 * self.seed + self.created)
        initial = torch.nn.init.orthogonal_(torch.empty(256, 32), generator=rng)
        self.created += 1
        value = torch.nn.Parameter(initial.to(q.device))
        self.entries.append(Entry(q.clone(), value))
        # Inserting a new residual starts a new Adam state for the entire bank.
        self.optimizer = None
        return value

    def step(self, value):
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(
                [e.value for e in self.entries], lr=0.01, foreach=False
            )
        elif not any(param is value for group in self.optimizer.param_groups for param in group["params"]):
            # A scaled replacement may have been introduced by count pruning.
            self.optimizer.add_param_group({"params": [value]})
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def export(self, path):
        ids, entries = zip(*self.filtered(1000))
        keys = torch.stack([e.key for e in entries])
        values = torch.stack([e.value for e in entries])
        with path.open("xb") as f:
            np.savez_compressed(
                f,
                keys=keys.cpu().numpy(),
                values=values.cpu().numpy(),
                source_index=np.asarray(ids, dtype=np.int64),
            )
