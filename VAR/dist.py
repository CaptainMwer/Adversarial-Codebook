"""Device defaults for the single-process VAR inference modules."""
import torch


def initialized():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
