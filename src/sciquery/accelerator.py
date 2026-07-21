from __future__ import annotations


def resolve_device(preferred: str | None = None) -> str:
    """Choose the fastest available PyTorch device unless one was requested."""
    if preferred not in (None, "auto"):
        return preferred

    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
