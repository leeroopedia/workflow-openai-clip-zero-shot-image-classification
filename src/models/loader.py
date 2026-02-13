"""
CLIP model loading and initialization.

Handles downloading, caching, and loading pretrained CLIP models
onto the specified device. Wraps the official ``clip.load()`` API
with additional logging and device auto-detection.
"""

import logging
from typing import Callable, List, Optional, Tuple, Union

import clip
import torch
from PIL import Image

logger = logging.getLogger(__name__)


def available_models() -> List[str]:
    """Return the names of all available pretrained CLIP models.

    Returns:
        List of model name strings (e.g. ``["RN50", "ViT-B/32", ...]``).
    """
    return clip.available_models()


def resolve_device(device: str) -> torch.device:
    """Resolve a device string, supporting ``"auto"`` for auto-detection.

    Args:
        device: One of ``"auto"``, ``"cuda"``, ``"cpu"``, or a CUDA device
            index like ``"cuda:0"``.

    Returns:
        A :class:`torch.device` instance.
    """
    if device == "auto":
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Auto-detected device: %s", resolved)
        return torch.device(resolved)
    return torch.device(device)


def load_clip_model(
    model_name: str = "ViT-B/32",
    device: Union[str, torch.device] = "auto",
    jit: bool = False,
    download_root: Optional[str] = None,
) -> Tuple[torch.nn.Module, Callable[[Image.Image], torch.Tensor]]:
    """Load a pretrained CLIP model and its image preprocessing transform.

    Args:
        model_name: Name of the CLIP model variant (see
            :func:`available_models`) or a path to a local checkpoint.
        device: Target device. Use ``"auto"`` to select CUDA if available,
            otherwise CPU.
        jit: Whether to load the JIT-traced model variant.
        download_root: Directory for downloading model checkpoints.
            Defaults to ``~/.cache/clip``.

    Returns:
        A tuple of ``(model, preprocess)`` where *model* is the CLIP model
        on the target device and *preprocess* is a torchvision transform
        that converts a PIL image into a model-ready tensor.

    Example:
        >>> model, preprocess = load_clip_model("ViT-B/32", device="cpu")
        >>> type(model).__name__
        'CLIP'
    """
    if isinstance(device, str):
        device = resolve_device(device)

    logger.info("Loading CLIP model '%s' on %s (jit=%s)", model_name, device, jit)
    model, preprocess = clip.load(model_name, device=device, jit=jit, download_root=download_root)
    logger.info("Model loaded successfully")

    return model, preprocess
