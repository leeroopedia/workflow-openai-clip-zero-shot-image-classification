"""
Image loading and preprocessing for CLIP.

Loads images from file paths or URLs and applies the model-specific
preprocessing transform (resize, center-crop, normalize).
"""

import logging
from pathlib import Path
from typing import Callable, Union

import torch
from PIL import Image

logger = logging.getLogger(__name__)


def load_image(source: Union[str, Path]) -> Image.Image:
    """Load an image from a local file path.

    Args:
        source: Path to the image file.

    Returns:
        A PIL Image in its original mode.

    Raises:
        FileNotFoundError: If the image file does not exist.
        PIL.UnidentifiedImageError: If the file is not a valid image.
    """
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    logger.debug("Loading image from %s", path)
    image = Image.open(path).convert("RGB")
    return image


def preprocess_image(
    image: Image.Image,
    preprocess_fn: Callable[[Image.Image], torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Apply the CLIP preprocessing transform and prepare a batch tensor.

    The preprocessing pipeline (returned by ``clip.load()``) performs:
    1. Resize to model input resolution using bicubic interpolation
    2. Center crop to a square
    3. Convert to RGB
    4. Convert to tensor and normalize with CLIP training statistics

    Args:
        image: A PIL Image to preprocess.
        preprocess_fn: The preprocessing callable returned by
            ``clip.load()``.
        device: Target device for the output tensor.

    Returns:
        A tensor of shape ``[1, 3, H, W]`` on the specified device,
        ready for ``model.encode_image()``.
    """
    tensor = preprocess_fn(image).unsqueeze(0).to(device)
    logger.debug("Preprocessed image tensor shape: %s", tensor.shape)
    return tensor
