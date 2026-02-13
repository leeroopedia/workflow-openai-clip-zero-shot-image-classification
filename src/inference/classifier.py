"""
Zero-shot image classifier using CLIP.

Encodes images and text labels into a shared embedding space, computes
cosine similarity scaled by a learned temperature, and returns ranked
predictions.
"""

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import clip
import torch
from PIL import Image

from ..models.loader import load_clip_model, resolve_device
from ..preprocessing.images import load_image, preprocess_image
from ..preprocessing.text import tokenize_labels

logger = logging.getLogger(__name__)


@dataclass
class Prediction:
    """A single classification prediction."""

    label: str
    score: float

    def __repr__(self) -> str:
        return f"Prediction(label={self.label!r}, score={self.score:.4f})"


class ZeroShotClassifier:
    """CLIP-based zero-shot image classifier.

    Loads a pretrained CLIP model and classifies images against arbitrary
    text-described categories without any task-specific training.

    Args:
        model_name: CLIP model variant to use.
        device: Target device (``"auto"``, ``"cuda"``, or ``"cpu"``).
        jit: Whether to use the JIT-traced model.
        download_root: Model checkpoint download directory.

    Example:
        >>> classifier = ZeroShotClassifier("ViT-B/32", device="cpu")
        >>> predictions = classifier.classify(
        ...     image_path="photo.jpg",
        ...     labels=["a dog", "a cat", "a car"],
        ...     top_k=3,
        ... )
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str = "auto",
        jit: bool = False,
        download_root: Optional[str] = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model, self.preprocess = load_clip_model(
            model_name=model_name,
            device=self.device,
            jit=jit,
            download_root=download_root,
        )
        self.model_name = model_name

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Encode a single PIL image into a normalized feature vector.

        Args:
            image: A PIL Image.

        Returns:
            A tensor of shape ``[1, embed_dim]``, L2-normalized.
        """
        image_tensor = preprocess_image(image, self.preprocess, self.device)
        features = self.model.encode_image(image_tensor)
        features = features / features.norm(dim=-1, keepdim=True)
        return features

    @torch.no_grad()
    def encode_text(
        self,
        labels: List[str],
        prompt_template: str = "a photo of a {}",
    ) -> torch.Tensor:
        """Encode text labels into normalized feature vectors.

        Args:
            labels: List of class name strings.
            prompt_template: Format string with ``{}`` placeholder.

        Returns:
            A tensor of shape ``[N, embed_dim]``, L2-normalized.
        """
        text_tokens = tokenize_labels(labels, prompt_template, self.device)
        features = self.model.encode_text(text_tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features

    @torch.no_grad()
    def classify(
        self,
        image_path: str,
        labels: List[str],
        prompt_template: str = "a photo of a {}",
        top_k: int = 5,
    ) -> List[Prediction]:
        """Classify an image against the given labels.

        This is the main entry point for zero-shot classification. It:
        1. Loads and preprocesses the image
        2. Tokenizes the candidate labels using the prompt template
        3. Encodes both modalities into CLIP's shared embedding space
        4. Computes cosine similarity scaled by 100 (the learned logit scale)
        5. Applies softmax to obtain per-class probabilities
        6. Returns the top-k predictions sorted by probability

        Args:
            image_path: Path to the input image file.
            labels: List of candidate class names.
            prompt_template: Format string wrapping each label.
            top_k: Number of top predictions to return.

        Returns:
            A list of :class:`Prediction` objects sorted by descending score.
        """
        logger.info("Classifying '%s' against %d labels", image_path, len(labels))

        image = load_image(image_path)
        image_features = self.encode_image(image)
        text_features = self.encode_text(labels, prompt_template)

        # Cosine similarity scaled by 100 (CLIP's logit scale)
        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)

        top_k = min(top_k, len(labels))
        values, indices = similarity[0].topk(top_k)

        predictions = [
            Prediction(label=labels[idx], score=val.item())
            for val, idx in zip(values, indices)
        ]

        for pred in predictions:
            logger.info("  %s: %.2f%%", pred.label, pred.score * 100)

        return predictions

    @torch.no_grad()
    def classify_image(
        self,
        image: Image.Image,
        labels: List[str],
        prompt_template: str = "a photo of a {}",
        top_k: int = 5,
    ) -> List[Prediction]:
        """Classify a PIL image against the given labels.

        Same as :meth:`classify` but accepts a PIL Image directly
        instead of a file path.

        Args:
            image: A PIL Image to classify.
            labels: List of candidate class names.
            prompt_template: Format string wrapping each label.
            top_k: Number of top predictions to return.

        Returns:
            A list of :class:`Prediction` objects sorted by descending score.
        """
        image_features = self.encode_image(image)
        text_features = self.encode_text(labels, prompt_template)

        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)

        top_k = min(top_k, len(labels))
        values, indices = similarity[0].topk(top_k)

        predictions = [
            Prediction(label=labels[idx], score=val.item())
            for val, idx in zip(values, indices)
        ]

        return predictions
