#!/usr/bin/env python3
"""
Demo: Zero-shot classification on a CIFAR-100 image.

Downloads one image from the CIFAR-100 test set and classifies it
against all 100 class labels using CLIP. This reproduces the canonical
example from the OpenAI CLIP README.

Usage:
    python scripts/classify_cifar100.py
    python scripts/classify_cifar100.py --model ViT-L/14 --top-k 10
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torchvision.datasets import CIFAR100

from src.inference.classifier import ZeroShotClassifier

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ViT-B/32",
        help="CLIP model variant (default: ViT-B/32).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help='Device: "auto", "cuda", or "cpu".',
    )
    parser.add_argument(
        "--image-index",
        type=int,
        default=3637,
        help="Index of the CIFAR-100 test image to classify (default: 3637).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top predictions (default: 5).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    # Download CIFAR-100 test set
    logger.info("Loading CIFAR-100 test set...")
    cifar100 = CIFAR100(
        root=os.path.expanduser("~/.cache"),
        download=True,
        train=False,
    )

    # Get a sample image
    image, class_id = cifar100[args.image_index]
    ground_truth = cifar100.classes[class_id]
    logger.info(
        "Selected image index %d (ground truth: '%s')",
        args.image_index,
        ground_truth,
    )

    # Build classifier
    classifier = ZeroShotClassifier(
        model_name=args.model,
        device=args.device,
    )

    # Classify against all 100 CIFAR-100 classes
    predictions = classifier.classify_image(
        image=image,
        labels=cifar100.classes,
        prompt_template="a photo of a {}",
        top_k=args.top_k,
    )

    # Print results
    print(f"\nGround truth: {ground_truth}")
    print(f"\nTop-{len(predictions)} predictions:\n")
    for pred in predictions:
        marker = " <--" if pred.label == ground_truth else ""
        print(f"  {pred.label:>16s}: {pred.score * 100:6.2f}%{marker}")
    print()


if __name__ == "__main__":
    main()
