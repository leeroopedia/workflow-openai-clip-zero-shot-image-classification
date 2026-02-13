#!/usr/bin/env python3
"""
Zero-shot image classification with CLIP.

Classify an image against arbitrary text-described categories using
OpenAI's CLIP model. No task-specific training data is required.

Usage:
    python scripts/classify.py --image photo.jpg --labels "dog" "cat" "car"
    python scripts/classify.py --image photo.jpg --labels "dog" "cat" --model ViT-L/14
    python scripts/classify.py --image photo.jpg --labels-file labels.txt
    python scripts/classify.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.classifier import ZeroShotClassifier

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input image file.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs="+",
        help="Candidate class labels (space-separated).",
    )
    parser.add_argument(
        "--labels-file",
        type=str,
        default=None,
        help="Path to a text file with one label per line.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ViT-B/32",
        help="CLIP model variant (default: ViT-B/32). "
        "Options: RN50, RN101, RN50x4, RN50x16, RN50x64, "
        "ViT-B/32, ViT-B/16, ViT-L/14, ViT-L/14@336px",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help='Device to run on: "auto", "cuda", or "cpu" (default: auto).',
    )
    parser.add_argument(
        "--prompt-template",
        type=str,
        default="a photo of a {}",
        help='Prompt template with {} placeholder (default: "a photo of a {}").',
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top predictions to display (default: 5).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def load_labels_from_file(path: str) -> list:
    """Read labels from a text file, one per line."""
    labels = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                labels.append(line)
    return labels


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    # Resolve labels
    if args.labels:
        labels = args.labels
    elif args.labels_file:
        labels = load_labels_from_file(args.labels_file)
    else:
        logger.error("Provide either --labels or --labels-file.")
        sys.exit(1)

    if len(labels) < 2:
        logger.error("At least 2 labels are required for classification.")
        sys.exit(1)

    logger.info("Image: %s", args.image)
    logger.info("Labels (%d): %s", len(labels), labels)
    logger.info("Model: %s", args.model)

    # Build classifier and run
    classifier = ZeroShotClassifier(
        model_name=args.model,
        device=args.device,
    )

    predictions = classifier.classify(
        image_path=args.image,
        labels=labels,
        prompt_template=args.prompt_template,
        top_k=args.top_k,
    )

    # Print results
    print(f"\nTop-{len(predictions)} predictions:\n")
    for pred in predictions:
        print(f"  {pred.label:>24s}: {pred.score * 100:6.2f}%")
    print()


if __name__ == "__main__":
    main()
