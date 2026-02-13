#!/usr/bin/env python3
"""
List all available pretrained CLIP model variants.

Usage:
    python scripts/list_models.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import available_models


def main() -> None:
    models = available_models()
    print(f"Available CLIP models ({len(models)}):\n")
    for name in models:
        print(f"  - {name}")
    print()


if __name__ == "__main__":
    main()
