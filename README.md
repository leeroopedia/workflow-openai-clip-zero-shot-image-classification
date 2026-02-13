# CLIP Zero-Shot Image Classification

> Classify images into arbitrary text-described categories using OpenAI's CLIP — no training data required.

## Overview

### What is this?

This workflow lets you classify images into any set of categories you describe in plain text, without needing any labeled training examples. It uses [OpenAI's CLIP model](https://github.com/openai/CLIP), which was trained on 400 million image-text pairs and understands the relationship between visual content and natural language.

### Why use this?

Traditional image classifiers require collecting and labeling hundreds or thousands of examples for each category you want to recognize. This workflow eliminates that step entirely — you just describe your categories in words, and CLIP compares them against the image. This makes it possible to build image classification systems in minutes instead of days.

### When to use this?

Use this workflow when you need to:
- Classify images into categories you can describe in text
- Prototype a visual classification system quickly
- Recognize novel or unusual categories without collecting training data
- Build a classifier where the set of categories may change frequently

**Example use cases:**
- Content moderation: detect whether images contain "a photo of food", "a photo of a person", "a screenshot of text"
- Product categorization: sort product photos into types like "shoes", "electronics", "furniture"
- Medical image triage: preliminary sorting of images by description (not a substitute for expert diagnosis)
- Wildlife monitoring: identify species from camera trap images against a list of expected animals

---

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch 1.7.1+ (with optional CUDA support for GPU acceleration)
- ~2 GB disk space for the default model (ViT-B/32)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openai-clip-zero-shot-image-classification.git
cd workflow-openai-clip-zero-shot-image-classification
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

### Basic Usage

```bash
# Classify an image against custom labels
python scripts/classify.py --image photo.jpg --labels "dog" "cat" "bird" "fish"

# Use a labels file
python scripts/classify.py --image photo.jpg --labels-file examples/labels_animals.txt

# Run the CIFAR-100 demo (downloads test data automatically)
python scripts/classify_cifar100.py
```

### Python API

```python
from src.inference.classifier import ZeroShotClassifier

classifier = ZeroShotClassifier(model_name="ViT-B/32", device="auto")

predictions = classifier.classify(
    image_path="photo.jpg",
    labels=["dog", "cat", "bird", "fish"],
    top_k=3,
)

for pred in predictions:
    print(f"{pred.label}: {pred.score * 100:.2f}%")
```

---

## Project Structure

```
workflow-openai-clip-zero-shot-image-classification/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore
├── config/
│   └── default.yaml                   # Default configuration
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py                  # CLIP model loading & device setup
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── images.py                  # Image loading & preprocessing
│   │   └── text.py                    # Text tokenization for labels
│   └── inference/
│       ├── __init__.py
│       └── classifier.py              # ZeroShotClassifier (main API)
├── scripts/
│   ├── classify.py                    # CLI: classify any image
│   ├── classify_cifar100.py           # Demo: classify CIFAR-100 images
│   └── list_models.py                 # List available model variants
└── examples/
    ├── labels_animals.txt             # Example: animal class labels
    └── labels_vehicles.txt            # Example: vehicle class labels
```

**Why this structure?** This is an inference workflow, so the code is organized around the prediction pipeline: model loading (`src/models/`), input preprocessing (`src/preprocessing/`), and classification logic (`src/inference/`). Entry-point scripts live in `scripts/` to keep them separate from library code.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | CLIP model variant | `ViT-B/32` |
| `--device` | Compute device (`auto`, `cuda`, `cpu`) | `auto` |
| `--prompt-template` | Text template wrapping each label | `a photo of a {}` |
| `--top-k` | Number of top predictions to return | `5` |
| `--labels` | Space-separated candidate class names | — |
| `--labels-file` | Text file with one label per line | — |

### Available Models

| Model | Parameters | Input Resolution | Notes |
|-------|-----------|-----------------|-------|
| RN50 | 38M | 224 | ResNet-50 backbone |
| RN101 | 56M | 224 | ResNet-101 backbone |
| RN50x4 | 87M | 288 | 4x wider ResNet-50 |
| RN50x16 | 167M | 384 | 16x wider ResNet-50 |
| RN50x64 | 420M | 448 | 64x wider ResNet-50 |
| ViT-B/32 | 151M | 224 | Vision Transformer, patch 32 |
| ViT-B/16 | 150M | 224 | Vision Transformer, patch 16 |
| ViT-L/14 | 428M | 224 | Large Vision Transformer |
| ViT-L/14@336px | 428M | 336 | Large ViT at higher resolution |

List them programmatically:
```bash
python scripts/list_models.py
```

---

## Detailed Usage

### Step-by-Step Walkthrough

The workflow follows six steps:

1. **Environment Setup** — Install dependencies and verify PyTorch + device availability
2. **Model Loading** — Download and initialize a pretrained CLIP model
3. **Image Preprocessing** — Resize, center-crop, and normalize the input image
4. **Text Tokenization** — Convert class labels into BPE token sequences using a prompt template
5. **Feature Encoding** — Pass images through the vision encoder and text through the text encoder
6. **Similarity & Prediction** — Compute cosine similarity, apply softmax, and return ranked predictions

### Prompt Engineering

The prompt template significantly affects accuracy. Instead of bare labels like `"dog"`, wrapping them in a natural-language phrase like `"a photo of a dog"` aligns better with CLIP's training data.

```bash
# Default template
python scripts/classify.py --image cat.jpg --labels "cat" "dog" --prompt-template "a photo of a {}"

# For satellite imagery
python scripts/classify.py --image aerial.jpg --labels "forest" "urban" "water" --prompt-template "a satellite photo of {}"

# For artwork
python scripts/classify.py --image painting.jpg --labels "landscape" "portrait" "abstract" --prompt-template "a painting of {}"
```

### Using Labels Files

For large label sets, use a text file with one label per line:

```bash
python scripts/classify.py --image photo.jpg --labels-file examples/labels_animals.txt
```

Lines starting with `#` are treated as comments and ignored.

### Choosing a Model

- **ViT-B/32** (default): Best balance of speed and accuracy. Requires ~2 GB download, ~4 GB GPU VRAM.
- **ViT-L/14**: Highest accuracy. Requires ~8 GB GPU VRAM.
- **RN50**: Lighter alternative if GPU memory is limited.

```bash
python scripts/classify.py --image photo.jpg --labels "dog" "cat" --model ViT-L/14
```

---

## References

- [OpenAI CLIP Repository](https://github.com/openai/CLIP)
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (Radford et al., 2021)
- [CLIP Blog Post](https://openai.com/blog/clip/)
- [OpenCLIP](https://github.com/mlfoundations/open_clip) — Community-trained larger CLIP models

---

## License

This workflow builds on [OpenAI's CLIP](https://github.com/openai/CLIP), which is released under the [MIT License](https://github.com/openai/CLIP/blob/main/LICENSE).
