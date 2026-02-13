"""
Text tokenization for CLIP zero-shot classification.

Converts class labels into tokenized text prompts using BPE encoding
with the CLIP tokenizer.
"""

import logging
from typing import List

import clip
import torch

logger = logging.getLogger(__name__)


def tokenize_labels(
    labels: List[str],
    prompt_template: str = "a photo of a {}",
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Tokenize class labels into CLIP text tokens.

    Each label is formatted through the prompt template and then
    tokenized using CLIP's BPE tokenizer. Tokens are padded/truncated
    to the fixed context length of 77.

    Args:
        labels: List of class name strings (e.g. ``["dog", "cat", "car"]``).
        prompt_template: A format string with ``{}`` as a placeholder for
            the class name. Using a natural-language prompt like
            ``"a photo of a {}"`` improves zero-shot accuracy over bare labels.
        device: Target device for the output tensor.

    Returns:
        A tensor of shape ``[N, 77]`` containing BPE token IDs,
        where N is the number of labels.

    Example:
        >>> tokens = tokenize_labels(["dog", "cat"], device=torch.device("cpu"))
        >>> tokens.shape
        torch.Size([2, 77])
    """
    prompts = [prompt_template.format(label) for label in labels]
    logger.debug("Tokenizing %d labels with template '%s'", len(labels), prompt_template)

    text_tokens = clip.tokenize(prompts, truncate=True).to(device)
    logger.debug("Tokenized text tensor shape: %s", text_tokens.shape)

    return text_tokens
