"""Shared 4-bit model loading for training, evaluation and chat.

The quantisation config must be identical everywhere. Training against one config and
evaluating against another would shift results with no error and no obvious symptom, so it
lives in one place rather than being copied into each entry point.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig


def quantization_config() -> BitsAndBytesConfig:
    """The 4-bit NF4 configuration used by every stage of this project.

    NF4 places its 16 quantisation levels at the quantiles of a normal distribution, which is
    roughly how trained weights are shaped. Double quantisation compresses the per-block scale
    constants as well. Arithmetic still happens in bfloat16 — only storage is 4-bit.

    Returns:
        The shared BitsAndBytesConfig.
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_quantized_model(model_path: str, adapter: str | None = None):
    """Load the base model in 4-bit, optionally attaching a LoRA adapter.

    Args:
        model_path: Path or HuggingFace id of the base model.
        adapter: Adapter directory to attach, or None for the bare base model. Training
            passes None here and attaches freshly initialised adapters itself.

    Returns:
        The loaded model. Callers are responsible for calling .eval() when doing inference.
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quantization_config(),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )

    if adapter:
        from peft import PeftModel  # pylint: disable=import-outside-toplevel

        model = PeftModel.from_pretrained(model, adapter)

    return model
