"""QLoRA fine-tune of a Polish base model on my conversation history.

The base model is quantised to 4-bit and frozen; only small low-rank adapter matrices are
trained. This is what makes the project fit on a 4 GB laptop GPU: full fine-tuning of even a
1.5B model needs far more, while a 4-bit base plus LoRA leaves most of the card free.

Measured context (see eval/baseline.json and the notebooks):

    base model        Bielik-1.5B-v3.0-Instruct, Llama arch, ChatML template
    VRAM (inference)  0.92 GB weights of 3.68 GB available
    training data     6,907 examples / 886 validation, split by thread
    tokenizer         3.27 chars per token on this corpus
    BASELINE          val perplexity 38.11 on the untuned model — the number to beat

Usage:
    python -m src.finetune.train_qlora --out checkpoints/run1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import peft
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# --- Configuration ------------------------------------------------------------------------

MODEL_PATH = "/home/micha-szandarowski/Dokumenty/Projekty/ml/Bielik-1.5B-v3.0-Instruct"

# The .clean files are the PII-scrubbed ones. The unscrubbed originals sit beside them and
# training on those by accident would bake real names and phone numbers into the adapter.
TRAIN_FILE = Path("data/processed/train.clean.jsonl")
VAL_FILE = Path("data/processed/val.clean.jsonl")

# Measured: at 512 tokens 26.4% of examples truncate, at 768 only 0.01%. The plan assumed 512
# before the real tokenizer was available; 768 costs little given the VRAM headroom, but
# confirm actual usage during the first 50 steps before trusting it.
MAX_LENGTH = 768

# Confirmed present in this checkpoint by reading the safetensors keys. Targeting attention
# and MLP projections together is the standard QLoRA recipe; attention-only trains fewer
# parameters but adapts style noticeably less.
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# Batch of 1 with 16 accumulation steps: the effective batch is 16, but only one sequence is
# ever resident, which is what keeps activations inside 4 GB.
PER_DEVICE_BATCH = 1
GRAD_ACCUM = 16
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
WARMUP_RATIO = 0.03

# 6,907 examples / effective batch 16 ≈ 430 steps per epoch. Evaluate often enough to catch
# the overfitting turn: with a dataset this small, val loss is expected to bottom out and
# start rising partway through, and the best checkpoint is at that minimum rather than at
# the end of training.
EVAL_STEPS = 100
SAVE_STEPS = 100


# --- Pipeline -------------------------------------------------------------------------------


def load_model_and_tokenizer(model_path: str):
    """Load the base model quantised to 4-bit, with LoRA adapters attached.

    Args:
        model_path: Path or HuggingFace id of the base model.

    Returns:
        A (model, tokenizer) tuple, model ready for training.
    """
    # Storage is 4-bit NF4; arithmetic still happens in bfloat16, which the RTX 3050 (Ampere)
    # supports natively. Double quantisation compresses the per-block scale constants too.
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )

    # Casts layer norms to fp32 and makes the inputs require grad so gradients can reach the
    # adapters through the frozen quantised layers. Skipping this is a common cause of NaN
    # loss. Must run BEFORE get_peft_model, or the preparation walks over the adapters too.
    model = peft.prepare_model_for_kbit_training(model)

    lora_config = peft.LoraConfig(
        task_type=peft.TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )
    model = peft.get_peft_model(model, lora_config)
    # Expect roughly 1.3% trainable. 100% means the adapters did not attach.
    model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # Defaults to "left", which is correct for generation and wrong for training.
    tokenizer.padding_side = "right"

    return model, tokenizer


def load_datasets(train_file: Path, val_file: Path):
    """Load the SFT examples in a format TRL will mask correctly.

    IMPORTANT — this is the one non-obvious part of the whole script.

    TRL can compute loss on my turns only, which matters: training on the other person's
    turns teaches the model to imitate them too, diluting the persona. There are two ways to
    get that, and the obvious one does not work here.

      * `assistant_only_loss=True` requires the tokenizer's chat template to wrap assistant
        content in `{% generation %}` blocks so TRL can locate those spans. Bielik's template
        does NOT have them (verified), so this silently gives you nothing useful unless you
        first override the template.

      * `completion_only_loss` works on prompt-completion datasets and needs no template
        changes. Reshape each example from {"messages": [...]} into
        {"prompt": messages[:-1], "completion": messages[-1:]} and TRL masks the prompt.

    The second is the path of least resistance and maps exactly onto how build_dataset.py
    already structures the data: context is the prompt, my final turn is the completion.

    Args:
        train_file: Scrubbed training JSONL.
        val_file: Scrubbed validation JSONL.

    Returns:
        A (train_dataset, val_dataset) tuple of datasets.Dataset.
    """
    # load_dataset does not accept Path objects — it treats data_files as URLs and calls
    # urllib on them, which fails on a PosixPath. Convert explicitly.
    raw = load_dataset(
        "json",
        data_files={"train": str(train_file), "validation": str(val_file)},
    )

    def to_prompt_completion(example: dict) -> dict:
        """Split the conversation into the part the model reads and the part it must produce."""
        messages = example["messages"]
        # `completion` is a LIST of messages, not a bare message, even though it holds one.
        return {"prompt": messages[:-1], "completion": messages[-1:]}

    # Dropping the original columns is required, not cosmetic: TRL inspects the column names
    # to decide the dataset type, and a stray `messages` column makes it treat the rows as
    # conversational rather than prompt-completion — which silently disables prompt masking.
    prepared = raw.map(
        to_prompt_completion,
        remove_columns=raw["train"].column_names,
        desc="reshaping to prompt/completion",
    )

    return prepared["train"], prepared["validation"]


def build_trainer(model, tokenizer, train_dataset, val_dataset, out_dir: Path):
    """Assemble the SFTTrainer.

    Args:
        model: The PEFT-wrapped quantised model.
        tokenizer: Matching tokenizer.
        train_dataset: Training split.
        val_dataset: Validation split.
        out_dir: Where checkpoints and logs are written.

    Returns:
        A configured trl.SFTTrainer.
    """
    # gradient_checkpointing recomputes activations during the backward pass instead of
    # keeping them — roughly 30% slower per step, and what makes 768-token sequences fit.
    # completion_only_loss masks the prompt, so only my turn contributes to the gradient.
    config = SFTConfig(
        output_dir=str(out_dir),
        max_length=MAX_LENGTH,
        packing=False,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        bf16=True,
        max_grad_norm=1.0,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=10,
        report_to="tensorboard",
        completion_only_loss=True,
    )

    return SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )


def main() -> None:
    """Fine-tune and save the adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--train", type=Path, default=TRAIN_FILE)
    parser.add_argument("--val", type=Path, default=VAL_FILE)
    parser.add_argument("--out", type=Path, required=True, help="Checkpoint directory")
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.model)
    train_dataset, val_dataset = load_datasets(args.train, args.val)
    trainer = build_trainer(model, tokenizer, train_dataset, val_dataset, args.out)

    trainer.train()

    # On a PEFT model save_model writes the adapter only (~40 MB), not a copy of the base.
    # The tokenizer goes alongside it so chat.py can load a single directory.
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))

    print(f"\nAdapter saved to {args.out}")
    print("Compare against the baseline (38.11) with:")
    print(
        f"  python -m eval.perplexity --model {args.model} "
        f"--adapter {args.out} --out eval/baseline.json"
    )


if __name__ == "__main__":
    main()
