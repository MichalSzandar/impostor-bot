"""Perplexity of a model on held-out conversations, scored on my turns only.

The one rigorous number in this project's evaluation. Run it once on the base model to get a
baseline, then again with --adapter after fine-tuning; the comparison is what shows the
adapter learned something rather than merely producing plausible Polish.

Loss is masked to the final assistant turn, matching how the model is trained. Scoring the
prompt too would mix in how well the model predicts the *other* person, which is not the
thing being measured.

Usage:
    python -m eval.perplexity --model <base_model_path>
    python -m eval.perplexity --model <base_model_path> --adapter checkpoints/<run>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


def load_model(model_path: str, adapter: str | None):
    """Load the base model in 4-bit, optionally with a LoRA adapter attached."""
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

    if adapter:
        model = PeftModel.from_pretrained(model, adapter)

    model.eval()
    return model


def score_example(
    model, tokenizer, messages: list[dict], max_len: int
) -> tuple[float, int] | None:
    """Score one conversation, counting only the final assistant turn.

    Args:
        model: The model to score with.
        tokenizer: Matching tokenizer.
        messages: One conversation in chat format, ending with my turn.
        max_len: Sequences longer than this are skipped rather than truncated — truncating
            would silently change what is being measured.

    Returns:
        A (summed negative log-likelihood, scored token count) tuple, or None if the
        example was skipped.
    """
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], add_generation_prompt=True, tokenize=True, return_dict=True
    )["input_ids"]
    full_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)[
        "input_ids"
    ]

    if len(full_ids) > max_len or len(full_ids) <= len(prompt_ids):
        return None

    ids = torch.tensor([full_ids], device=0)
    labels = ids.clone()
    labels[0, : len(prompt_ids)] = -100  # only my turn contributes

    with torch.no_grad():
        out = model(input_ids=ids, labels=labels)

    # loss is the mean over scored positions, so multiply back out to sum correctly
    # across examples of different lengths.
    n_scored = int((labels != -100).sum())
    return out.loss.item() * n_scored, n_scored


def score(
    model, tokenizer, examples: list[dict], max_len: int
) -> tuple[float, int, int]:
    """Return (total negative log-likelihood, scored tokens, skipped examples)."""
    total_nll = 0.0
    total_tokens = 0
    skipped = 0

    for n, example in enumerate(examples):
        scored = score_example(model, tokenizer, example["messages"], max_len)

        if scored is None:
            skipped += 1
            continue

        nll, tokens = scored
        total_nll += nll
        total_tokens += tokens

        if (n + 1) % 200 == 0:
            print(
                f"  {n + 1}/{len(examples)}  running ppl {math.exp(total_nll / total_tokens):.2f}"
            )

    return total_nll, total_tokens, skipped


def main() -> None:
    """Score a model on the validation set and report perplexity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Base model path or HuggingFace id"
    )
    parser.add_argument(
        "--adapter", default=None, help="LoRA adapter directory, if any"
    )
    parser.add_argument(
        "--val", type=Path, default=Path("data/processed/val.clean.jsonl")
    )
    parser.add_argument("--max-len", type=int, default=768)
    parser.add_argument(
        "--out", type=Path, default=None, help="Append the result to this JSON file"
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, args.adapter)

    with args.val.open(encoding="utf-8") as handle:
        examples = [json.loads(line) for line in handle]

    total_nll, total_tokens, skipped = score(model, tokenizer, examples, args.max_len)
    loss = total_nll / total_tokens
    perplexity = math.exp(loss)

    print()
    print(f"model           : {args.model}")
    print(f"adapter         : {args.adapter or '(none — base model)'}")
    print(
        f"examples scored : {len(examples) - skipped:,} (skipped {skipped} over {args.max_len})"
    )
    print(f"assistant tokens: {total_tokens:,}")
    print(f"loss            : {loss:.4f}")
    print(f"perplexity      : {perplexity:.2f}")

    if args.out:
        results = json.loads(args.out.read_text()) if args.out.exists() else []
        results.append(
            {
                "model": args.model,
                "adapter": args.adapter,
                "examples": len(examples) - skipped,
                "tokens": total_tokens,
                "loss": round(loss, 4),
                "perplexity": round(perplexity, 2),
            }
        )
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"\nAppended to {args.out}")


if __name__ == "__main__":
    main()
