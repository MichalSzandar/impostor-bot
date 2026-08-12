"""Terminal chat with the fine-tuned persona model.

Loads the 4-bit base model and attaches the LoRA adapter, then holds a conversation. The
--base-only flag skips the adapter, which is the point of comparison: the untuned model
replies like a polite assistant, and the difference is the whole result of the project.

Usage:
    python -m src.chat --adapter checkpoints/run1
    python -m src.chat --base-only
    python -m src.chat --adapter checkpoints/run1 --temperature 0.9

Commands inside the session:
    /reset          clear the conversation history
    /system <text>  set a system prompt (empty to clear)
    /temp <float>   change sampling temperature
    /history        show the current context
    /save <file>    write the transcript to a file
    /help           list commands
    /quit           exit
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
)

MODEL_PATH = "/home/micha-szandarowski/Dokumenty/Projekty/ml/Bielik-1.5B-v3.0-Instruct"

# Context budget for the rolling history. The base model supports far more, but keeping this
# near the training distribution (contexts were capped at 380 tokens by build_dataset) means
# the model sees conversations shaped like the ones it was fine-tuned on.
MAX_HISTORY_TOKENS = 512

# Room for the reply itself. Messenger turns are short — the training data's median is 4 words
# — so a large budget mostly gives the model room to ramble out of character.
MAX_NEW_TOKENS = 200


def load(model_path: str, adapter: str | None):
    """Load the quantised base model, optionally with a LoRA adapter attached.

    Args:
        model_path: Path or HuggingFace id of the base model.
        adapter: Adapter directory, or None to run the untuned base.

    Returns:
        A (model, tokenizer) tuple in eval mode.
    """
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
        from peft import PeftModel  # pylint: disable=import-outside-toplevel

        model = PeftModel.from_pretrained(model, adapter)

    # The tokenizer is saved alongside the adapter by train_qlora, so prefer that copy —
    # it carries any chat-template or special-token changes made during training.
    tokenizer_source = (
        adapter if adapter and Path(adapter, "tokenizer.json").exists() else model_path
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    # Left padding is correct for generation: the reply continues from the rightmost token.
    tokenizer.padding_side = "left"

    model.eval()
    return model, tokenizer


def trim_history(history: list[dict], tokenizer, budget: int) -> list[dict]:
    """Drop the oldest turns until the history fits the token budget.

    Trimming from the front rather than truncating the tokenised sequence keeps whole turns
    intact — a half-truncated turn is off-distribution and tends to produce confused replies.

    Args:
        history: Conversation so far, oldest first. May start with a system message.
        tokenizer: Used to measure length.
        budget: Maximum tokens the history may occupy.

    Returns:
        The trimmed history. A leading system message is always preserved.
    """
    system = history[:1] if history and history[0]["role"] == "system" else []
    turns = history[len(system) :]

    while turns:
        ids = tokenizer.apply_chat_template(
            system + turns, add_generation_prompt=True, tokenize=True, return_dict=True
        )["input_ids"]
        if len(ids) <= budget:
            break
        # Drop the oldest turn. Two at a time would risk starting on an assistant turn,
        # so drop one and re-measure.
        turns = turns[1:]

    return system + turns


def generate(model, tokenizer, history: list[dict], temperature: float) -> str:
    """Stream one reply and return it.

    Args:
        model: The loaded model.
        tokenizer: Matching tokenizer.
        history: Conversation ending with a user turn.
        temperature: Sampling temperature.

    Returns:
        The generated reply, without special tokens.
    """
    enc = tokenizer.apply_chat_template(
        history,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    prompt_len = enc["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            # Messenger style is repetitive by nature ("xd", "no", "ta"), so a heavy penalty
            # would suppress genuine style. This is a light touch against degenerate loops.
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            streamer=streamer,
        )

    return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()


def save_transcript(history: list[dict], path: Path) -> None:
    """Write the conversation to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def cmd_reset(_argument: str, state: dict) -> None:
    """Clear the conversation, keeping any system prompt."""
    history = state["history"]
    state["history"] = history[:1] if history and history[0]["role"] == "system" else []
    print("  history cleared")


def cmd_system(argument: str, state: dict) -> None:
    """Set or clear the system prompt."""
    state["history"] = [m for m in state["history"] if m["role"] != "system"]
    if argument:
        state["history"].insert(0, {"role": "system", "content": argument})
        print(f"  system prompt set: {argument}")
    else:
        print("  system prompt cleared")


def cmd_temp(argument: str, state: dict) -> None:
    """Change the sampling temperature."""
    try:
        state["temperature"] = float(argument)
        print(f"  temperature = {state['temperature']}")
    except ValueError:
        print(f"  not a number: {argument!r}")


def cmd_history(_argument: str, state: dict) -> None:
    """Print the context the model currently sees."""
    if not state["history"]:
        print("  (empty)")
    for message in state["history"]:
        print(f"  [{message['role']}] {message['content']}")


def cmd_save(argument: str, state: dict) -> None:
    """Write the transcript to a file."""
    path = Path(argument or f"transcript-{datetime.now():%Y%m%d-%H%M%S}.json")
    save_transcript(state["history"], path)
    print(f"  saved to {path}")


def cmd_help(_argument: str, _state: dict) -> None:
    """List the available commands."""
    print(__doc__.split("Commands inside the session:")[1])


COMMANDS = {
    "reset": cmd_reset,
    "system": cmd_system,
    "temp": cmd_temp,
    "history": cmd_history,
    "save": cmd_save,
    "help": cmd_help,
}


def handle_command(line: str, state: dict) -> bool:
    """Dispatch a /command.

    Args:
        line: The raw input line, starting with '/'.
        state: Mutable session state — history and temperature.

    Returns:
        True to continue the session, False to quit.
    """
    command, _, argument = line[1:].partition(" ")

    if command in ("quit", "exit", "q"):
        return False

    handler = COMMANDS.get(command)
    if handler is None:
        print(f"  unknown command: /{command}  (try /help)")
    else:
        handler(argument.strip(), state)

    return True


def main() -> None:
    """Run the interactive chat loop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_PATH, help="Base model path or id")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory")
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="Ignore the adapter and run the untuned base model, for comparison",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--system", default=None, help="Optional system prompt")
    args = parser.parse_args()

    adapter = None if args.base_only else args.adapter
    if not args.base_only and not adapter:
        parser.error("pass --adapter <dir>, or --base-only to run the untuned model")

    print(
        f"Loading {'base model only' if adapter is None else f'base + adapter {adapter}'} ..."
    )
    model, tokenizer = load(args.model, adapter)
    print(f"VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print("Type /help for commands, /quit to exit.\n")

    state = {
        "history": [{"role": "system", "content": args.system}] if args.system else [],
        "temperature": args.temperature,
    }

    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        if line.startswith("/"):
            if not handle_command(line, state):
                break
            continue

        state["history"].append({"role": "user", "content": line})
        state["history"] = trim_history(state["history"], tokenizer, MAX_HISTORY_TOKENS)

        print("bot> ", end="", flush=True)
        try:
            reply = generate(model, tokenizer, state["history"], state["temperature"])
        except KeyboardInterrupt:
            # Ctrl-C during generation abandons this reply rather than killing the session.
            print("\n  (interrupted)")
            state["history"].pop()
            continue

        state["history"].append({"role": "assistant", "content": reply})

    print("bye")


if __name__ == "__main__":
    sys.exit(main())
