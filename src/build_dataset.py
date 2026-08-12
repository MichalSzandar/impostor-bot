"""Turn the parsed messages table into supervised fine-tuning examples.

Where parse_raw_data.py is deliberately dumb, this module is where the modelling decisions
live: what counts as a turn, where a conversation starts and ends, which targets are worth
training on, and how the data is split.

Every constant below was measured in notebooks/, not guessed. See:
  - notebooks/conversation_gaps.py      -> BURST_MERGE_WINDOW_S, SESSION_GAP_S
  - notebooks/boring_reply_problem.py   -> the decision not to downsample short replies

Usage:
    python -m src.build_dataset \
        --messages data/processed/messages.parquet \
        --out-dir data/processed
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

# --- Measured constants -------------------------------------------------------------------

# v1 trains on 1:1 conversations only. Group threads hold ~40k more pairs but need
# speaker-labelled context and represent a different conversational persona; that is v2.
SCOPE_THREAD_TYPE = "Regular"

# Same-sender gaps: median 7.5s, p75 15.9s. A 60s window merges 91% of burst-typed pairs,
# and coverage gains flatten past that.
BURST_MERGE_WINDOW_S = 60

# Pair count is nearly flat in this threshold (16,638 at 5min vs 17,747 at 24h), so it was
# chosen for session coherence instead: 4h gives a median of 12 messages per session.
SESSION_GAP_S = 4 * 3600

# Reply concentration is low (top-20 strings = 5.0% of output, 80% of messages appear exactly
# once), so the boring-reply collapse the plan anticipated does not apply. Only structurally
# useless targets are dropped; short replies are a genuine feature of the writing style.
MIN_TARGET_CHARS = 1

# seq_len is 512. Reserve room for the target and the chat template's own tokens.
MAX_CONTEXT_TOKENS = 380

# Polish tokenizes at roughly 2.5 characters per token under most subword vocabularies.
# pylint: disable=fixme
# TODO: replace this estimate with the real tokenizer once the base model is chosen —
# tokenizer(text, return_length=True) — because this is the number that decides truncation.
CHARS_PER_TOKEN = 2.5

VAL_PAIR_SHARE = 0.10

# Threads are shuffled before the validation split; a fixed seed keeps the split reproducible.
SPLIT_SEED = 42

# Placeholders emitted by parse_raw_data for media-only messages. As a whole target they
# carry no text to learn from; inside a longer message they are meaningful and kept.
ATTACHMENT_PLACEHOLDERS = frozenset(
    {"<photo>", "<video>", "<sticker>", "<audio>", "<gif>", "<file>", "<attachment>"}
)


# --- Pipeline stages ----------------------------------------------------------------------


def load_messages(path: Path) -> pd.DataFrame:
    """Load the parsed messages table and narrow it to the threads in scope.

    Args:
        path: Path to messages.parquet as written by parse_raw_data.py.

    Returns:
        Messages from in-scope threads, sorted by thread and timestamp.
    """
    df = pd.read_parquet(path)
    df = df[df["thread_type"] == SCOPE_THREAD_TYPE]
    return df.sort_values(["thread_id", "timestamp_ms"]).reset_index(drop=True)


def merge_bursts(
    df: pd.DataFrame, window_s: int = BURST_MERGE_WINDOW_S
) -> pd.DataFrame:
    """Collapse consecutive messages from the same sender into single turns.

    People send several messages while composing one thought. Those are one conversational
    turn, and treating them as separate turns produces training examples whose target is
    half a sentence.

    Must run BEFORE assign_sessions: merging changes the gap sequence, so sessionizing
    first would place boundaries differently.

    Args:
        df: In-scope messages, sorted by thread and timestamp.
        window_s: Maximum gap between two messages for them to belong to the same turn.

    Returns:
        One row per turn, with `text` holding the merged messages joined by newline and
        `timestamp_ms` taken from the FIRST message of the burst (that is when the turn
        started, which is what the following gap should be measured against).
    """
    grouped = df.groupby("thread_id", sort=False)
    same_sender = df["sender"].eq(grouped["sender"].shift())
    gap_s = grouped["timestamp_ms"].diff() / 1000
    starts_turn = ~same_sender | (gap_s > window_s) | gap_s.isna()
    df["turn_id"] = starts_turn.cumsum()

    return (
        df.groupby("turn_id", sort=False)
        .agg(
            thread_id=("thread_id", "first"),
            sender=("sender", "first"),
            is_me=("is_me", "first"),
            timestamp_ms=("timestamp_ms", "first"),
            text=("text", "\n".join),
        )
        .reset_index(drop=True)
    )


def assign_sessions(df: pd.DataFrame, gap_s: int = SESSION_GAP_S) -> pd.DataFrame:
    """Split each thread into conversation sessions.

    A reply three days later is not a response to what came before it. Sessions bound how
    far back context may be drawn.

    Args:
        df: Merged turns, sorted by thread and timestamp.
        gap_s: Gap above which a turn begins a new session.

    Returns:
        The input with a `session_id` column, unique across the whole frame.
    """

    grouped = df.groupby("thread_id", sort=False)
    gaps = grouped["timestamp_ms"].diff() / 1000
    starts_session = (gaps > gap_s) | gaps.isna()
    df["session_id"] = starts_session.cumsum()

    return df


def estimate_tokens(text: str) -> int:
    """Approximate the token count of a string from its length.

    Fallback for when no tokenizer is available. Measured against Bielik's tokenizer on this
    corpus, the true ratio is 3.27 chars/token, so this is accurate to roughly a quarter —
    good enough to bound a context, not good enough to trust near a hard sequence limit.
    Prefer passing a real tokenizer to build_examples.
    """
    return int(len(text) / CHARS_PER_TOKEN + 0.5)


def tokenizer_counter(model_path: str):
    """Build a token-counting function backed by a real tokenizer.

    Imported lazily so that the data pipeline does not require `transformers` to be
    installed when a rough estimate is good enough.

    Args:
        model_path: Path or HuggingFace id of the base model whose tokenizer to use.

    Returns:
        A callable with the same signature as estimate_tokens.
    """
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return count


def build_examples(df: pd.DataFrame, count_tokens=estimate_tokens) -> list[dict]:
    """Turn sessions into (context, target) supervised examples.

    Every turn of mine that is not the first in its session becomes one training example:
    the preceding turns are the context, my turn is what the model learns to produce.

    Args:
        df: Turns with session_id assigned.
        count_tokens: How to measure a turn's token cost. Defaults to the character-based
            estimate; pass tokenizer_counter(model_path) to use the real tokenizer, which
            matters because this is what decides where contexts get truncated.

    Returns:
        A list of dicts, each with `messages` in chat format plus the metadata needed for
        splitting and inspection (at minimum thread_id, so the split can be done by thread).
    """
    result: list[dict] = []

    for session_id, session in df.groupby("session_id", sort=False):
        turns = session.to_dict(orient="records")

        for i, turn in enumerate(turns):
            if not turn["is_me"] or i == 0:
                continue

            budget = MAX_CONTEXT_TOKENS
            context: list[dict] = []

            for prior_turn in reversed(turns[:i]):
                cost = count_tokens(prior_turn["text"])
                if cost > budget:
                    break
                context.append(prior_turn)
                budget -= cost

            if not context:
                continue

            context.reverse()

            # Chat format: what apply_chat_template consumes, and what makes assistant-only
            # loss masking possible during fine-tuning.
            messages = [
                {
                    "role": "assistant" if prior["is_me"] else "user",
                    "content": prior["text"],
                }
                for prior in context
            ]
            messages.append({"role": "assistant", "content": turn["text"]})

            result.append(
                {
                    "thread_id": turn["thread_id"],
                    "session_id": int(session_id),
                    "messages": messages,
                }
            )

    return result


def _is_emoji(char: str) -> bool:
    """Whether a character is an emoji or pictograph.

    Used to keep emoji-only replies, which are a genuine way I answer, while still dropping
    replies that are purely punctuation. Uses codepoint ranges rather than a dependency:
    the `emoji` package would be more precise but this only has to separate pictographs
    from punctuation.
    """
    code = ord(char)
    return (
        0x1F000
        <= code
        <= 0x1FAFF  # emoticons, pictographs, transport, symbols, extended-A
        or 0x2600 <= code <= 0x27BF  # misc symbols and dingbats
        or 0x2B00 <= code <= 0x2BFF  # arrows and geometric shapes
        or 0xFE0F == code  # variation selector-16, the emoji presentation marker
        or 0x1F1E6 <= code <= 0x1F1FF  # regional indicators (flags)
    )


def is_useless_target(text: str) -> bool:
    """Whether a target is structurally unusable as a training label.

    Note this is a much lighter filter than the plan originally called for. Short replies
    are NOT filtered: they are only 6.3% of messages at <=3 characters, and the top 20
    distinct strings account for 5.0% of output, so there is no collapse risk to mitigate.
    Removing them would make the model unnaturally verbose relative to how I actually write.

    Args:
        text: A candidate target turn.

    Returns:
        True if the example should be dropped.
    """

    stripped = text.strip()

    if len(stripped) < MIN_TARGET_CHARS:
        return True

    if stripped in ATTACHMENT_PLACEHOLDERS:
        return True

    # A bare link carries no style signal — there is nothing of mine in it to learn.
    if stripped.startswith(("http://", "https://")) and " " not in stripped:
        return True

    # Punctuation-only replies carry no signal, but emoji-only ones do: they are a real and
    # frequent way I reply. Anything that is neither alphanumeric nor emoji is dropped.
    if not any(c.isalnum() or _is_emoji(c) for c in stripped):
        return True

    return False


def filter_and_dedupe(examples: list[dict]) -> list[dict]:
    """Drop unusable examples and exact duplicates.

    Args:
        examples: Raw examples from build_examples.

    Returns:
        The surviving examples, order preserved.
    """
    kept: list[dict] = []
    seen: set[str] = set()
    dropped = Counter()

    # Build a new list rather than removing from the input: mutating a list while iterating
    # it skips elements, and list.remove is O(n) per call.
    for example in examples:
        target = example["messages"][-1]["content"]

        if is_useless_target(target):
            dropped["useless_target"] += 1
            continue

        # Deduplicate on the whole conversation, not the target alone. The same reply to
        # different contexts is real signal; the same reply to the same context is not.
        fingerprint = json.dumps(
            example["messages"], ensure_ascii=False, sort_keys=True
        )
        if fingerprint in seen:
            dropped["duplicate"] += 1
            continue

        seen.add(fingerprint)
        kept.append(example)

    for reason, count in dropped.most_common():
        print(f"  dropped {reason:18s} {count:,}")

    return kept


def split_by_thread(
    examples: list[dict], val_share: float = VAL_PAIR_SHARE
) -> tuple[list[dict], list[dict]]:
    """Hold out whole threads for validation.

    Splitting randomly would put near-duplicate contexts on both sides — consecutive
    examples from one session share most of their context — and produce a validation loss
    that looks good for the wrong reason.

    Args:
        examples: Filtered examples.
        val_share: Target share of EXAMPLES (not threads) to hold out.

    Returns:
        A (train, val) tuple with no thread appearing in both.

    """
    per_thread = Counter(example["thread_id"] for example in examples)
    target_size = len(examples) * val_share

    threads = sorted(per_thread)
    random.Random(SPLIT_SEED).shuffle(threads)

    val_threads: set[str] = set()
    running = 0
    for thread_id in threads:
        if running >= target_size:
            break
        val_threads.add(thread_id)
        running += per_thread[thread_id]

    train = [e for e in examples if e["thread_id"] not in val_threads]
    val = [e for e in examples if e["thread_id"] in val_threads]

    return train, val


def write_jsonl(examples: list[dict], path: Path) -> None:
    """Write examples one JSON object per line.

    Args:
        examples: Examples to write.
        path: Destination .jsonl path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def verify(train: list[dict], val: list[dict], count_tokens=estimate_tokens) -> None:
    """Assert the invariants that must hold before this data is trained on.

    Args:
        train: Training examples.
        val: Validation examples.

    Raises:
        AssertionError: If any invariant is violated.
    """
    assert train and val, "one of the splits is empty"

    # Leakage. Easy to get subtly wrong and nearly invisible afterwards: a thread on both
    # sides makes validation loss look good for the wrong reason.
    train_threads = {e["thread_id"] for e in train}
    val_threads = {e["thread_id"] for e in val}
    overlap = train_threads & val_threads
    assert (
        not overlap
    ), f"{len(overlap)} threads appear in both splits: {sorted(overlap)[:3]}"

    everything = train + val

    for example in everything:
        messages = example["messages"]
        assert len(messages) >= 2, "example has no context"
        assert messages[-1]["role"] == "assistant", "example does not end with my turn"
        assert all(
            m["content"].strip() for m in messages
        ), "example contains an empty turn"

    # Context should respect the budget. Checked loosely, since count_tokens may be the
    # character estimate: this catches runaway contexts, not off-by-a-few overshoots.
    worst = max(
        sum(count_tokens(m["content"]) for m in e["messages"][:-1]) for e in everything
    )
    assert (
        worst <= MAX_CONTEXT_TOKENS * 1.5
    ), f"context of ~{worst} tokens far exceeds the budget"

    share = len(val) / len(everything)
    assert (
        0.5 * VAL_PAIR_SHARE <= share <= 2 * VAL_PAIR_SHARE
    ), f"validation split is {share:.1%}, far from the {VAL_PAIR_SHARE:.0%} target"

    # The parser guarantees this, but the pipeline is long enough to be worth re-checking.
    residual = sum(
        1
        for e in everything
        for m in e["messages"]
        if re.search(r"[ÃÅÄ][\x80-\xbf]", m["content"])
    )
    assert residual == 0, f"{residual} turns still look mojibake-encoded"


def main() -> None:
    """Build the SFT dataset from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--messages", type=Path, default=Path("data/processed/messages.parquet")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Base model path/id whose tokenizer bounds context length. Strongly preferred: "
        "the character estimate is off by ~24% on Polish, which shifts where contexts "
        "are truncated. Falls back to the estimate when omitted.",
    )
    args = parser.parse_args()

    count_tokens = estimate_tokens
    if args.tokenizer:
        count_tokens = tokenizer_counter(args.tokenizer)
        print(f"counting tokens with {args.tokenizer}\n")

    messages = load_messages(args.messages)
    turns = merge_bursts(messages)
    turns = assign_sessions(turns)

    print(f"messages : {len(messages):,}")
    print(f"turns    : {len(turns):,}")
    print(f"sessions : {turns['session_id'].nunique():,}")
    print(f"threads  : {turns['thread_id'].nunique():,}")
    print()

    raw = build_examples(turns, count_tokens=count_tokens)
    print(f"examples built  : {len(raw):,}")
    examples = filter_and_dedupe(raw)
    print(f"examples kept   : {len(examples):,}  ({len(examples) / len(raw):.1%})")

    train, val = split_by_thread(examples)
    verify(train, val, count_tokens=count_tokens)

    write_jsonl(train, args.out_dir / "train.jsonl")
    write_jsonl(val, args.out_dir / "val.jsonl")

    context_turns = [len(e["messages"]) - 1 for e in examples]
    print()
    print(
        f"train : {len(train):,} examples over {len({e['thread_id'] for e in train}):,} threads"
    )
    print(
        f"val   : {len(val):,} examples over {len({e['thread_id'] for e in val}):,} threads"
    )
    print(f"median context: {sorted(context_turns)[len(context_turns) // 2]} turns")
    print()
    print(f"Wrote {args.out_dir / 'train.jsonl'} and {args.out_dir / 'val.jsonl'}")


if __name__ == "__main__":
    main()
