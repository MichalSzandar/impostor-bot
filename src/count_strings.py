"""Count the most repeated strings in your parsed conversations.

Works off data/processed/messages.parquet, so it inherits the encoding repair and noise
filtering already done by parse_raw_data.py.

Scope to specific conversations with --path, which matches a substring of the thread id
(that is, "<folder>/<thread_dir>") or the thread title, case-insensitively.

Examples:
    # Whole corpus, most repeated messages
    python -m src.count_strings

    # One conversation, whatever you have open in the editor
    python -m src.count_strings --path pawelblacharski

    # Your own vocabulary in group chats
    python -m src.count_strings --path e2ee_cutover --mode word --me

    # Your catchphrases
    python -m src.count_strings --mode ngram -n 3 --me --top 30

    # What conversations are available
    python -m src.count_strings --list
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

DEFAULT_DATA = Path("data/processed/messages.parquet")

# Unicode-aware word tokenizer: keeps Polish diacritics, splits on everything else.
WORD_RE = re.compile(r"\w+", re.UNICODE)


def load(data_path: Path, path_filter: str | None, who: str) -> pd.DataFrame:
    """Load the messages table, optionally narrowed to some threads and one speaker."""
    if not data_path.exists():
        raise SystemExit(
            f"{data_path} not found. Run parse_raw_data.py first:\n"
            "  python -m src.parse_raw_data --export data/raw/<export> \\\n"
            "      --out data/processed/messages.parquet"
        )

    df = pd.read_parquet(data_path)

    if path_filter:
        mask = df["thread_id"].str.contains(path_filter, case=False, regex=False) | df[
            "thread_title"
        ].str.contains(path_filter, case=False, regex=False, na=False)
        df = df[mask]
        if df.empty:
            raise SystemExit(
                f"No threads match {path_filter!r}. Try --list to see what exists."
            )

    if who == "me":
        df = df[df["is_me"]]
    elif who == "them":
        df = df[~df["is_me"]]

    return df


def count_messages(texts: pd.Series, lowercase: bool, min_len: int) -> Counter:
    """Count whole messages that repeat verbatim."""
    if lowercase:
        texts = texts.str.lower()
    return Counter(t for t in texts if len(t) >= min_len)


def count_words(texts: pd.Series, lowercase: bool, min_len: int) -> Counter:
    """Count individual word occurrences."""
    counter: Counter = Counter()
    for text in texts:
        if lowercase:
            text = text.lower()
        counter.update(w for w in WORD_RE.findall(text) if len(w) >= min_len)
    return counter


def count_ngrams(texts: pd.Series, n: int, lowercase: bool, min_len: int) -> Counter:
    """Count word n-grams, without crossing message boundaries."""
    counter: Counter = Counter()
    for text in texts:
        if lowercase:
            text = text.lower()
        words = WORD_RE.findall(text)
        for i in range(len(words) - n + 1):
            gram = " ".join(words[i : i + n])
            if len(gram) >= min_len:
                counter[gram] += 1
    return counter


def list_threads(data_path: Path, top: int) -> None:
    """Print the biggest threads so you know what to pass to --path."""
    df = pd.read_parquet(data_path)
    summary = (
        df.groupby(["thread_id", "thread_title", "thread_type"])
        .size()
        .reset_index(name="messages")
        .sort_values("messages", ascending=False)
        .head(top)
    )
    width = max(len(t) for t in summary["thread_id"])
    print(f"{'thread_id':<{width}}  {'messages':>9}  type")
    for row in summary.itertuples():
        print(f"{row.thread_id:<{width}}  {row.messages:>9,}  {row.thread_type}")


def main() -> None:
    """Count and print the most repeated strings, per the command-line options."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA, help="Parsed messages parquet"
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="Only count threads whose id or title contains this substring",
    )
    parser.add_argument(
        "--mode",
        choices=("message", "word", "ngram"),
        default="message",
        help="Count whole messages, single words, or word n-grams",
    )
    parser.add_argument(
        "-n", type=int, default=2, help="n-gram size (with --mode ngram)"
    )
    parser.add_argument("--top", type=int, default=25, help="How many results to show")
    parser.add_argument(
        "--min-len", type=int, default=1, help="Ignore strings shorter than this"
    )
    parser.add_argument("--me", action="store_true", help="Only your messages")
    parser.add_argument(
        "--them", action="store_true", help="Only other people's messages"
    )
    parser.add_argument(
        "--case-sensitive", action="store_true", help="Do not lowercase before counting"
    )
    parser.add_argument(
        "--no-attachments", action="store_true", help="Exclude <photo>/<sticker> tokens"
    )
    parser.add_argument(
        "--list", action="store_true", help="List available threads and exit"
    )
    args = parser.parse_args()

    if args.list:
        list_threads(args.data, args.top)
        return

    who = "me" if args.me else "them" if args.them else "all"
    df = load(args.data, args.path, who)

    if args.no_attachments:
        df = df[~df["is_attachment"]]
    if df.empty:
        raise SystemExit("Nothing left to count after filtering.")

    lowercase = not args.case_sensitive
    if args.mode == "message":
        counts = count_messages(df["text"], lowercase, args.min_len)
        unit = "messages"
    elif args.mode == "word":
        counts = count_words(df["text"], lowercase, args.min_len)
        unit = "words"
    else:
        counts = count_ngrams(df["text"], args.n, lowercase, args.min_len)
        unit = f"{args.n}-grams"

    total = sum(counts.values())
    scope = args.path or "whole corpus"
    speaker = {"me": "you", "them": "others", "all": "everyone"}[who]

    print(
        f"{scope}  |  {speaker}  |  {len(df):,} messages  |  {total:,} {unit}, "
        f"{len(counts):,} distinct\n"
    )

    if not counts:
        return

    width = max(len(f"{c:,}") for _, c in counts.most_common(args.top))
    for value, count in counts.most_common(args.top):
        display = value if len(value) <= 70 else value[:67] + "..."
        display = display.replace("\n", " ⏎ ")
        print(f"  {count:>{width},}  {100 * count / total:5.2f}%  {display}")


if __name__ == "__main__":
    main()
