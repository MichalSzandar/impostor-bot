"""Parse a Facebook 'Download Your Information' export into a clean messages table.

Turns the raw export into one tidy row per usable message, with encoding repaired,
chronological ordering restored, and non-conversational noise removed.

This layer is deliberately "dumb": it does no turn merging, no session splitting and no
filtering of boring replies. Those are modelling decisions and belong in build_dataset.py,
so that a suspicious result can always be traced to either parsing or modelling, never both.

Usage:
    python -m src.parse_raw_data \
        --export data/raw/<export_dir> \
        --out data/processed/messages.parquet
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# Subfolders of `messages/` that contain conversation threads.
THREAD_FOLDERS = (
    "inbox",
    "archived_threads",
    "e2ee_cutover",
    "filtered_threads",
    "message_requests",
)

# Keys whose presence means the message carried media instead of text.
ATTACHMENT_KEYS = ("photos", "videos", "sticker", "audio_files", "gifs", "files")

ATTACHMENT_TOKENS = {
    "photos": "<photo>",
    "videos": "<video>",
    "sticker": "<sticker>",
    "audio_files": "<audio>",
    "gifs": "<gif>",
    "files": "<file>",
}

SYSTEM_PATTERNS = [
    r"^Ta ankieta nie jest ju[żz] dost[ępe]pna\.?$",
    r"^.{0,60} (utworzy[łl]|zaktualizowa[łl])a? ankiet",
    r"^.{0,60} opu[śs]ci[łl]a? grup",
    r"^Opu[śs]ci[łl]e[śs]\(a[śs]\) grup",
    r"po[łl][ąa]czeni na Messengerze",
    r"now connected on Messenger",
    r"^.{0,60} wys[łl]a[łl]a? za[łl][ąa]cznik",
    r"sent an attachment\.?$",
    r"^.{0,60} (doda[łl]|usun[ąa][łl])a? .{0,60} (do|z) grupy",
    r"^.{0,60} do[łl][ąa]czy[łl]a? do grupy",
    r"^.{0,60} zmieni[łl]a? nazw[ęe] grupy",
    r"named the group",
    # Video/voice call notices. These carry no call_duration key, so unlike actual calls they
    # can only be caught by text. Requiring a call verb immediately before "rozmow" keeps real
    # messages about conversations ("Mam rozmowę o staż") out of the filter.
    r"^(.{0,60} )?(do[łl][ąa]czy|rozpocz|zako[ńn]czy|opu[śs]ci)[a-ząćęłńóśźż]* (do )?rozmow",
    r"(joined|started|ended) the (video )?(call|chat)",
    r"^.{0,60} zareagowa[łl]a? .{1,4} na Tw",
]
SYSTEM_RE = re.compile("|".join(SYSTEM_PATTERNS), re.IGNORECASE)


def fix_mojibake(text: str | None) -> str | None:
    """Repair Meta's latin-1/UTF-8 double-encoding.

    The export writes each byte of a string's UTF-8 representation as a separate latin-1
    codepoint, so 'Cześć' is stored as 'CzeÅÄ'. Encoding back to latin-1 recovers the
    original bytes; decoding those as UTF-8 recovers the text.

    Safe and idempotent. Text that is already correct contains codepoints above U+00FF and
    fails the latin-1 encode; text whose bytes are not valid UTF-8 fails the decode. Both
    cases return the input unchanged, so this can be applied unconditionally.

    Args:
        text: A possibly mojibake-encoded string, or None.

    Returns:
        The repaired string, or the input unchanged if it was not mojibake.
    """
    if not text:
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def classify_message(message: dict, content: str | None) -> str:
    """Decide what kind of message this is.

    This export has no `type` field, so classification relies on structural signals
    (which keys are present) wherever possible, falling back to text patterns only for
    system notices that carry no distinguishing key.

    Args:
        message: One raw message dict from the export.
        content: The message's content, already mojibake-repaired.

    Returns:
        One of 'text', 'attachment', 'unsent', 'call', 'system', 'empty'.
    """
    # `is_unsent` is only present at all when it is True.
    if message.get("is_unsent", False):
        return "unsent"

    # Calls have no `type` field here, but do carry a duration.
    if "call_duration" in message:
        return "call"

    if content:
        return "system" if SYSTEM_RE.search(content) else "text"

    if any(key in message for key in ATTACHMENT_KEYS):
        return "attachment"

    # No content, no attachment, no duration: structural noise.
    return "empty"


def attachment_token(message: dict) -> str:
    """Return the placeholder token for an attachment-only message."""
    for key, token in ATTACHMENT_TOKENS.items():
        if key in message:
            return token
    return "<attachment>"


def parse_single_chunk(file_path: Path) -> tuple[list[dict], dict]:
    """Load one message_N.json file.

    Returns raw dicts rather than a DataFrame: a thread can span many chunks, and building
    then concatenating a DataFrame per chunk is far slower than building one per thread.

    Args:
        file_path: Path to a message_*.json file.

    Returns:
        A (messages, thread_metadata) tuple. Thread metadata (participants, title, ...) is
        duplicated in every chunk of a thread, so any one chunk can supply it.

    Raises:
        ValueError: If the file does not contain valid JSON.
    """
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {file_path}: {e}") from e

    return payload.get("messages", []), payload


def load_thread_chunks(thread_dir: Path, stats: Counter) -> tuple[list[dict], dict]:
    """Load and chronologically order every chunk belonging to one thread.

    Args:
        thread_dir: Directory containing this thread's message_*.json files.
        stats: Counter for bookkeeping; unreadable files are counted, not raised.

    Returns:
        A (messages, thread_metadata) tuple, messages sorted oldest-first.
    """
    raw_messages: list[dict] = []
    metadata: dict = {}

    for chunk_path in thread_dir.glob("message_*.json"):
        try:
            messages, payload = parse_single_chunk(chunk_path)
        except ValueError as e:
            print(f"  ! {e}", file=sys.stderr)
            stats["unreadable_files"] += 1
            continue
        raw_messages.extend(messages)
        metadata = metadata or payload

    # Chunks are stored newest-first, and glob order is arbitrary. Sorting on the timestamp
    # makes both facts irrelevant, and survives Meta changing either convention.
    raw_messages.sort(key=lambda m: m.get("timestamp_ms", 0))
    return raw_messages, metadata


def thread_fields(metadata: dict, thread_dir: Path, thread_folder: str) -> dict:
    """Derive the per-thread columns that every row in a thread shares.

    Args:
        metadata: Any one chunk's payload, which carries the thread-level keys.
        thread_dir: The thread's directory, used as a fallback title and for the id.
        thread_folder: Top-level folder the thread came from.

    Returns:
        A dict of thread-level column values.
    """
    participants = [
        fix_mojibake(p.get("name", "")) for p in metadata.get("participants", [])
    ]

    # `thread_type` is absent from this export, so it is derived from participant count.
    n_participants = len(participants)
    if n_participants == 2:
        thread_type = "Regular"
    elif n_participants > 2:
        thread_type = "RegularGroup"
    else:
        thread_type = "Unknown"

    return {
        "thread_id": f"{thread_folder}/{thread_dir.name}",
        "thread_title": fix_mojibake(metadata.get("title")) or thread_dir.name,
        "thread_folder": thread_folder,
        "thread_type": thread_type,
        "n_participants": n_participants,
    }


def message_text(
    message: dict, content: str | None, kind: str, keep_attachments: bool
) -> str | None:
    """Return the text to store for a message, or None if it should be dropped.

    Args:
        message: One raw message dict.
        content: Its mojibake-repaired content.
        kind: The result of classify_message.
        keep_attachments: Whether media-only messages become placeholder tokens.

    Returns:
        The text to store, or None if nothing usable remains.
    """
    if kind == "attachment":
        return attachment_token(message) if keep_attachments else None
    return content.strip() or None


def parse_single_thread(
    thread_dir: Path,
    thread_folder: str,
    keep_attachments: bool = True,
    stats: Counter | None = None,
) -> pd.DataFrame:
    """Parse every chunk of one conversation thread into a chronological DataFrame.

    Args:
        thread_dir: Directory containing this thread's message_*.json files.
        thread_folder: Which top-level folder the thread came from (inbox, archived_threads, ...).
        keep_attachments: Keep media-only messages as <photo>/<sticker> tokens rather than
            dropping them. Burst rhythm is part of conversational style, so this defaults on.
        stats: Optional counter for drop-reason bookkeeping.

    Returns:
        A DataFrame of surviving messages, sorted oldest-first. Empty if nothing survived.
    """
    stats = stats if stats is not None else Counter()

    raw_messages, metadata = load_thread_chunks(thread_dir, stats)
    if not raw_messages:
        return pd.DataFrame()

    fields = thread_fields(metadata, thread_dir, thread_folder)

    rows = []
    for message in raw_messages:
        stats["messages_seen"] += 1

        content = fix_mojibake(message.get("content"))
        kind = classify_message(message, content)

        if kind in ("unsent", "call", "system", "empty"):
            stats[f"dropped_{kind}"] += 1
            continue

        text = message_text(message, content, kind, keep_attachments)
        if text is None:
            stats[
                "dropped_attachment" if kind == "attachment" else "dropped_empty"
            ] += 1
            continue

        rows.append(
            {
                **fields,
                "sender": fix_mojibake(message.get("sender_name")) or "<unknown>",
                "timestamp_ms": message.get("timestamp_ms", 0),
                "text": text,
                "is_attachment": kind == "attachment",
            }
        )
        stats["kept"] += 1

    return pd.DataFrame(rows)


def find_thread_dirs(export_root: Path) -> list[tuple[str, Path]]:
    """Locate every conversation thread directory in the export.

    A thread directory is one containing message_*.json files. Checking for those files
    rather than for directory depth automatically skips the photos/, gifs/ and videos/
    subdirectories that sit alongside them.

    Args:
        export_root: Root of the extracted export.

    Returns:
        A list of (thread_folder, path) tuples.
    """
    found = []
    for messages_dir in export_root.rglob("messages"):
        if not messages_dir.is_dir():
            continue
        for folder in THREAD_FOLDERS:
            folder_path = messages_dir / folder
            if not folder_path.is_dir():
                continue
            for thread_dir in sorted(folder_path.iterdir()):
                if thread_dir.is_dir() and any(thread_dir.glob("message_*.json")):
                    found.append((folder, thread_dir))
    return found


def detect_me(df: pd.DataFrame) -> str:
    """Infer which participant owns the export.

    The account owner appears in every one of their own threads; nobody else does. Ranking
    senders by distinct thread count therefore identifies the owner unambiguously in
    practice, and a near-tie is a reliable signal that the inference should not be trusted.

    Args:
        df: Parsed messages, before is_me has been assigned.

    Returns:
        The account owner's display name.
    """
    per_thread = (
        df.groupby("sender")["thread_id"].nunique().sort_values(ascending=False)
    )
    if len(per_thread) > 1 and per_thread.iloc[0] < per_thread.iloc[1] * 1.5:
        print(
            f"  ! Ambiguous owner: {per_thread.index[0]!r} ({per_thread.iloc[0]} threads) vs "
            f"{per_thread.index[1]!r} ({per_thread.iloc[1]}). Pass --me to be sure.",
            file=sys.stderr,
        )
    return per_thread.index[0]


def parse_raw_data(
    export_root: Path,
    keep_attachments: bool = True,
) -> tuple[pd.DataFrame, Counter]:
    """Parse an entire Facebook export into a single clean messages table.

    Args:
        export_root: Root of the extracted export.
        keep_attachments: Keep media-only messages as placeholder tokens.

    Returns:
        A (DataFrame, stats) tuple.

    Raises:
        FileNotFoundError: If export_root is not a directory.
        ValueError: If no threads or no messages were found.
    """
    if not export_root.is_dir():
        raise FileNotFoundError(f"{export_root} is not a directory")

    thread_dirs = find_thread_dirs(export_root)
    if not thread_dirs:
        raise ValueError(
            f"No threads found under {export_root}. Point --export at the folder containing "
            "'your_facebook_activity/messages/', and check you exported JSON rather than HTML."
        )

    stats = Counter({"threads": len(thread_dirs)})
    frames = [
        parse_single_thread(thread_dir, folder, keep_attachments, stats)
        for folder, thread_dir in thread_dirs
    ]
    frames = [f for f in frames if not f.empty]

    if not frames:
        raise ValueError(f"Found {len(thread_dirs)} threads but no usable messages.")

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms")
    return df, stats


def verify(df: pd.DataFrame, stats: Counter) -> None:
    """Assert the invariants that must hold before this data is used for training."""
    residual = df["text"].str.contains(r"[ÃÅÄ][\x80-\xbf]", regex=True, na=False).sum()
    assert residual == 0, f"{residual} messages still look mojibake-encoded"

    ordered = df.groupby("thread_id")["timestamp_ms"].is_monotonic_increasing
    assert (
        ordered.all()
    ), f"Timestamps not ascending in: {list(ordered[~ordered].index[:5])}"

    dropped = sum(v for k, v in stats.items() if k.startswith("dropped_"))
    accounted = stats["kept"] + dropped
    assert (
        accounted == stats["messages_seen"]
    ), f"Message accounting mismatch: {accounted} classified vs {stats['messages_seen']} seen"

    # Only 1:1 threads carry a meaningful expectation here. In a group of 40 people your share
    # is legitimately small, so a corpus dominated by group chats would trip a naive global check.
    one_to_one = df[df["thread_type"] == "Regular"]
    if not one_to_one.empty:
        share = one_to_one["is_me"].mean()
        if not 0.3 <= share <= 0.7:
            print(
                f"  ! You account for {share:.1%} of messages in 1:1 threads, which is outside the "
                "expected range. Check that --me matches your display name in every thread.",
                file=sys.stderr,
            )


def main() -> None:
    """Parse an export from the command line and write the messages table to disk."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--export", type=Path, required=True, help="Extracted export root directory"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output .parquet path")
    parser.add_argument(
        "--me",
        type=str,
        default=None,
        help="Your display name (auto-detected if omitted)",
    )
    parser.add_argument(
        "--drop-attachments",
        action="store_true",
        help="Drop media-only messages instead of keeping <photo>/<sticker> tokens",
    )
    args = parser.parse_args()

    print(f"Reading export from {args.export} ...")
    df, stats = parse_raw_data(args.export, keep_attachments=not args.drop_attachments)

    me = args.me or detect_me(df)
    df["is_me"] = df["sender"] == me
    if not df["is_me"].any():
        raise SystemExit(f"No messages from {me!r}. Check the name and pass --me.")

    verify(df, stats)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    print(
        f"\nAccount owner: {me!r} ({'auto-detected' if not args.me else 'from --me'})"
    )
    print(f"\nThreads:  {stats['threads']}")
    print(f"Seen:     {stats['messages_seen']:,}")
    print(
        f"Kept:     {stats['kept']:,}  ({df.is_me.sum():,} yours, {(~df.is_me).sum():,} theirs)"
    )
    for key in sorted(k for k in stats if k.startswith("dropped_")):
        print(f"  {key:22s} {stats[key]:,}")
    print(f"\n1:1 threads:    {df[df.thread_type == 'Regular'].thread_id.nunique()}")
    print(f"Group threads:  {df[df.thread_type == 'RegularGroup'].thread_id.nunique()}")
    print(
        f"Date range:     {df.timestamp.min():%Y-%m-%d} .. {df.timestamp.max():%Y-%m-%d}"
    )
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
