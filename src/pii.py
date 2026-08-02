"""Remove personally identifiable information from the training data.

The corpus contains other people's private messages. Two things follow from that: the model
will memorise and can reproduce whatever is left in (a small model trained repeatedly on
~8k examples memorises freely), and any sample output shared publicly leaks it.

Two separate jobs, deliberately kept apart:

  1. Redaction     — phone numbers, emails, addresses -> placeholders. Pattern matching.
  2. Pseudonymity  — real names -> stable fake names. Requires a consistent mapping.

Measured in the current dataset (92,431 turns across train + val):

    email               5 hits
    phone (9-digit)    68 hits      <- some are false positives, see NOTE below
    street address     17 hits
    postal code         1 hit
    IBAN / PESEL        0 hits
    contact first names appearing in message text: 49 distinct

NOTE on false positives: a bare 9-digit number is not necessarily a phone number. Dates,
order numbers and scores all match. Over-redacting damages the training data; under-redacting
leaks. Inspect the matches before trusting the pattern.

Usage:
    python -m src.pii --in data/processed/train.jsonl --out data/processed/train.clean.jsonl
    python -m src.pii --audit data/processed/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from functools import lru_cache
from itertools import cycle
from pathlib import Path

import pandas as pd

# --- What to redact -----------------------------------------------------------------------

REDACTION_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"), "<email>"),
    (
        re.compile(r"\b(?:PL)?\s*\d{2}\s*\d{4}\s*\d{4}\s*\d{4}\s*\d{4}\s*\d{4}\b"),
        "<iban>",
    ),
    (re.compile(r"\b\d{11}\b"), "<pesel>"),
    (re.compile(r"\b\d{2}-\d{3}\b"), "<postcode>"),
    (re.compile(r"\b(?:\+48\s*)?\d{3}[-\s]?\d{3}[-\s]?\d{3}\b"), "<phone>"),
    (
        re.compile(
            r"\b(?:ul\.|ulica|al\.|os\.)\s+[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+"
            r"(?:\s+[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+)*(?:\s+\d+[a-zA-Z]?)?\b"
        ),
        "<address>",
    ),
]

PSEUDONYM_FIRST_NAMES = tuple("""
    Adam Adrian Agata Agnieszka Aleksander Alicja Alina Amelia Andrzej Aneta Anna Antoni
    Artur Barbara Bartosz Beata Blanka Bogdan Bożena Cezary Dagmara Damian Daniel Danuta
    Dariusz Dawid Dominik Dorota Edyta Elżbieta Emil Emilia Ewa Ewelina Filip Franciszek
    Gabriela Grażyna Grzegorz Halina Hanna Helena Hubert Igor Ilona Irena Iwona Izabela
    Jacek Jadwiga Jagoda Jakub Jan Janina Jarosław Jerzy Joanna Jolanta Julia Julian
    Justyna Kacper Kamil Kamila Karol Karolina Katarzyna Kinga Klaudia Konrad Kornelia
    Krystyna Krzysztof Lech Lena Leszek Lidia Liliana Ludwik Łucja Łukasz Maciej Magdalena
    Maja Maksymilian Malwina Marcin Marek Maria Mariusz Marta Martyna Mateusz Michalina
    Mikołaj Milena Mirosław Monika Nadia Natalia Nikodem Norbert Olga Oliwia Patryk Paulina
    Paweł Piotr Przemysław Rafał Regina Renata Robert Roman Ryszard Sandra Sebastian
    Sławomir Stanisław Stefan Sylwia Szymon Tadeusz Teresa Tomasz Urszula Wanda Weronika
    Wiktor Wiktoria Wioletta Witold Władysław Wojciech Zbigniew Zofia Zuzanna Żaneta
    """.split())

PSEUDONYM_SURNAMES = tuple("""
    Nowak Kowalski Wiśniewski Wójcik Kowalczyk Kamiński Lewandowski Zieliński Szymański
    Woźniak Dąbrowski Kozłowski Jankowski Mazur Kwiatkowski Krawczyk Piotrowski Grabowski
    Nowakowski Pawłowski Michalski Nowicki Adamczyk Dudek Zając Wieczorek Jabłoński Król
    Majewski Olszewski Jaworski Wróbel Malinowski Pawlak Witkowski Walczak Stępień Górski
    Rutkowski Michalak Sikora Ostrowski Baran Duda Szewczyk Tomaszewski Pietrzak Marciniak
    Wróblewski Zalewski Jakubowski Jasiński Zawadzki Sadowski Chmielewski Włodarczyk
    Borkowski Czarnecki Sawicki Sokołowski Urbański Kubiak Maciejewski Szczepański
    Kucharski Wilk Kalinowski Mazurek Wysocki Adamski Kaźmierczak Wasilewski Sobczak
    Czerwiński Głowacki Zakrzewski Kołodziej Sikorski Krupa Ziółkowski Baranowski
    Laskowski Brzeziński Makowski Ratajczak Górecki Przybylski Borowski Konieczny
    Kaczmarek Kaczmarczyk Leszczyński Cieślak Jarosz Bielecki Czajkowski
    """.split())

PSEUDONYM_SEED = 1337


# --- Redaction ----------------------------------------------------------------------------


def redact_patterns(text: str) -> str:
    """Replace pattern-matchable PII with placeholders.

    Must be idempotent: running it twice produces the same output, so a partially scrubbed
    file can be re-processed safely.

    Args:
        text: A message turn.

    Returns:
        The text with matches replaced by their placeholders.
    """
    for pattern, placeholder in REDACTION_PATTERNS:
        text = pattern.sub(placeholder, text)
    return text


# --- Pseudonymisation ---------------------------------------------------------------------


def collect_names(senders: set[str]) -> set[str]:
    """Expand participant display names into the tokens that need replacing.

    A display name is "Adam Kowalski", but in conversation people are called "Adam" — and in
    Polish, "Adama", "Adamowi", "Adamem". The full name almost never appears in message text;
    the first name constantly does.

    Args:
        senders: Display names from the parsed messages table.

    Returns:
        The set of name tokens to search for.
    """

    look_for = set()
    for name in senders:
        # Split the name into parts, e.g., "Adam Kowalski" -> ["Adam", "Kowalski"]
        parts = name.split()
        # Add the full name and each part to the set of names to look for
        if len(name) >= 3:
            look_for.add(name)
        for part in parts:
            if len(part) >= 3:
                look_for.add(part)
    return look_for


def build_pseudonym_map(
    names: set[str],
    seed: int = PSEUDONYM_SEED,
    priority: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Assign each real name a stable fake one.

    Stability is the whole point. If "Kasia" becomes "Ola" in one message and "Ewa" in the
    next, conversations stop making sense and the model learns that names are noise.

    Args:
        names: Name tokens from collect_names.
        seed: Fixed for reproducibility across runs.

    Returns:
        A mapping from real name token to pseudonym.
    """

    rng = random.Random(seed)

    def ordered(candidates: list[str]) -> list[str]:
        return sorted(candidates, key=lambda name: (name not in priority, name))

    full_names = ordered([n for n in names if " " in n])
    bare_names = ordered([n for n in names if " " not in n])

    # Replacements match the shape of what they replace: one token for one, two for two.
    bare_pool = list(PSEUDONYM_FIRST_NAMES) + list(PSEUDONYM_SURNAMES)
    full_pool = [f"{f} {s}" for f in PSEUDONYM_FIRST_NAMES for s in PSEUDONYM_SURNAMES]
    rng.shuffle(bare_pool)
    rng.shuffle(full_pool)

    pseudonyms = dict(zip(bare_names, cycle(bare_pool)))
    pseudonyms.update(zip(full_names, cycle(full_pool)))

    reused = len(bare_names) - min(len(bare_names), len(bare_pool))
    if reused:
        print(
            f"  note: {reused} name(s) beyond the pseudonym pool reuse an earlier pseudonym. "
            "Add entries to PSEUDONYM_FIRST_NAMES / PSEUDONYM_SURNAMES to avoid this."
        )

    return pseudonyms


@lru_cache(maxsize=4)
def _compile_name_pattern(
    name_map_items: tuple[tuple[str, str], ...],
) -> tuple[re.Pattern | None, dict[str, str]]:
    """Build one alternation regex matching every name at once.

    Cached on the map's contents because it is called once per turn but the map never
    changes within a run; recompiling it per turn is what made the naive version take
    minutes rather than seconds.

    Args:
        name_map_items: The name map as a hashable tuple of pairs.

    Returns:
        A (pattern, lowercase_lookup) tuple. The pattern is None when there are no names.
    """
    name_map = dict(name_map_items)
    if not name_map:
        return None, {}

    names = sorted(name_map, key=len, reverse=True)
    alternation = "|".join(re.escape(name) for name in names)

    pattern = re.compile(rf"\b({alternation})[a-ząćęłńóśźż]{{0,3}}\b", re.IGNORECASE)

    return pattern, {name.lower(): pseudonym for name, pseudonym in name_map.items()}


def pseudonymize_names(text: str, name_map: dict[str, str]) -> str:
    """Replace real names with their pseudonyms.

    Args:
        text: A message turn, ideally already redacted.
        name_map: Mapping from build_pseudonym_map.

    Returns:
        The text with names replaced.
    """

    pattern, lookup = _compile_name_pattern(tuple(sorted(name_map.items())))
    if pattern is None:
        return text
    return pattern.sub(lambda match: lookup[match.group(1).lower()], text)


# --- Orchestration ------------------------------------------------------------------------


def scrub_text(text: str, name_map: dict[str, str]) -> str:
    """Apply both passes to one turn.

    Redaction runs first: an email address contains a name, and redacting it whole avoids the
    pseudonymiser rewriting half an address into something that looks like prose.
    """
    return pseudonymize_names(redact_patterns(text), name_map)


def scrub_examples(examples: list[dict], name_map: dict[str, str]) -> list[dict]:
    """Scrub every turn of every example.

    Args:
        examples: Examples as written by build_dataset.py.
        name_map: Mapping from build_pseudonym_map.

    Returns:
        The examples with all message content scrubbed.
    """

    for example in examples:
        for message in example.get("messages", []):
            if "content" in message:
                message["content"] = scrub_text(message["content"], name_map)
    return examples


def audit(texts: list[str]) -> Counter:
    """Count remaining PII matches, for verifying a scrub actually worked.

    Args:
        texts: Turns to scan.

    Returns:
        A Counter of pattern name -> number of surviving matches. Should be all zeros after
        scrubbing; anything non-zero is a pattern that needs widening.
    """

    counter = Counter()

    for pattern, placeholder in REDACTION_PATTERNS:
        counter[placeholder] = sum(len(pattern.findall(text)) for text in texts)

    return counter


def all_turns(examples: list[dict]) -> list[str]:
    """Flatten every turn's content out of a list of examples, for auditing."""
    return [
        message["content"]
        for example in examples
        for message in example.get("messages", [])
        if "content" in message
    ]


def read_jsonl(path: Path) -> list[dict]:
    """Read a .jsonl file into a list of dicts."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(examples: list[dict], path: Path) -> None:
    """Write examples one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def main() -> None:
    """Scrub or audit a dataset file from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="in_path", type=Path, help="Input .jsonl")
    parser.add_argument("--out", dest="out_path", type=Path, help="Output .jsonl")
    parser.add_argument(
        "--audit", type=Path, help="Scan a file and report remaining PII"
    )
    parser.add_argument(
        "--messages",
        type=Path,
        default=Path("data/processed/messages.parquet"),
        help="Parsed messages, used to collect participant names",
    )
    args = parser.parse_args()

    def report(results: Counter) -> None:
        for _, placeholder in REDACTION_PATTERNS:
            print(f"{placeholder}: {results[placeholder]} matches")

    if args.audit:
        report(audit(all_turns(read_jsonl(args.audit))))
        return

    if not args.in_path or not args.out_path:
        parser.error("Both --in and --out must be specified for scrubbing.")

    messages_df = pd.read_parquet(args.messages)
    names_to_scrub = collect_names(set(messages_df["sender"].unique()))

    in_scope = set(messages_df.loc[messages_df["thread_type"] == "Regular", "sender"])
    name_map = build_pseudonym_map(
        names_to_scrub, priority=frozenset(collect_names(in_scope))
    )

    examples = read_jsonl(args.in_path)
    scrubbed = scrub_examples(examples, name_map)
    write_jsonl(scrubbed, args.out_path)

    report(audit(all_turns(scrubbed)))
    print(f"\nWrote {args.out_path} ({len(scrubbed):,} examples)")


if __name__ == "__main__":
    main()
