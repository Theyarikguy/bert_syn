"""Export dictionary sense groups for blind human review."""

import argparse
import csv
import random
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from bert_syn.senses import lex_tokens


N = 100
SEED = 42
CHALLENGE_FRACTION = 0.30
MIN_CHALLENGE_OVERLAP = 0.35

GROUP_QUERY = """
    SELECT DISTINCT source.title, trim(source_sense.definition), link.synonym
    FROM synonym AS link
    JOIN sense AS source_sense ON source_sense.id = link.sense_id
    JOIN word AS source ON source.id = source_sense.word_id
    WHERE source.lang = 'ru'
      AND trim(source_sense.definition) <> ''
      AND EXISTS (
          SELECT 1 FROM word AS target
          WHERE target.lang = source.lang AND target.title = link.synonym
      )
    ORDER BY 1, 2, 3
"""

SENSE_QUERY = """
    SELECT word.title, trim(sense.definition)
    FROM word JOIN sense ON sense.word_id = word.id
    WHERE word.lang = 'ru' AND trim(sense.definition) <> ''
    ORDER BY 1, 2
"""

HEADER = (
    "group_id", "sample_slice", "слово", "значение_слова",
    "синоним", "значение_синонима", "review_label", "review_notes",
)


def reviewed_words(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter=";")
        return {row["слово"].strip().casefold() for row in reader}


def load_candidates(db_path, excluded_words):
    definitions = defaultdict(dict)
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for word, definition in db.execute(SENSE_QUERY):
            definitions[word][definition] = None
        groups = [
            (word, gloss, synonym)
            for word, gloss, synonym in db.execute(GROUP_QUERY)
            if word.casefold() not in excluded_words and definitions.get(synonym)
        ]
    return groups, definitions


def is_challenge(gloss, candidates):
    """Find ambiguous groups with a non-identical, lexically close candidate."""
    if len(candidates) < 2:
        return False
    source_tokens = lex_tokens(gloss)
    if not source_tokens:
        return False
    normalized_gloss = " ".join(gloss.casefold().split())
    for candidate in candidates:
        if " ".join(candidate.casefold().split()) == normalized_gloss:
            continue
        candidate_tokens = lex_tokens(candidate)
        dice = 2 * len(source_tokens & candidate_tokens) / (len(source_tokens) + len(candidate_tokens))
        if dice >= MIN_CHALLENGE_OVERLAP:
            return True
    return False


def sample_groups(groups, definitions, size, rng):
    challenge_count = round(size * CHALLENGE_FRACTION)
    general_count = size - challenge_count
    if len(groups) < size:
        raise ValueError(f"Only {len(groups)} eligible groups are available for N={size}")

    general = rng.sample(groups, general_count)
    general_keys = set(general)
    # Traverse randomly, so the first eligible matches form a random challenge sample.
    remaining = [group for group in groups if group not in general_keys]
    rng.shuffle(remaining)
    challenge = []
    for group in remaining:
        if len(challenge) == challenge_count:
            break
        _, gloss, synonym = group
        if is_challenge(gloss, definitions[synonym]):
            challenge.append(group)
    if len(challenge) < challenge_count:
        raise ValueError(f"Only {len(challenge)} challenge groups found, need {challenge_count}")

    sampled = [("general", group) for group in general]
    sampled.extend(("challenge", group) for group in challenge)
    rng.shuffle(sampled)
    return sampled


def write_review(path, sampled, definitions, rng):
    candidate_count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    # A rerun should never overwrite judgments already entered in the review file.
    with path.open("x", encoding="utf-8-sig", newline="") as destination:
        writer = csv.writer(destination, delimiter=";")
        writer.writerow(HEADER)
        for group_id, (sample_slice, (word, gloss, synonym)) in enumerate(sampled, 1):
            candidates = list(definitions[synonym])
            rng.shuffle(candidates)
            for candidate in candidates:
                writer.writerow((group_id, sample_slice, word, gloss, synonym, candidate, "", ""))
            candidate_count += len(candidates)
    return candidate_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "app.db")
    parser.add_argument("--gold", type=Path, default=PROJECT_ROOT / "data/gold.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/synonym_review.csv")
    args = parser.parse_args()
    if N < 1:
        parser.error("N must be positive")
    rng = random.Random(SEED)
    try:
        groups, definitions = load_candidates(args.db, reviewed_words(args.gold))
        sampled = sample_groups(groups, definitions, N, rng)
        rows = write_review(args.output, sampled, definitions, rng)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.output}: {len(sampled)} groups, {rows} candidate rows")


if __name__ == "__main__":
    main()
