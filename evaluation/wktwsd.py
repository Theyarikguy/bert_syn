"""Evaluate the monolingual WKTWSD rules and backoff on Russian gold data."""

import argparse
import csv
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from bert_syn.senses import lex_tokens
from evaluation.accuracy_test_2 import load_gold


RULES = (
    "monosemy", "shared_labels", "relation_overlap", "source_lemma",
    "inverse_relation", "extended_lesk", "first_sense",
)
WORD = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
SENSES = """
    SELECT s.id, s.definition
    FROM word AS w JOIN sense AS s ON s.word_id = w.id
    WHERE w.title = ? AND w.lang = 'ru'
    ORDER BY s.sense_no, s.id
"""


def normalize(text):
    return " ".join(text.split())


def read_labels(path):
    labels = defaultdict(set)
    if path:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source, delimiter=";")
            if not {"sense_id", "label"} <= set(reader.fieldnames or ()):
                raise ValueError("Labels CSV requires sense_id and label columns")
            for row in reader:
                if group := normalize(row["label"]).casefold():
                    labels[int(row["sense_id"])].add(group)
    return labels


def extended_lesk(left, right):
    """Greedily score longest non-overlapping token runs by squared length."""
    left, right = list(left), list(right)
    score = 0
    while True:
        length, start_left, start_right = 0, 0, 0
        previous = [0] * (len(right) + 1)
        for i, a in enumerate(left):
            current = [0] * (len(right) + 1)
            if a is not None:
                for j, b in enumerate(right):
                    if a == b:
                        current[j + 1] = previous[j] + 1
                        if current[j + 1] > length:
                            length = current[j + 1]
                            start_left, start_right = i + 1 - length, j + 1 - length
            previous = current
        if not length:
            return score
        score += length ** 2
        left[start_left:start_left + length] = [None] * length
        right[start_right:start_right + length] = [None] * length


def best_at_least(values, threshold):
    maximum = max(values.values(), default=0)
    return {gloss for gloss, value in values.items() if value == maximum and value >= threshold}


def make_tokenizers(morph):
    @lru_cache(maxsize=None)
    def lemma(token):
        return morph.parse(token)[0].normal_form if morph else token

    @lru_cache(maxsize=None)
    def tokens(text):
        return tuple(lemma(token.casefold()) for token in WORD.findall(text))

    @lru_cache(maxsize=None)
    def gloss_tokens(text):
        return tuple(token for token in tokens(text) if lex_tokens(token))

    return tokens, gloss_tokens


def read_cases(db, gold, labels, morph):
    @lru_cache(maxsize=None)
    def senses(word):
        return [(sid, normalize(gloss)) for sid, gloss in db.execute(SENSES, (word,))]

    @lru_cache(maxsize=None)
    def relations(sid):
        return {normalize(name).casefold() for name, in db.execute(
            "SELECT synonym FROM synonym WHERE sense_id = ?", (sid,)
        )}

    tokens, gloss_tokens = make_tokenizers(morph)

    for key, accepted in gold.items():
        word, gloss, synonym = key
        gloss = normalize(gloss)
        accepted = {normalize(value) for value in accepted}
        source_ids = [sid for sid, value in senses(word) if value == gloss]
        target_senses = senses(synonym)
        predictions = {rule: set() for rule in (*RULES, "lesk")}
        if len(target_senses) == 1:
            predictions["monosemy"].add(target_senses[0][1])
        if target_senses:
            predictions["first_sense"].add(target_senses[0][1])
        source_labels = set().union(*(labels[sid] for sid in source_ids))
        source_relations = [relations(sid) for sid in source_ids]
        source_word = normalize(word).casefold()
        phrase = tokens(word)
        left = gloss_tokens(gloss)
        ext_scores, lesk_scores = {}, {}
        for sid, candidate in target_senses:
            linked = relations(sid)
            if source_labels & labels[sid]:
                predictions["shared_labels"].add(candidate)
            if any(linked | rel and 2 * len(linked & rel) >= len(linked | rel)
                   for rel in source_relations):
                predictions["relation_overlap"].add(candidate)
            if source_word in linked:
                predictions["inverse_relation"].add(candidate)
            right_full = tokens(candidate)
            if phrase and any(right_full[i:i + len(phrase)] == phrase
                              for i in range(len(right_full) - len(phrase) + 1)):
                predictions["source_lemma"].add(candidate)
            right = gloss_tokens(candidate)
            ext_scores[candidate] = extended_lesk(left, right)
            lesk_scores[candidate] = len(set(left) & set(right))
        predictions["extended_lesk"] = best_at_least(ext_scores, 2)
        predictions["lesk"] = best_at_least(lesk_scores, 2)
        candidates = {value for _, value in target_senses}
        yield key, accepted, candidates, predictions, bool(source_ids)


def report(mode, method, examples):
    counts = Counter()
    for gold, candidates, predicted in examples:
        counts["n_groups"] += 1
        counts["covered_groups"] += bool(predicted)
        counts["hit_groups"] += bool(predicted & gold)
        counts["true_positives"] += len(predicted & gold)
        counts["false_positives"] += len(predicted - gold)
        counts["false_negatives"] += len(gold - predicted)
        counts["correct_candidate_decisions"] += len(predicted & gold) + len(candidates - gold - predicted)
        counts["candidate_count"] += len(candidates)
    row = dict(mode=mode, method=method)
    for field in ("n_groups", "covered_groups", "hit_groups", "candidate_count",
                  "true_positives", "false_positives", "false_negatives"):
        row[field] = counts[field]
    tp, fp, fn = (counts[k] for k in ("true_positives", "false_positives", "false_negatives"))
    for field, num, denom in (
        ("coverage", counts["covered_groups"], counts["n_groups"]),
        ("group_hit_rate", counts["hit_groups"], counts["n_groups"]),
        ("precision", tp, tp + fp),
        ("recall", tp, tp + fn),
        ("f1", 2 * tp, 2 * tp + fp + fn),
        ("candidate_accuracy", counts["correct_candidate_decisions"], counts["candidate_count"]),
    ):
        row[field] = f"{num / denom:.6f}" if denom else ""
    return row


def evaluate(cases, output, has_labels):
    output.mkdir(parents=True, exist_ok=True)
    rows = [report("standalone", rule, ((gold, candidates, votes[rule])
                    for _, gold, candidates, votes, _ in cases)) for rule in (*RULES, "lesk")]
    if not has_labels:
        label_result = next(row for row in rows if row["method"] == "shared_labels")
        for field in ("group_hit_rate", "precision", "recall", "f1", "candidate_accuracy"):
            label_result[field] = ""
    stages = defaultdict(list)
    cascade = []
    with (output / "details.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter=";")
        writer.writerow(("word", "source_gloss", "synonym", "gold_glosses", "candidate_glosses",
                         "source_found", "stage", "cascade_predictions", *RULES, "lesk"))
        for key, gold, candidates, votes, found in cases:
            stage = next((rule for rule in RULES if votes[rule]), "abstain")
            predicted = votes.get(stage, set())
            example = (gold, candidates, predicted)
            stages[stage].append(example)
            cascade.append(example)
            writer.writerow((*key, " || ".join(sorted(gold)), " || ".join(sorted(candidates)),
                             int(found), stage, " || ".join(sorted(predicted)),
                             *(" || ".join(sorted(votes[rule])) for rule in (*RULES, "lesk"))))
    rows.extend(report("backoff_stage", rule, stages[rule]) for rule in (*RULES, "abstain"))
    rows.append(report("cascade", "wktwsd", cascade))
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("data/gold.csv"))
    parser.add_argument("--db", type=Path, default=Path("app.db"))
    parser.add_argument("--labels", type=Path, help="optional semicolon CSV with sense_id and label")
    parser.add_argument("--output-dir", type=Path, default=Path("results/wktwsd"))
    parser.add_argument("--surface", action="store_true",
                        help="use surface tokens instead of Russian lemmatization")
    args = parser.parse_args()
    morph = None
    if not args.surface:
        try:
            from pymorphy3 import MorphAnalyzer
        except ImportError:
            parser.error("Install pymorphy3 or use --surface for a surface-token variant")
        morph = MorphAnalyzer()
    gold = load_gold(str(args.gold))
    if not gold:
        parser.error("No groups loaded from the gold file")
    labels = read_labels(args.labels)
    has_labels = bool(labels)
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        cases = list(read_cases(db, gold, labels, morph))
    print(evaluate(cases, args.output_dir, has_labels))
    if not has_labels:
        print("Shared linguistic labels unavailable: supply a populated --labels CSV.")
    print(args.output_dir / "summary.csv")


if __name__ == "__main__":
    main()
