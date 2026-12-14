"""Compare WKTWSD signals on the saved embedding rankings for gold.csv."""

import argparse
import csv
import pickle
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from bert_syn.senses import dice_overlap
from evaluation.accuracy_test_2 import GOLD_PATH, MODEL_FILES, load_gold, load_result, order_candidates
from evaluation.wktwsd import extended_lesk, make_tokenizers, normalize, read_cases, read_labels


LEX_WEIGHT = 0.10
TIE_MARGIN = 0.02


def relation_tiebreak(ranked, supported, margin=TIE_MARGIN):
    """Prefer a relation-supported gloss among candidates within margin of the leader."""
    if ranked and ranked[0][1] is not None:
        cutoff = ranked[0][1] - margin
        for gloss, score in ranked:
            if score is None or score < cutoff - 1e-12:
                break
            if normalize(gloss) in supported:
                return gloss
    return ranked[0][0] if ranked else None


def normalized_lesk(left, right):
    """Scale squared overlap to 0–1 so the existing lexical weight is comparable."""
    return extended_lesk(left, right) / (len(left) * len(right)) if left and right else 0.0


def load_vectors(score_path):
    name = score_path.name.removesuffix("_scores.csv")
    cache = Path("cache_store") / f"{score_path.parent.name}_{name}_embeddings_cache.pkl"
    if cache.is_file():
        with cache.open("rb") as source:
            return pickle.load(source)
    return None


def lesk_ranking(ranked, source, vectors, gloss_tokens):
    rows = []
    left = gloss_tokens(source)
    for candidate, stored in ranked:
        cosine = float(np.dot(vectors[None, source], vectors[None, candidate]))
        if stored is None or abs(stored - (cosine + LEX_WEIGHT * dice_overlap(source, candidate))) > 0.000051:
            raise ValueError("Cached cosine plus Dice does not reproduce the saved baseline score")
        lex = normalized_lesk(left, gloss_tokens(candidate))
        rows.append((candidate, round(cosine + LEX_WEIGHT * lex, 4)))
    return order_candidates(rows)


def compare_model(score_path, cases, gloss_tokens):
    saved, _ = load_result(str(score_path))
    vectors = load_vectors(score_path)
    outcomes = []
    for key, accepted, _, rules, _ in cases:
        baseline = order_candidates(saved.get(key, []))
        relation = rules["relation_overlap"]
        predictions = {
            "saved_baseline": baseline[0][0] if baseline else None,
            "saved_baseline_plus_relation": relation_tiebreak(baseline, relation),
        }
        if vectors is not None:
            ranking = lesk_ranking(baseline, key[1], vectors, gloss_tokens)
            predictions["cosine_plus_extended_lesk"] = ranking[0][0] if ranking else None
            predictions["cosine_plus_extended_lesk_plus_relation"] = relation_tiebreak(ranking, relation)
        outcomes.append((accepted, predictions))

    for method in outcomes[0][1]:
        hits, fixed, broken, changed = 0, 0, 0, 0
        for gold, predictions in outcomes:
            before = normalize(predictions["saved_baseline"] or "")
            after = normalize(predictions[method] or "")
            old_hit, new_hit = before in gold, after in gold
            hits += new_hit
            fixed += new_hit and not old_hit
            broken += old_hit and not new_hit
            changed += before != after
        yield {
            "model": score_path.name.removesuffix("_scores.csv"), "method": method,
            "n_groups": len(cases), "top1_hits": hits, "top1": f"{hits / len(cases):.6f}",
            "changed_choices": changed, "fixes": fixed, "breaks": broken,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("app.db"))
    parser.add_argument("--gold", default=GOLD_PATH)
    parser.add_argument("--output", type=Path, default=Path("results/wktwsd/hybrid_summary.csv"))
    args = parser.parse_args()
    try:
        from pymorphy3 import MorphAnalyzer
    except ImportError:
        parser.error("Install pymorphy3 to reproduce the lemmatized Extended Lesk benchmark")
    morph = MorphAnalyzer()
    _, gloss_tokens = make_tokenizers(morph)
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        cases = list(read_cases(db, load_gold(args.gold), read_labels(None), morph))
    if not cases:
        parser.error("No gold groups to evaluate")
    rows = [row for path in MODEL_FILES for row in compare_model(Path(path), cases, gloss_tokens)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
