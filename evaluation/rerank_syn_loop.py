"""Compare saved syn_loop rankings with a BGE cross-encoder rerank."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from evaluation.compare_synonym_datasets import DATASETS, read_rows


MODEL_ID = "BAAI/bge-reranker-v2-m3"
TOP_K = 3


def load_groups(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter=";")
        if tuple(next(reader, ())) != (*DATASETS["syn_loop"], "score", "in_original"):
            raise ValueError(f"Unexpected header in {path}")
        for word, gloss, synonym, candidate, score, _ in reader:
            row = (word, gloss, synonym, candidate)
            groups[row[:3]].append((float(score), row))
    return {
        key: [row for _, row in sorted(rows, key=lambda item: (-item[0], item[1]))]
        for key, rows in groups.items()
    }


def is_mixed(rows, gold):
    return any(row in gold for row in rows) and any(row not in gold for row in rows)


def score_candidates(rows, args):
    from sentence_transformers import CrossEncoder

    if not rows:
        return {}
    ranker = CrossEncoder(args.reranker, device=args.device, max_length=512)
    pairs = [(f"{word}: {gloss}", f"{synonym}: {candidate}")
             for word, gloss, synonym, candidate in rows]
    scores = ranker.predict(pairs, batch_size=args.batch_size, show_progress_bar=True)
    return dict(zip(rows, map(float, scores), strict=True))


def rerank(rows, scores):
    head = rows[:TOP_K]
    if len(head) < 2 or not all(row in scores for row in head):
        return rows
    return sorted(head, key=lambda row: -scores[row]) + rows[TOP_K:]


def compare(groups, gold, scores):
    gold_keys = {row[:3] for row in gold}
    mixed_keys = {key for key in gold_keys if is_mixed(groups.get(key, []), gold)}
    for label, keys in (("all_original_groups", gold_keys), ("mixed_groups", mixed_keys)):
        before = [groups.get(key, []) for key in keys]
        after = [rerank(rows, scores) for rows in before]
        for k in (1, 2, 3):
            old_hits = sum(any(row in gold for row in rows[:k]) for rows in before)
            new_hits = sum(any(row in gold for row in rows[:k]) for rows in after)
            yield (label, len(keys), k, old_hits, new_hits,
                   old_hits / len(keys) if keys else "",
                   new_hits / len(keys) if keys else "")



def load_filtered_selection(path, gold):
    source_words = {row[0] for row in gold}
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter=";")
        next(reader)
        ranked = sorted(
            ((float(row[4]), tuple(row[:4])) for row in reader if row[0] in source_words),
            key=lambda item: (-item[0], item[1]),
        )
    return len(ranked), {row for _, row in ranked[:len(gold)]}


def cutoff_groups(groups, selected, gold):
    """Only mixed shortlists with slots on both sides can change precision."""
    for rows in groups.values():
        head = rows[:TOP_K]
        slots = sum(row in selected for row in head)
        if 0 < slots < len(head) and is_mixed(head, gold):
            yield rows, slots


def precision_comparison(groups, selected, gold, scores):
    baseline_hits = len(selected & gold)
    reranked_hits = baseline_hits
    for rows, slots in cutoff_groups(groups, selected, gold):
        reranked_hits += sum(row in gold for row in rerank(rows, scores)[:slots])
        reranked_hits -= sum(row in gold for row in rows[:slots])
    cutoff = len(selected)
    return baseline_hits, reranked_hits, baseline_hits / cutoff, reranked_hits / cutoff

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("results/synonym_benchmark"))
    parser.add_argument("--gold", type=Path, default=Path("data/syn_loop.csv"))
    parser.add_argument("--reranker", default=MODEL_ID)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--metrics-only", action="store_true",
                        help="score only shortlists with both original and added rows")
    parser.add_argument("--precision-only", action="store_true",
                        help="compare word-filtered precision using embedding rank slots")
    args = parser.parse_args()
    if args.metrics_only and args.precision_only:
        parser.error("choose one comparison mode")

    with (args.benchmark_dir / "summary.csv").open(encoding="utf-8", newline="") as source:
        models = [row["model"] for row in csv.DictReader(source) if row["dataset"] == "syn_loop"]
    if not models:
        parser.error("No syn_loop model entries in benchmark summary")

    gold = read_rows(args.gold, DATASETS["syn_loop"])
    groups_by_model = {
        model: load_groups(args.benchmark_dir / model.replace("/", "_") / "syn_loop" / "ranked_rows.csv")
        for model in models
    }
    if args.precision_only:
        selections = {
            model: load_filtered_selection(
                args.benchmark_dir / model.replace("/", "_") / "syn_loop" / "ranked_rows.csv", gold
            ) for model in models
        }
        candidates = sorted({
            row for model, groups in groups_by_model.items()
            for rows, _ in cutoff_groups(groups, selections[model][1], gold)
            for row in rows[:TOP_K]
        })
        print(f"Scoring {len(candidates):,} rows that can affect the precision cutoff", flush=True)
        scores = score_candidates(candidates, args)
        output = args.benchmark_dir / "bge_rerank"
        output.mkdir(exist_ok=True)
        report = output / "word_filtered_precision.csv"
        with report.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(("model", "filtered_candidates", "cutoff", "baseline_hits",
                             "reranked_hits", "baseline_precision", "reranked_precision"))
            for model, groups in groups_by_model.items():
                pool_size, selected = selections[model]
                writer.writerow((model, pool_size, len(selected),
                                 *precision_comparison(groups, selected, gold, scores)))
        print(report)
        return

    candidates = sorted({
        row for groups in groups_by_model.values() for rows in groups.values()
        if len(rows) > 1 and (not args.metrics_only or is_mixed(rows[:TOP_K], gold))
        for row in rows[:TOP_K]
    })
    print(f"Scoring {len(candidates):,} unique top-{TOP_K} rows with {args.reranker}", flush=True)
    scores = score_candidates(candidates, args)
    output = args.benchmark_dir / "bge_rerank"
    output.mkdir(exist_ok=True)
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("model", "groups", "n_groups", "k", "baseline_hits", "reranked_hits",
                         "baseline_accuracy", "reranked_accuracy"))
        for model, groups in groups_by_model.items():
            writer.writerows((model, *row) for row in compare(groups, gold, scores))
    print(output / "summary.csv")


if __name__ == "__main__":
    main()
