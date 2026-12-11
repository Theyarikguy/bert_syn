"""Retrieve original synonym rows from the expanded candidate CSVs."""

import argparse
import csv
import logging
import pickle
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from evaluation.accuracy_test_2 import compare_one
from bert_syn.senses import dice_overlap

#Qwen/Qwen3-Embedding-4B", this model is too heavy to run on a CPU, and it is not available in the Hugging Face Hub.

MODELS = (
    "sberbank-ai/sbert_large_nlu_ru",
    "sergeyzh/rubert-large-uncased-sts",
    "ai-forever/ru-en-RoSBERTa",

)
WORD_FILTERED_FIELDS = (
    "word_filtered_candidate_rows", "word_filtered_average_precision",
    "word_filtered_hits_at_original_count", "word_filtered_precision_at_original_count",
    "word_filtered_recall_at_original_count",
)
SUMMARY_FIELDS = (
    "model", "dataset", "original_rows", "candidate_rows", "original_rows_available",
    "average_precision", "hits_at_original_count", "precision_at_original_count",
    "recall_at_original_count", "n_gold", "coverage", "top1_acc", "top2_acc", "top3_acc",
) + WORD_FILTERED_FIELDS
DATASETS = {
    "syn_loop": ("слово", "значение_слова", "синоним", "значение_синонима"),
    "syn_same_def": ("слово", "синоним", "общее_значение"),
}


def read_rows(path, header):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter=";")
        if tuple(next(reader, ())) != header:
            raise ValueError(f"{path}: unexpected CSV header")
        rows = set()
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path}:{reader.line_num}: incorrect number of columns")
            rows.add(tuple(row))
    return rows


def pair_texts(row):
    if len(row) == 4:
        _, definition, _, synonym_definition = row
        return definition, synonym_definition
    word, synonym, definition = row
    # Both glosses are identical; include the headwords to distinguish candidates.
    return f"{word} {definition}", f"{synonym} {definition}"


def evaluator_row(row):
    if len(row) == 4:
        return row
    word, synonym, definition = row
    # For each word and shared definition, rank candidate synonym names.
    return word, definition, "(candidate synonym)", synonym


def embed(model_id, texts, cache_dir, batch_size, device, offline):
    from sentence_transformers import SentenceTransformer

    slug = model_id.replace("/", "_")
    cache_path = cache_dir / f"{slug}_embeddings_cache.pkl"
    cache = {}
    if cache_path.is_file():
        with cache_path.open("rb") as source:
            cache = pickle.load(source)
    vectors = {text: cache[None, text] for text in texts if (None, text) in cache}
    missing = sorted(texts - vectors.keys())
    if missing:
        print(f"{model_id}: encoding {len(missing):,} texts on {device}", flush=True)
        model = SentenceTransformer(model_id, device=device, local_files_only=offline)
        encoded = model.encode(
            missing, batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=True,
        )
        vectors.update(zip(missing, encoded))
    return vectors


def evaluate(folder, header, original, candidates, vectors):
    ranked = []
    for row in candidates:
        left, right = pair_texts(row)
        score = float(np.dot(vectors[left], vectors[right])) + 0.1 * dice_overlap(left, right)
        ranked.append((round(score, 4), row))
    # Tie-breaking depends only on row values, never on position in the source CSV.
    ranked.sort(key=lambda item: (-item[0], item[1]))

    gold = defaultdict(list)
    for row in sorted(original):
        *key, answer = evaluator_row(row)
        gold[tuple(key)].append(answer)

    with (folder / "ranked_rows.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow((*header, "score", "in_original"))
        writer.writerows((*row, score, int(row in original)) for score, row in ranked)

    scores = folder / "scores.csv"
    with scores.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow((*DATASETS["syn_loop"], "оценка"))
        writer.writerows((*evaluator_row(row), score) for score, row in ranked)

    return dict(
        compare_one(str(scores), gold),
        **retrieval_metrics(ranked, original),
        **word_filtered_metrics(ranked, original),
    )


def retrieval_metrics(ranked, original):
    # Count ties as a single threshold when computing average precision.
    retrieved = hits = 0
    precision_sum = 0.0
    for _, group in groupby(ranked, key=lambda item: item[0]):
        rows = list(group)
        group_hits = sum(row in original for _, row in rows)
        retrieved += len(rows)
        hits += group_hits
        precision_sum += group_hits * hits / retrieved

    cutoff = min(len(original), len(ranked))
    cutoff_hits = sum(row in original for _, row in ranked[:cutoff])
    return dict(
        original_rows=len(original),
        candidate_rows=len(ranked),
        original_rows_available=hits,
        average_precision=precision_sum / len(original),
        hits_at_original_count=cutoff_hits,
        precision_at_original_count=cutoff_hits / cutoff if cutoff else 0.0,
        recall_at_original_count=cutoff_hits / len(original),
    )



def word_filtered_metrics(ranked, original):
    source_words = {row[0] for row in original}
    filtered = [(score, row) for score, row in ranked if row[0] in source_words]
    metrics = retrieval_metrics(filtered, original)
    return {
        field: metrics[field.removeprefix("word_filtered_")]
        for field in WORD_FILTERED_FIELDS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/synonym_benchmark"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache_store"))
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    datasets = {}
    for name, header in DATASETS.items():
        original = read_rows(args.data_dir / f"{name}.csv", header)
        candidates = read_rows(args.data_dir / f"data_for_{name}.csv", header)
        if not original or not candidates:
            parser.error(f"{name}: both CSVs must contain data rows")
        datasets[name] = original, candidates

    texts = {text for _, candidates in datasets.values() for row in candidates for text in pair_texts(row)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for model_id in args.model or MODELS:
            vectors = embed(model_id, texts, args.cache_dir, args.batch_size, args.device, args.offline)
            for name, (original, candidates) in datasets.items():
                folder = args.output_dir / model_id.replace("/", "_") / name
                folder.mkdir(parents=True, exist_ok=True)
                result = evaluate(folder, DATASETS[name], original, candidates, vectors)
                writer.writerow(dict(result, model=model_id, dataset=name))
                file.flush()
                print(f"{model_id} {name}: AP={result['average_precision']:.4f}", flush=True)


if __name__ == "__main__":
    main()
