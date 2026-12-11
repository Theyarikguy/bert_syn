"""
experiments.py — офлайн-стенд экспериментов: оценка моделей, кросс-энкодеров
и ансамблей БЕЗ базы данных.

Зачем: app.db может быть недоступен, но в file_store/*/..._scores.csv уже
лежат все кандидаты (значения синонима из БД) для каждого gold-ключа.
Этого достаточно, чтобы:
  1. сравнить ЛЮБУЮ новую эмбеддинг-модель на том же множестве кандидатов;
  2. сравнить кросс-энкодер-реранкер поверх кандидатов;
  3. проверить ансамбли (сумма нормированных скоров / большинство голосов);
  4. посмотреть, каким ранком лежит gold (top-2/top-3 accuracy).

Логика кодирования совпадает с main.py: target = "слово толкование",
кандидат = "синоним толкование", оценка = косинус, top-1 = макс. оценка.

Метрики:
  top-1 — аргмакс совпал с одним из gold (как top1_acc в accuracy_test.py);
  top-2 / top-3 — gold попал в первые k кандидатов по убыванию оценки.

Вход:
  gold.csv                    (в корне репозитория)
  file_store/<...>_scores.csv (по одному на модель; 5-я колонка = оценка)

Запуск:
  python -m evaluation.experiments                # сводный анализ + ансамбли
  python -m evaluation.experiments --model <путь_к_локальной_или_HF_модели> [--prefix e5|bge|none]
  python -m evaluation.experiments --reranker <путь_к_модели> [--top-k 3] [--base results/file_store/.../..._scores.csv]
"""
from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

log = logging.getLogger("experiments")

GOLD_PATH = "data/gold.csv"
DEFAULT_MODEL_FILES = [
    "results/file_store/sergeyzh/rubert-large-uncased-sts_scores.csv",
    "results/file_store/ai-forever/ru-en-RoSBERTa_scores.csv",
    "results/file_store/sberbank-ai/sbert_large_nlu_ru_scores.csv",
    "results/file_store/Qwen/Qwen3-Embedding-4B_scores.csv",
]


# -------------------------------------------------------------------------
# Чтение данных
# -------------------------------------------------------------------------

def norm(s) -> str:
    return " ".join(str(s or "").split())


def _read_rows(path, delim=";"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f, delimiter=delim)
        next(r, None)  # заголовок
        for row in r:
            if row and any(c.strip() for c in row):
                yield [c.strip() for c in row]


def load_gold(path=GOLD_PATH):
    gold = defaultdict(list)
    for row in _read_rows(path):
        w, wg, syn, g = row[:4]
        if g and norm(g) not in gold[(w, wg, syn)]:
            gold[(w, wg, syn)].append(norm(g))
    return gold


def load_scores(path):
    """scores-файл -> {ключ: [(кандидат, скор), ...]}"""
    data = defaultdict(list)
    for row in _read_rows(path):
        if len(row) < 4:
            continue
        w, wg, syn, cand = row[:4]
        try:
            sc = float(row[4].replace(",", ".")) if len(row) >= 5 and row[4] else None
        except ValueError:
            sc = None
        if cand:
            data[(w, wg, syn)].append((cand, sc))
    return data


def extract_pairs(model_files, gold):
    """Объединение кандидатов всех моделей + разметка gold.

    Возвращает {ключ: [(кандидат, is_gold), ...]} — каноническое
    множество кандидатов для офлайн-экспериментов.
    """
    union = {}
    for path in model_files:
        p = Path(path)
        if not p.is_file():
            log.warning("нет файла %s — пропускаю", path)
            continue
        for k, cands in load_scores(path).items():
            if k not in gold:
                continue  # только gold-ключи
            for c, _s in cands:
                union.setdefault(k, [])
                if c not in [x[0] for x in union[k]]:
                    union[k].append(c)
    out = {}
    for k, cands in union.items():
        gold_set = set(gold.get(k, []))
        out[k] = [(c, norm(c) in gold_set) for c in cands]
    return out


# -------------------------------------------------------------------------
# Метрики ранжирования
# -------------------------------------------------------------------------

def eval_ranking(by_key, score_fn):
    """score_fn(key, текст_кандидата) -> скор. Считает top-1/2/3."""
    n, top1, top2, top3 = 0, 0, 0, 0
    for k, cands in by_key.items():
        if not cands:
            continue
        scored = [(c, g, score_fn(k, c)) for c, g in cands]
        scored.sort(key=lambda t: -t[2])
        gold_set = {norm(c) for c, g in cands if g}
        n += 1
        if norm(scored[0][0]) in gold_set:
            top1 += 1
        for c, g, _ in scored[:2]:
            if norm(c) in gold_set:
                top2 += 1
                break
        for c, g, _ in scored[:3]:
            if norm(c) in gold_set:
                top3 += 1
                break
    n = n or 1
    return {"n": n, "top1": top1 / n, "top2": top2 / n, "top3": top3 / n}


def eval_scores_files(model_files, gold):
    """top-k для готовых scores-файлов (как они есть)."""
    results = {}
    for path in model_files:
        p = Path(path)
        if not p.is_file():
            continue
        data = load_scores(path)
        # считаем метрики ТОЛЬКО на gold-ключах (как accuracy_test.py)
        by_key = {k: [(c, norm(c) in set(gold.get(k, []))) for c, _ in cands]
                  for k, cands in data.items() if k in gold}
        # score_fn по предвычисленным скоров из файла
        cache = {}
        for k, cands in data.items():
            for c, s in cands:
                cache[(k, c)] = s if s is not None else -1.0

        def score_fn(k, c, _cache=cache):
            return _cache.get((k, c), -1.0)

        results[p.stem.replace("_scores", "")] = eval_ranking(by_key, score_fn)
    return results


# -------------------------------------------------------------------------
# Оценка эмбеддинг-модели
# -------------------------------------------------------------------------

def _pref(text, mode, side):
    if mode == "e5":
        return ("query: " if side == "q" else "passage: ") + text
    if mode == "bge":
        if side == "q":
            return text
        return "Represent this sentence for searching relevant passages: " + text
    return text


def eval_embedding_model(model_name, by_key, prefix_mode="none",
                         batch_size=16, device="cpu", prompt_name=None):
    """Прогон одной эмбеддинг-модели по каноническому множеству кандидатов.

    prompt_name — инструкция для instruction-aware моделей (Qwen3-Embedding:
    'query' для целевой стороны, кандидаты — без промпта). См. main.py:
    USE_QUERY_PROMPT_FOR_TARGET / QUERY_PROMPT_NAME.
    """
    from sentence_transformers import SentenceTransformer
    log.info("кодирую моделью %s (prefix=%s, prompt=%s)", model_name, prefix_mode, prompt_name)
    model = SentenceTransformer(model_name, device=device)

    targets = {k: f"{k[0]} {k[1]}" for k in by_key}
    cand_texts, cand_owner = [], []
    for k, cands in by_key.items():
        for c, _g in cands:
            cand_texts.append(f"{k[2]} {c}")
            cand_owner.append(k)

    def enc(texts, side):
        kw = {}
        if (prompt_name is not None and side == "q"
                and hasattr(model, "prompts") and prompt_name in (model.prompts or {})):
            kw["prompt_name"] = prompt_name
        texts = [_pref(t, prefix_mode, side) for t in texts]
        return model.encode(texts, batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=False, **kw)

    qt = enc(list(targets.values()), "q")
    cd = enc(cand_texts, "d")

    t_vec = {k: qt[i] for i, k in enumerate(targets)}
    cand_vec = defaultdict(list)
    for i, k in enumerate(cand_owner):
        cand_vec[k].append(cd[i])

    def score_fn(k, c):
        idx = [i for i, (cc, _g) in enumerate(by_key[k]) if cc == c][0]
        return float(np.dot(t_vec[k], cand_vec[k][idx]))

    res = eval_ranking(by_key, score_fn)
    res["model"] = model_name
    return res


# -------------------------------------------------------------------------
# Кросс-энкодер-реранкер
# -------------------------------------------------------------------------

def eval_reranker(model_name, by_key, base_scores_path=None, top_k=None,
                  batch_size=8, device="cpu"):
    """Реранк кандидатов кросс-энкодером.

    Если задан base_scores_path и top_k — реранжируются только топ-k
    кандидатов базовой модели (двухступенчатый пайплайн, как в
    CrossEncoderReranker из mpnet_f.py).
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    log.info("реранкер %s (top_k=%s, base=%s)", model_name, top_k, base_scores_path)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device).eval()

    base = defaultdict(list)
    if base_scores_path and Path(base_scores_path).is_file():
        for k, cands in load_scores(base_scores_path).items():
            base[k] = cands

    pairs, meta = [], []
    for k, cands in by_key.items():
        if top_k:
            bs = sorted(base.get(k, []), key=lambda t: -(t[1] or 0))[:top_k]
            chosen = [c for c, _ in bs] or [c for c, _ in cands][:top_k]
        else:
            chosen = [c for c, _ in cands]
        for c in chosen:
            pairs.append((f"{k[0]} {k[1]}", f"{k[2]} {c}"))
            meta.append((k, c))

    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            enc = tok([a for a, _ in batch], [b for _, b in batch],
                      padding=True, truncation=True, max_length=256,
                      return_tensors="pt").to(device)
            scores.extend(model(**enc).logits.squeeze(-1).tolist())

    per_key = defaultdict(list)
    for (k, c), s in zip(meta, scores):
        per_key[k].append((c, s))

    def score_fn(k, c):
        for cc, s in per_key.get(k, []):
            if cc == c:
                return s
        return -1e9  # кандидат не реранжировался — в конец

    res = eval_ranking(by_key, score_fn)
    res["model"] = f"{model_name} (rerank{', top-' + str(top_k) if top_k else ''})"
    return res


# -------------------------------------------------------------------------
# Ансамбли поверх готовых scores-файлов
# -------------------------------------------------------------------------

def eval_ensembles(model_files, gold):
    """Сумма z-нормированных скоров и большинство голосов top-1."""
    datas = {}
    for path in model_files:
        p = Path(path)
        if p.is_file():
            datas[p.stem.replace("_scores", "")] = load_scores(path)

    out = {}
    for mode in ("zsum", "rank"):
        correct, n = 0, 0
        for k, golds in gold.items():
            agg = {}
            for name, data in datas.items():
                cands = data.get(k, [])
                if not cands:
                    continue
                scs = [s for _, s in cands if s is not None]
                if not scs:
                    continue
                mu = sum(scs) / len(scs)
                sd = (sum((x - mu) ** 2 for x in scs) / len(scs)) ** 0.5 or 1e-9
                if mode == "zsum":
                    for c, s in cands:
                        agg[c] = agg.get(c, 0.0) + (s - mu) / sd
                else:
                    ranked = sorted(cands, key=lambda t: -(t[1] or 0))
                    m = len(ranked)
                    for i, (c, _s) in enumerate(ranked):
                        agg[c] = agg.get(c, 0.0) + (m - 1 - i)
            if not agg:
                continue
            n += 1
            gold_set = set(golds)
            if norm(max(agg.items(), key=lambda kv: kv[1])[0]) in gold_set:
                correct += 1
        out[f"ensemble_{mode}"] = {
            "n": n or 1, "top1": correct / (n or 1), "top2": None, "top3": None,
        }

    # большинство голосов
    correct, n = 0, 0
    for k, golds in gold.items():
        votes = defaultdict(int)
        got = False
        for name, data in datas.items():
            cands = data.get(k, [])
            if not cands:
                continue
            got = True
            top = max(cands, key=lambda t: (t[1] or 0))[0]
            votes[top] += 1
        if not got:
            continue
        n += 1
        if norm(max(votes.items(), key=lambda kv: kv[1])[0]) in set(golds):
            correct += 1
    out["majority_vote"] = {
        "n": n or 1, "top1": correct / (n or 1), "top2": None, "top3": None,
    }
    return out


# -------------------------------------------------------------------------
# Вывод
# -------------------------------------------------------------------------

def print_table(results, title):
    print(f"\n{title}")
    print(f"{'модель':<55s}{'top1':>8s}{'top2':>8s}{'top3':>8s}")
    print("-" * 79)
    for name, r in sorted(results.items(), key=lambda kv: -(kv[1]["top1"] or 0)):
        t2 = f"{r['top2']:.3f}" if r.get("top2") is not None else "—"
        t3 = f"{r['top3']:.3f}" if r.get("top3") is not None else "—"
        print(f"{name:<55s}{r['top1']:>8.3f}{t2:>8s}{t3:>8s}"
              f"   ({r['n']} ключей)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="эмбеддинг-модель (HF id или локальный путь)")
    ap.add_argument("--prefix", default="none", choices=["none", "e5", "bge"])
    ap.add_argument("--prompt-name", default=None,
                    help="инструкция для целевой стороны (напр. query для Qwen3)")
    ap.add_argument("--reranker", help="кросс-энкодер (HF id или локальный путь)")
    ap.add_argument("--base", default=None,
                   help="scores-файл базовой модели для top-k реранкинга")
    ap.add_argument("--top-k", type=int, default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s %(levelname)s %(message)s")

    gold = load_gold(GOLD_PATH)
    log.info("gold: %d ключей", len(gold))

    # 1. готовые scores-файлы + top-k
    results = eval_scores_files(DEFAULT_MODEL_FILES, gold)
    print_table(results, "Готовые scores-файлы (top-k добавлен):")

    # 2. ансамбли
    ens = eval_ensembles(DEFAULT_MODEL_FILES, gold)
    print_table(ens, "Ансамбли:")

    # 3. каноническое множество кандидатов для новых моделей
    by_key = extract_pairs(DEFAULT_MODEL_FILES, gold)
    log.info("кандидатов для офлайн-экспериментов: %d ключей", len(by_key))

    if args.model:
        r = eval_embedding_model(args.model, by_key, args.prefix,
                                  prompt_name=args.prompt_name)
        print_table({args.model: r}, f"Модель {args.model}:")

    if args.reranker:
        r = eval_reranker(args.reranker, by_key,
                           base_scores_path=args.base, top_k=args.top_k)
        print_table({r["model"]: r}, "Кросс-энкодер:")


if __name__ == "__main__":  
    main()
