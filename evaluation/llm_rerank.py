"""
llm_rerank.py — LLM-реранкинг / тай-брейкинг для снятия омонимии.

Мотивация: лучшие эмбеддинг-модели ошибаются на «near-miss» ключах —
gold почти всегда на 2-м месте с крошечной маржей (top-2 у rubert = 0.993).
LLM с инструкцией хорошо решает именно такие спорные случаи, но как
«замена эмбеддингам» он слабее (glm-4-plus без размышлений: ~0.65 top-1).
Поэтому LLM применяется ТОЛЬКО там, где эмбеддинги не уверены
(маржа между top-1 и top-2 меньше MARGIN_THRESHOLD).

Два режима:
  1. --mode tie (по умолчанию): LLM выбирает только для ключей с малой
     маржой базовой модели, среди её top-3 кандидатов;
     если ответ LLM не входит в top-3 — оставляется top-1 базовой модели.
  2. --mode full: LLM выбирает среди всех кандидатов (медленно и дороже).

Данные читаются офлайн (как experiments.py): gold.csv + scores-файл
базовой модели, БД не нужна. Результаты и кэш ответов LLM пишутся в
LLM_CACHE (JSONL), при повторном запуске пропускаются уже отвечённые ключи.

LLM-доступ — любой OpenAI-совместимый API, настраивается переменными
окружения (см. LLM_* ниже), например:
  export LLM_API_BASE=https://api.example.com/v1
  export LLM_API_KEY=sk-...
  export LLM_MODEL=qwen3-8b

Запуск:
  python -m evaluation.llm_rerank                       # tie-режим по rubert
  python -m evaluation.llm_rerank --mode full           # все ключи, все кандидаты
  python -m evaluation.llm_rerank --base results/file_store/ai-forever/ru-en-RoSBERTa_scores.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path

log = logging.getLogger("llm_rerank")

GOLD_PATH = "data/gold.csv"
DEFAULT_BASE = "results/file_store/sergeyzh/rubert-large-uncased-sts_scores.csv"
LLM_CACHE = "llm_answers_cache.jsonl"

# --- доступ к LLM (OpenAI-совместимый) ---
LLM_API_BASE = os.environ.get("LLM_API_BASE", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "60"))

# --- стратегия ---
MARGIN_THRESHOLD = 0.02   # при меньшей марже top1-top2 зовём LLM
TOP_K_LLM = 3             # LLM выбирает среди top-3 кандидатов


# -------------------------------------------------------------------------
# Чтение данных
# -------------------------------------------------------------------------

def norm(s) -> str:
    return " ".join(str(s or "").split())


def _read_rows(path, delim=";"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f, delimiter=delim)
        next(r, None)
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


# -------------------------------------------------------------------------
# Промпт и вызов LLM
# -------------------------------------------------------------------------

def build_prompt(word, wg, syn, cands):
    lines = [
        f'Слово «{word}» в словаре имеет значение: «{wg}».',
        f'Ниже перечислены варианты значений слова-синонима «{syn}»:',
    ]
    for i, c in enumerate(cands, 1):
        lines.append(f'{i}. {c}')
    lines.append(
        f'Какой вариант значения «{syn}» описывает ТО ЖЕ самое понятие, '
        f'что и значение «{wg}» слова «{word}»? '
        f'Сравни каждый вариант с исходным значением и ответь '
        f'последней строкой строго в формате: ОТВЕТ: <номер>'
    )
    return "\n".join(lines)


def parse_answer(content, n):
    import re
    if not content:
        return None
    m = re.findall(r"ОТВЕТ\s*[:\.]?\s*(\d+)", content, flags=re.IGNORECASE)
    for tok in reversed(m):
        if 1 <= int(tok) <= n:
            return int(tok) - 1
    for tok in reversed(content.split()):
        if tok.isdigit() and 1 <= int(tok) <= n:
            return int(tok) - 1
    return None


def call_llm(prompt):
    """Вызов OpenAI-совместимого API. Возвращает текст или None."""
    if not LLM_API_BASE:
        # фолбэк: локальный ollama (api base по умолчанию)
        import subprocess
        try:
            out = subprocess.run(
                ["ollama", "run", LLM_MODEL, prompt],
                capture_output=True, timeout=LLM_TIMEOUT, text=True)
            return out.stdout.strip() or None
        except Exception as e:
            log.error("ollama недоступен: %s", e)
            return None
    import requests
    try:
        r = requests.post(
            f"{LLM_API_BASE.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            json={
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=LLM_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        log.error("LLM вызов не удался: %s", e)
        return None


# -------------------------------------------------------------------------
# Основной прогон
# -------------------------------------------------------------------------

def run(base_scores_path, mode="tie", margin=MARGIN_THRESHOLD, top_k=TOP_K_LLM):
    gold = load_gold(GOLD_PATH)
    base = load_scores(base_scores_path)
    keys = [k for k in gold if base.get(k)]

    cache = {}
    if Path(LLM_CACHE).exists():
        for line in Path(LLM_CACHE).read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
                cache[d["key"]] = d
            except Exception:
                pass

    n_base_only, n_llm_asked = 0, 0
    f = open(LLM_CACHE, "a", encoding="utf-8")
    correct = 0
    for k in keys:
        cands = base[k]
        ranked = sorted(cands, key=lambda t: -(t[1] or 0))
        gold_set = set(gold[k])

        need_llm = False
        chosen = ranked[0][0]
        if mode == "full":
            need_llm = len(cands) > 1
        else:
            margin_k = (ranked[0][1] or 0) - (ranked[1][1] or 0) if len(ranked) > 1 else 1.0
            need_llm = len(cands) > 1 and margin_k < margin
        if need_llm:
            n_llm_asked += 1
            top_cands = [c for c, _ in ranked[:top_k]] if mode == "tie" else [c for c, _ in ranked]
            kk = "||".join(k) + f"||{len(top_cands)}"
            rec = cache.get(kk)
            if rec is None:
                prompt = build_prompt(k[0], k[1], k[2], top_cands)
                content = call_llm(prompt)
                idx = parse_answer(content, len(top_cands))
                rec = {"key": kk, "answer": (content or "")[-400:], "idx": idx}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                cache[kk] = rec
                time.sleep(0.5)
            idx = rec.get("idx")
            if idx is not None and idx < len(top_cands):
                pick = top_cands[idx]
                # принимаем выбор LLM, только если он среди top_k базовой модели
                if mode == "tie" and norm(pick) in {norm(c) for c, _ in ranked[:top_k]}:
                    chosen = pick
                elif mode == "full":
                    chosen = pick
        else:
            n_base_only += 1
        if norm(chosen) in gold_set:
            correct += 1
    f.close()

    print(f"\nБазовая модель: {base_scores_path}")
    print(f"Режим: {mode}; маржа < {margin} (tie) / все ключи (full)")
    print(f"К ключей LLM не потребовался: {n_base_only}; обращений к LLM: {n_llm_asked}")
    print(f"ИТОГ top-1: {correct}/{len(keys)} = {correct / len(keys):.3f}")
    print(f"Кэш ответов LLM: {LLM_CACHE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE,
                    help="scores-файл базовой эмбеддинг-модели")
    ap.add_argument("--mode", default="tie", choices=["tie", "full"])
    ap.add_argument("--margin", type=float, default=MARGIN_THRESHOLD)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    run(args.base, args.mode, args.margin)


if __name__ == "__main__":
    main()
