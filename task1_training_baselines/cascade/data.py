"""Evaluation data for the cascade: question, options, gold letter, language, question type.

Reads any jsonl in the project format ({id, language, prompt, answer, ...}): gold/dev_gold.jsonl,
data_cleaning/output/test_annotated.jsonl, the Slovak test split. The prompt is parsed with the
same parser as the data-cleaning pipeline, so question and options are identical to the ones there.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # task1_training_baselines/
sys.path.insert(0, str(ROOT / "data_cleaning"))
import common as dc  # noqa: E402  (data_cleaning/common.py: parse_prompt, standard_prompt, LANGUAGE_PROMPTS)

DATASETS = {
    "dev_gold": ROOT / "gold" / "dev_gold.jsonl",
    "test": ROOT / "data_cleaning" / "output" / "test_annotated.jsonl",
}
KEEP_FIELDS = ("agreement_group", "source")

# A "real" number: two or more digits, or a decimal / percentage ("5%", "0.73", "1,200", "12").
# Single digits alone ("Principle 1", "Group 2") do not count. Works for Arabic-Indic and
# Devanagari digits too (\d is Unicode-aware).
NUMBER_RE = re.compile(r"\d[\d,]*\.\d+|\d+\s?%|\d{2,}[\d,]*")
ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def question_type(question: str, options: list[tuple[str, str]]) -> str:
    """'calc' or 'concept' - a fixed heuristic, decided before looking at any results.

    calc = most options are short numeric answers (a number and at most 3 words, e.g. "$4,000 unfavorable"),
           or the question itself contains at least two numbers (data for a calculation).
    It is used for the breakdown of results and to decide where program-of-thought votes count.
    """
    numeric_opts = sum(1 for _, t in options if NUMBER_RE.search(t) and len(ALPHA_WORD_RE.findall(t)) <= 3)
    if numeric_opts * 2 >= len(options) or len(NUMBER_RE.findall(question)) >= 2:
        return "calc"
    return "concept"


def load(path_or_name: str, limit: int | None = None, per_language: int | None = None) -> list[dict]:
    path = DATASETS.get(path_or_name, Path(path_or_name))
    rows = []
    seen: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("exclude_from_eval"):
                continue
            question, options = dc.parse_prompt(r["prompt"])
            if question is None or not options:
                raise ValueError(f"{r['id']}: prompt could not be parsed")
            letters = [l for l, _ in options]
            if letters != list(dc.LETTERS[: len(letters)]):
                raise ValueError(f"{r['id']}: option letters {letters} are not A..N")
            lang = r.get("language", "english")
            if per_language is not None:
                if seen.get(lang, 0) >= per_language:
                    continue
                seen[lang] = seen.get(lang, 0) + 1
            rows.append({
                "id": r["id"], "language": lang, "question": question.strip(), "options": options,
                "gold": str(r.get("answer", "")).strip().upper()[:1] or None,
                "qtype": question_type(question, options),
                **{k: r[k] for k in KEEP_FIELDS if k in r},
            })
            if limit is not None and len(rows) >= limit:
                break
    return rows


def options_block(options: list[tuple[str, str]]) -> str:
    return "\n".join(f"{l}. {t}" for l, t in options)


def standard_prompt(row: dict, options: list[tuple[str, str]] | None = None) -> str:
    """The training/baseline prompt (instruction header in the question's language)."""
    lang = row["language"] if row["language"] in dc.LANGUAGE_PROMPTS else "english"
    return dc.standard_prompt(lang, row["question"], options if options is not None else row["options"])
