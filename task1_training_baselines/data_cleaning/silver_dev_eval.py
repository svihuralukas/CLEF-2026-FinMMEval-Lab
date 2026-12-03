#!/usr/bin/env python3
"""Measure how accurate our silver-labelling procedure is, using the golden dev set.

Idea: label the 338 dev questions with the same three LLMs and the same procedure as the
test set, then compare the resulting silver labels with the official dev gold answers.
The accuracy per agreement group (unanimous / majority / manual) is then an estimate of
how reliable the corresponding test labels are.

Run from task1_training_baselines/ (all files live in gold/dev_labeling/, git-ignored):

  1) python data_cleaning/silver_dev_eval.py prepare
       -> gold/dev_labeling/dev_for_labeling.jsonl
          same fields and prompt template as the test file the LLMs labelled
          (English instruction header for every language), "answer" left empty.
  2) label that file with Claude, GPT and Gemini exactly as the test set was labelled and save
       gold/dev_labeling/{claude,gpt,gemini}_dev_labeled.jsonl      (one row per id, field "answer" = letter)
  3) python data_cleaning/silver_dev_eval.py sheet
       -> gold/dev_labeling/dev_resolution_sheet.csv
          every question where the LLMs disagree, with the three votes but WITHOUT the gold answer.
          Fill column "resolved" the same way the test disagreements were resolved (blind to gold).
  4) python data_cleaning/silver_dev_eval.py evaluate
       -> gold/dev_labeling/dev_silver_accuracy.json / .md, dev_silver_vs_gold.csv
          accuracy of the silver labels and of each LLM vs gold: overall, per language,
          per agreement group (unanimous / majority / manual), and the majority group split
          into "resolved = LLM majority" vs "majority overridden".

The step 4 numbers are aggregate statistics; they may go into the report, the per-item files may not.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from common import (DEV_FILE, GOLD_DIR, LETTERS, LLM_NAMES, TEST_FILE, parse_prompt, read_jsonl, write_csv,
                    write_json, write_jsonl)

WORK = GOLD_DIR / "dev_labeling"


def test_template_header() -> str:
    """Instruction header used in the test file that the LLMs labelled (taken from the file itself)."""
    first = json.loads(TEST_FILE.read_text(encoding="utf-8").splitlines()[0])
    return first["prompt"].split("Question:\n", 1)[0]


def prepare() -> None:
    dev, _ = read_jsonl(DEV_FILE)
    header = test_template_header()
    out = []
    for r in dev:
        q, opts = parse_prompt(r["prompt"])
        prompt = f"{header}Question:\n{q}\n\nOptions:\n" + "\n".join(f"{l}. {t}" for l, t in opts) + "\n\nAnswer:"
        out.append({"id": r["id"], "source": r["source"], "language": r["language"], "prompt": prompt,
                    "answer": "", "num_choices": r["num_choices"], "split": "dev"})
    write_jsonl(WORK / "dev_for_labeling.jsonl", out)
    print(f"[silver-dev] wrote {WORK / 'dev_for_labeling.jsonl'} ({len(out)} rows, header = test header)")


def load_votes(dev_ids: set[str], nc: dict[str, int]) -> dict[str, dict[str, str]]:
    votes = {}
    for n in LLM_NAMES:
        path = WORK / f"{n}_dev_labeled.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        rows, problems = read_jsonl(path, tolerant=True)
        a = {r["id"]: str(r.get("answer", "")).strip().upper() for r in rows}
        miss, extra = dev_ids - set(a), set(a) - dev_ids
        bad = [i for i in dev_ids & set(a) if a[i] not in LETTERS[: nc[i]]]
        if miss or extra or bad:
            raise SystemExit(f"{n}: missing {len(miss)}, extra {len(extra)}, invalid letters {len(bad)} "
                             f"(e.g. {sorted(miss)[:2]} {sorted(extra)[:2]} {sorted(bad)[:2]})")
        if problems:
            print(f"[silver-dev] {n}: {len(problems)} lines needed JSON escape repair")
        votes[n] = a
    return votes


def group_of(v: list[str]) -> str:
    return {1: "unanimous", 2: "majority", 3: "manual"}[len(set(v))]


def sheet() -> None:
    dev, _ = read_jsonl(DEV_FILE)
    ids = {r["id"] for r in dev}
    votes = load_votes(ids, {r["id"]: r["num_choices"] for r in dev})
    out = []
    for r in dev:
        v = [votes[n][r["id"]] for n in LLM_NAMES]
        g = group_of(v)
        if g == "unanimous":
            continue
        q, opts = parse_prompt(r["prompt"])
        top, cnt = Counter(v).most_common(1)[0]
        out.append({"id": r["id"], "language": r["language"], "group": g, **dict(zip(LLM_NAMES, v)),
                    "llm_majority": top if cnt >= 2 else "", "resolved": "",
                    "question": q, "options": "\n".join(f"{l}. {t}" for l, t in opts)})
    write_csv(WORK / "dev_resolution_sheet.csv", out,
              ["id", "language", "group", *LLM_NAMES, "llm_majority", "resolved", "question", "options"])
    print(f"[silver-dev] {len(out)} questions to resolve -> {WORK / 'dev_resolution_sheet.csv'} "
          f"({dict(Counter(o['group'] for o in out))})")


def acc(rows: list[dict], key: str) -> dict:
    n = len(rows)
    c = sum(1 for r in rows if r[key] == r["gold"])
    return {"n": n, "correct": c, "accuracy": round(c / n, 4) if n else None}


def evaluate() -> None:
    dev, _ = read_jsonl(DEV_FILE)
    ids = {r["id"] for r in dev}
    votes = load_votes(ids, {r["id"]: r["num_choices"] for r in dev})
    resolved = {}
    sp = WORK / "dev_resolution_sheet.csv"
    if sp.exists():
        with sp.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["resolved"].strip():
                    resolved[row["id"]] = row["resolved"].strip().upper()
    rows, unresolved = [], []
    for r in dev:
        v = [votes[n][r["id"]] for n in LLM_NAMES]
        g = group_of(v)
        top, cnt = Counter(v).most_common(1)[0]
        if g == "unanimous":
            silver = v[0]
        elif r["id"] in resolved:
            silver = resolved[r["id"]]
        else:
            unresolved.append(r["id"])
            continue
        sub = g if g != "majority" else ("majority:resolved=llm_majority" if silver == top else "majority:overridden")
        rows.append({"id": r["id"], "language": r["language"], "gold": r["answer"], "silver": silver,
                     **dict(zip(LLM_NAMES, v)), "llm_majority": top if cnt >= 2 else "", "group": g, "subgroup": sub})
    if unresolved:
        raise SystemExit(f"{len(unresolved)} disagreements have no 'resolved' value in {sp} "
                         f"(e.g. {unresolved[:3]}); run 'sheet' and fill them in first.")
    langs = sorted({r["language"] for r in rows})
    groups = ("unanimous", "majority", "manual")
    rep = {
        "n": len(rows),
        "silver_overall": acc(rows, "silver"),
        "silver_by_language": {l: acc([r for r in rows if r["language"] == l], "silver") for l in langs},
        "silver_by_group": {g: acc([r for r in rows if r["group"] == g], "silver") for g in groups},
        "silver_by_subgroup": {s: acc([r for r in rows if r["subgroup"] == s], "silver")
                               for s in sorted({r["subgroup"] for r in rows})},
        "silver_by_group_language": {g: {l: acc([r for r in rows if r["group"] == g and r["language"] == l], "silver")
                                         for l in langs} for g in groups},
        "llm_overall": {n: acc(rows, n) for n in LLM_NAMES},
        "llm_by_language": {n: {l: acc([r for r in rows if r["language"] == l], n) for l in langs} for n in LLM_NAMES},
        "group_sizes": dict(Counter(r["group"] for r in rows)),
    }
    write_csv(WORK / "dev_silver_vs_gold.csv", rows, list(rows[0].keys()))
    write_json(WORK / "dev_silver_accuracy.json", rep)

    def line(name, a):
        return f"| {name} | {a['n']} | {a['correct']} | {a['accuracy']:.1%} |" if a["n"] else f"| {name} | 0 | – | – |"
    md = ["# Presnosť silver labelov na golden dev sade", "",
          "| skupina | n | správne | accuracy |", "|---|---:|---:|---:|", line("**silver – celkovo**", rep["silver_overall"])]
    md += [line(f"silver – {l}", a) for l, a in rep["silver_by_language"].items()]
    md += [line(f"silver – {g}", a) for g, a in rep["silver_by_group"].items()]
    md += [line(f"silver – {s}", a) for s, a in rep["silver_by_subgroup"].items() if s.startswith("majority:")]
    md += [line(f"{n} – celkovo", a) for n, a in rep["llm_overall"].items()]
    md += ["", "| LLM | " + " | ".join(langs) + " |", "|---|" + "---:|" * len(langs)]
    md += [f"| {n} | " + " | ".join(f"{rep['llm_by_language'][n][l]['accuracy']:.1%}" for l in langs) + " |"
           for n in LLM_NAMES]
    (WORK / "dev_silver_accuracy.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[silver-dev] silver accuracy {rep['silver_overall']}; by group {rep['silver_by_group']}")
    print(f"[silver-dev] wrote {WORK / 'dev_silver_accuracy.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "sheet", "evaluate"))
    cmd = ap.parse_args().command
    {"prepare": prepare, "sheet": sheet, "evaluate": evaluate}[cmd]()
