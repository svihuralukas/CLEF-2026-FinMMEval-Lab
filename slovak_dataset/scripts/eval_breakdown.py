#!/usr/bin/env python3
"""Accuracy of model runs on the Slovak test set, broken down by the annotation labels.

Input: eval_<model>_<variant>.json files written by task1_training_baselines/evaluate_models.py
(run with --data slovak_dataset/data/sk_nbs_test_final.jsonl --split all) and the annotated test set.

    python slovak_dataset/scripts/eval_breakdown.py results/sk_test/eval_*.json \
        --out slovak_dataset/reports/model_results_by_label.md

Groups: all, fin_only (without vseobecne_pravo), typ_otazky, zavislost_od_SR, NBS level, sector,
annotated difficulty. Every cell: accuracy % [95 % Wilson interval] (n). Random guess = 20 %.
Only question ids, no question texts, are read from the runs.
"""
import argparse
import json
import math
from pathlib import Path

from common import DATA, read_jsonl

GROUPS = [("typ_otazky", "question type"), ("zavislost_od_SR", "depends on Slovakia"),
          ("level", "NBS exam level"), ("sector", "sector"), ("narocnost", "annotated difficulty")]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cell(oks):
    n, k = len(oks), sum(oks)
    if n == 0:
        return "–"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] ({n})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--test", default=str(DATA / "sk_nbs_test_final.jsonl"))
    ap.add_argument("--out", help="markdown output file")
    a = ap.parse_args()
    test = {r["id"]: r for r in read_jsonl(Path(a.test))}
    runs = {}
    for p in a.runs:
        preds = {x["id"]: bool(x["ok"]) for x in json.load(open(p, encoding="utf-8"))["preds"] if x["id"] in test}
        missing = set(test) - set(preds)
        if missing:
            raise SystemExit(f"{p}: {len(missing)} test ids missing (did you run on {a.test} with --split all?)")
        runs[Path(p).stem.removeprefix("eval_")] = preds
    names = list(runs)
    rows = [("**all**", list(test)),
            ("**fin_only**", [i for i, r in test.items() if r["typ_otazky"] != "vseobecne_pravo"])]
    for key, label in GROUPS:
        for v in sorted({str(r[key]) for r in test.values()}):
            rows.append((f"{label}: {v}", [i for i, r in test.items() if str(r[key]) == v]))
    lines = ["# Model accuracy on the Slovak NBS test set by annotation label", "",
             f"Test file: `{Path(a.test).name}` ({len(test)} questions). Accuracy % [95 % Wilson] (n). "
             "Random guess = 20 %.", "",
             "| group | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for label, ids in rows:
        lines.append(f"| {label} | " + " | ".join(cell([runs[n][i] for i in ids]) for n in names) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
