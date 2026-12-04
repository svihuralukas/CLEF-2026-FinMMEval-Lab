#!/usr/bin/env python
"""
Compare evaluation runs (eval_<model>_<variant>.json from evaluate_models.py) on the same questions.

For every run: accuracy with a 95% Wilson interval, overall, per language and the macro
average over languages. For every run against the reference run (the first one, or
--ref): accuracy difference, exact McNemar test on the paired per-question results and
a paired bootstrap 95% interval of the difference.

Example (stage 2, phase 1: stage-1 adapter E0 vs adapter trained on the cleaned data E1):
  python stage2/compare_runs.py eval/dev_gold/E0/eval_qwen_lora.json eval/dev_gold/E1/eval_qwen_lora.json \
      --out stats/dev_gold_qwen.json

Runs are matched by question id; only ids present in every run are compared.
A run is named after its file (eval_qwen_lora.json -> qwen_lora); if two files share that name,
parent folders are added until they differ (E0/qwen_lora vs E1/qwen_lora).
--group-by splits the questions by another per-question field, e.g. source.
The --out file holds only aggregate numbers (no per-question answers).
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value; b, c = discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_diff(a, b, iters, seed):
    """95% interval of mean(b) - mean(a) over resampled questions (paired)."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters) - 1]


def load_run(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {p["id"]: p for p in data["preds"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="eval_*.json files")
    ap.add_argument("--ref", help="Reference run name (file name without 'eval_' and '.json'); default = first run")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", help="Optional JSON file for all numbers")
    ap.add_argument("--group-by", default="language",
                    help="Per-question field used for the groups and the macro average (default: language)")
    args = ap.parse_args()

    paths = [Path(p) for p in args.runs]
    short = [p.stem.removeprefix("eval_") for p in paths]
    depth = 0
    while len(set(short)) != len(short):          # add parent folders until the names differ
        depth += 1
        if depth > max(len(p.parts) for p in paths):
            raise SystemExit(f"Run names are not unique even with their folders: {short}")
        short = ["/".join([*p.parent.parts[-depth:], p.stem.removeprefix("eval_")]) for p in paths]
    runs = {n: load_run(p) for n, p in zip(short, paths)}
    names = list(runs)
    ref = args.ref or names[0]
    if ref not in runs:
        raise SystemExit(f"--ref {ref} not among runs: {names}")

    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    dropped = {n: len(r) - len(ids) for n, r in runs.items() if len(r) != len(ids)}
    if dropped:
        print(f"Warning: ids not shared by all runs were skipped: {dropped}")
    lang_of = {i: str(runs[ref][i].get(args.group_by, "unknown")) for i in ids}
    langs = sorted(set(lang_of.values()))
    groups = {"ALL": ids, **{l: [i for i in ids if lang_of[i] == l] for l in langs}}

    out = {"n_questions": len(ids), "reference": ref, "group_by": args.group_by, "runs": {}, "vs_reference": {}}

    print(f"\nQuestions compared: {len(ids)}   reference: {ref}\n")
    print(f"{'run':<34} {'group':<10} {'n':>4} {'acc':>7}  95% Wilson")
    for name in names:
        res = {}
        for g, gids in groups.items():
            k = sum(runs[name][i]["ok"] for i in gids)
            lo, hi = wilson(k, len(gids))
            res[g] = {"correct": k, "n": len(gids), "acc": k / len(gids), "ci95": [lo, hi]}
            print(f"{name:<34} {g:<10} {len(gids):>4} {k / len(gids):>7.3f}  [{lo:.3f}, {hi:.3f}]")
        res["macro_avg"] = sum(res[l]["acc"] for l in langs) / len(langs)
        print(f"{name:<34} {'macro':<10} {'':>4} {res['macro_avg']:>7.3f}\n")
        out["runs"][name] = res

    print(f"{'run vs ' + ref:<34} {'group':<10} {'diff':>7}  {'bootstrap 95%':<18} {'b/c':>7} {'McNemar p':>10}")
    for name in names:
        if name == ref:
            continue
        res = {}
        for g, gids in groups.items():
            a = [int(runs[ref][i]["ok"]) for i in gids]
            b = [int(runs[name][i]["ok"]) for i in gids]
            only_ref = sum(x and not y for x, y in zip(a, b))
            only_run = sum(y and not x for x, y in zip(a, b))
            diff = (sum(b) - sum(a)) / len(gids)
            lo, hi = bootstrap_diff(a, b, args.bootstrap, args.seed)
            p = mcnemar_exact(only_ref, only_run)
            res[g] = {"diff": diff, "bootstrap_ci95": [lo, hi], "only_ref_correct": only_ref,
                      "only_run_correct": only_run, "mcnemar_p": p}
            print(f"{name:<34} {g:<10} {diff:>+7.3f}  [{lo:+.3f}, {hi:+.3f}]  {only_ref:>3}/{only_run:<3} {p:>10.4f}")
        out["vs_reference"][name] = res
        print()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
