#!/usr/bin/env python
"""Error analysis of a direct-scoring run - CPU only.

Run from task1_training_baselines/:
  python cascade/analyze.py --run-dir results/cascade/dev_gold --data dev_gold

Reads <run-dir>/direct.jsonl (letter probabilities for every cyclic shift of the options) and reports,
for the original order (`direct`) and the shift average (`direct_perm`):
  * position bias: how often each letter is predicted vs how often it is the gold answer,
    and the accuracy when the gold answer is at each position
  * calibration: accuracy per confidence bin and the expected calibration error (ECE)
  * selective accuracy: share of questions with confidence >= tau and the accuracy on them
    (the questions a cascade would answer without escalating)
  * accuracy per language, per question type and per number of options
Writes <run-dir>/analysis.json and prints a short report.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from fuse import argmax, load_run, mean_dists  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BINS = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0001]


def position_bias(rows, preds):
    pred_c = Counter(preds[r["id"]] for r in rows)
    gold_c = Counter(r["gold"] for r in rows)
    by_gold = defaultdict(list)
    for r in rows:
        by_gold[r["gold"]].append(preds[r["id"]] == r["gold"])
    letters = sorted(set(pred_c) | set(gold_c))
    n = len(rows)
    return {L: {"pred_share": round(pred_c[L] / n, 4), "gold_share": round(gold_c[L] / n, 4),
                "acc_when_gold": round(sum(by_gold[L]) / len(by_gold[L]), 4) if by_gold[L] else None,
                "n_gold": len(by_gold[L])} for L in letters}


def calibration(rows, conf, preds):
    bins = []
    ece = 0.0
    for lo, hi in zip(BINS, BINS[1:]):
        sel = [r for r in rows if lo <= conf[r["id"]] < hi]
        if not sel:
            continue
        acc = sum(preds[r["id"]] == r["gold"] for r in sel) / len(sel)
        mc = sum(conf[r["id"]] for r in sel) / len(sel)
        ece += len(sel) / len(rows) * abs(acc - mc)
        bins.append({"bin": f"[{lo:.1f},{min(hi, 1):.1f})", "n": len(sel), "acc": round(acc, 4),
                     "mean_conf": round(mc, 4)})
    return {"bins": bins, "ece": round(ece, 4)}


def selective(rows, conf, preds):
    out = []
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        sel = [r for r in rows if conf[r["id"]] >= t]
        acc = sum(preds[r["id"]] == r["gold"] for r in sel) / len(sel) if sel else None
        out.append({"tau": t, "coverage": round(len(sel) / len(rows), 4),
                    "acc": None if acc is None else round(acc, 4), "n": len(sel)})
    return out


def groups(rows, preds):
    g = defaultdict(list)
    for r in rows:
        ok = preds[r["id"]] == r["gold"]
        for k in ("ALL", r["language"], f"type:{r['qtype']}", f"options:{len(r['options'])}"):
            g[k].append(ok)
    return {k: {"acc": round(sum(v) / len(v), 4), "n": len(v)} for k, v in sorted(g.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data", default="dev_gold")
    args = ap.parse_args()

    rows, direct, _, _ = load_run(Path(args.run_dir), args.data)
    rows = [r for r in rows if r["gold"]]
    report = {}
    for name in ("direct", "direct_perm"):
        preds, conf = {}, {}
        for r in rows:
            probs = direct[r["id"]]["probs"]
            dist = probs[0] if name == "direct" else mean_dists(probs)
            preds[r["id"]] = D.dc.LETTERS[argmax(dist, dist)]
            conf[r["id"]] = max(dist)
        report[name] = {"groups": groups(rows, preds), "position_bias": position_bias(rows, preds),
                        "calibration": calibration(rows, conf, preds), "selective": selective(rows, conf, preds)}
    # how often the answer changes between shifts (instability of the original-order answer)
    flips = [len({argmax(p, p) for p in direct[r["id"]]["probs"]}) > 1 for r in rows]
    report["answer_changes_across_shifts"] = round(sum(flips) / len(flips), 4)

    out = Path(args.run_dir) / "analysis.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for name in ("direct", "direct_perm"):
        rep = report[name]
        print(f"\n== {name}: accuracy {rep['groups']['ALL']['acc']:.3f}  ECE {rep['calibration']['ece']:.3f}")
        print("  letter  predicted  gold   acc-when-gold")
        for L, v in rep["position_bias"].items():
            acc = "-" if v["acc_when_gold"] is None else f"{v['acc_when_gold']:.3f}"
            print(f"  {L:<6}  {v['pred_share']:>9.3f}  {v['gold_share']:.3f}  {acc:>8} (n={v['n_gold']})")
        print("  " + "  ".join(f"{k}={v['acc']:.3f}" for k, v in rep["groups"].items() if k != "ALL"))
        print("  confidence >= tau: " + "  ".join(
            f"{x['tau']}: {x['coverage']:.0%} answered, acc {x['acc'] if x['acc'] is None else round(x['acc'], 3)}"
            for x in rep["selective"]))
        print("  calibration: " + "  ".join(f"{b['bin']} n={b['n']} acc={b['acc']:.2f}" for b in rep["calibration"]["bins"]))
    print(f"\nanswer differs between at least two shifts: {report['answer_changes_across_shifts']:.1%} of questions")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
