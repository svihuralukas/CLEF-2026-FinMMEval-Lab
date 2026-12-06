#!/usr/bin/env python
"""Figures and aggregate analyses for the stage-2 report, from the per-question phase-2 outputs.

Input is the phase-2 output folder of the notebook (eval/ and texts/; kept off the public repo because the dev-set
files contain gold answers). Output: PDF figures in --fig-dir and one JSON of aggregate numbers (no per-question
data), which the report quotes.

  python stage2/report/make_figures.py --phase2 <.../phase2> --dev-gold dev_gold.jsonl \
      --fig-dir stage2/report/figures --out stage2/report/analysis.json
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "method"))
from cot import parse_answer  # noqa: E402

LANGS = ["arabic", "chinese", "english", "hindi"]
LETTERS = "ABCDE"
NAMES = {"E0": "Stage-1 baseline", "B1_deb": "Letters + rot.", "Mp_deb": "Distilled, letters + rot.",
         "M_vote": "Distilled CoT + vote", "T_vote": "Teacher + vote"}
COLORS = {"E0": "#9e9e9e", "B1_deb": "#2b7bd6", "Mp_deb": "#7fb3ea", "M_vote": "#e8692e", "T_vote": "#4a4a4a"}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def load_eval(phase2, set_name, run):
    return json.loads((phase2 / "eval" / set_name / run / "eval_qwen_lora.json").read_text(encoding="utf-8"))["preds"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def acc_by_lang(preds):
    out = {}
    for lang in LANGS:
        rows = [p for p in preds if p["language"] == lang]
        k, n = sum(p["ok"] for p in rows), len(rows)
        lo, hi = wilson(k, n)
        out[lang] = (100 * k / n, 100 * lo, 100 * hi, n)
    return out


def bar_chart(phase2, set_name, runs, path, random_level=None):
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    width = 0.8 / len(runs)
    for i, run in enumerate(runs):
        a = acc_by_lang(load_eval(phase2, set_name, run))
        xs = [j + (i - (len(runs) - 1) / 2) * width for j in range(len(LANGS))]
        vals = [a[l][0] for l in LANGS]
        err = [[a[l][0] - a[l][1] for l in LANGS], [a[l][2] - a[l][0] for l in LANGS]]
        ax.bar(xs, vals, width * 0.92, color=COLORS[run], label=NAMES[run], yerr=err, capsize=1.5,
               error_kw={"elinewidth": 0.6, "capthick": 0.6})
        for x, v in zip(xs, vals):
            ax.text(x, 2, f"{v:.0f}", ha="center", va="bottom", fontsize=6, color="white", rotation=90)
    if random_level:
        for j, lang in enumerate(LANGS):
            ax.hlines(random_level[lang], j - 0.45, j + 0.45, colors="#555555", linestyles="dashed", linewidth=0.7)
    n = acc_by_lang(load_eval(phase2, set_name, runs[0]))
    ax.set_xticks(range(len(LANGS)), [f"{l.capitalize()}\n(n={n[l][3]})" for l in LANGS])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncol=len(runs), fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion(preds):
    m = [[0] * 5 for _ in range(5)]
    for p in preds:
        m[LETTERS.index(p["gold"])][LETTERS.index(p["pred"])] += 1
    return m


def confusion_figure(phase2, set_name, runs, path, row_label):
    fig, axes = plt.subplots(1, len(runs), figsize=(1.75 * len(runs), 2.0))
    mats = {}
    for ax, run in zip(axes, runs):
        m = confusion(load_eval(phase2, set_name, run))
        mats[run] = m
        k = 5 if any(m[4]) or any(r[4] for r in m) else 4
        sub = [row[:k] for row in m[:k]]
        ax.imshow(sub, cmap="Blues", vmin=0, vmax=max(max(r) for r in sub))
        top = max(max(r) for r in sub)
        for i in range(k):
            for j in range(k):
                if sub[i][j]:
                    ax.text(j, i, sub[i][j], ha="center", va="center", fontsize=6.5,
                            color="white" if sub[i][j] > 0.55 * top else "black")
        ax.set_xticks(range(k), LETTERS[:k])
        ax.set_yticks(range(k), LETTERS[:k])
        ax.tick_params(length=0, labelsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(NAMES[run], fontsize=7.5)
        ax.set_xlabel("Predicted", fontsize=7)
    axes[0].set_ylabel(row_label, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return mats


def vote_analysis(phase2, set_name, run):
    """Accuracy by how strongly the rotations agree (questions with more than one rotation)."""
    groups = collections.defaultdict(lambda: [0, 0])
    for p in load_eval(phase2, set_name, run):
        if p["rotations"] < 2:
            continue
        top = collections.Counter(p["votes"]).most_common(1)[0][1]
        share = top / len(p["votes"])
        key = "unanimous" if share == 1 else ("majority" if share > 0.5 else "no majority")
        groups[key][0] += int(p["ok"])
        groups[key][1] += 1
    return {k: {"n": n, "acc": round(100 * c / n, 1)} for k, (c, n) in groups.items()}


def rotation_analysis(phase2, set_name, run, gold_rows):
    """Per generated solution: was 'Answer: X' found, and accuracy of the solutions with and without it."""
    gold = {r["id"]: r for r in gold_rows}
    stat = collections.defaultdict(lambda: [0, 0])
    path = phase2 / "texts" / f"{run}_{set_name}.jsonl"
    for line in open(path, encoding="utf-8"):
        t = json.loads(line)
        r = gold[t["id"]]
        n = int(r["num_choices"])
        for text, vote in zip(t["texts"], t["votes"]):
            key = "parsed" if parse_answer(text, n) else "fallback"
            stat[key][0] += int(vote == r["answer"].strip().upper()[:1])
            stat[key][1] += 1
    return {k: {"n": n, "acc": round(100 * c / n, 1)} for k, (c, n) in stat.items()}


def random_level(rows):
    out = {}
    for lang in LANGS:
        sub = [r for r in rows if r["language"] == lang]
        out[lang] = 100 * sum(1 / int(r["num_choices"]) for r in sub) / len(sub)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase2", required=True, type=Path)
    ap.add_argument("--dev-gold", required=True, type=Path)
    ap.add_argument("--silver", required=True, type=Path, help="silver-labelled final test (stage 1)")
    ap.add_argument("--fig-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    dev = [json.loads(l) for l in open(args.dev_gold, encoding="utf-8") if l.strip()]
    silver = [json.loads(l) for l in open(args.silver, encoding="utf-8") if l.strip()]

    bar_chart(args.phase2, "dev_gold", ["E0", "B1_deb", "M_vote", "T_vote"], args.fig_dir / "dev_by_language.pdf",
              random_level(dev))
    bar_chart(args.phase2, "silver_test", ["E0", "B1_deb", "Mp_deb", "M_vote"],
              args.fig_dir / "silver_by_language.pdf", random_level(silver))
    res = {"random_level": {"dev_gold": random_level(dev), "silver_test": random_level(silver)}}
    res["confusion_dev_gold"] = confusion_figure(args.phase2, "dev_gold", ["E0", "B1_deb", "M_vote", "T_vote"],
                                                 args.fig_dir / "confusion_dev.pdf", "Gold label")
    res["confusion_silver_test"] = confusion_figure(args.phase2, "silver_test", ["E0", "B1_deb", "M_vote"],
                                                    args.fig_dir / "confusion_silver.pdf", "Silver label")
    res["vote_agreement"] = {f"{s}/{r}": vote_analysis(args.phase2, s, r)
                             for s in ("dev_gold", "silver_test") for r in ("M_vote", "M_s2_vote")}
    res["vote_agreement"]["dev_gold/T_vote"] = vote_analysis(args.phase2, "dev_gold", "T_vote")
    res["solutions"] = {"dev_gold/M": rotation_analysis(args.phase2, "dev_gold", "M", dev),
                        "silver_test/M": rotation_analysis(args.phase2, "silver_test", "M", silver),
                        "dev_gold/T": rotation_analysis(args.phase2, "dev_gold", "T", dev)}
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("confusion")}, indent=1))


if __name__ == "__main__":
    main()
