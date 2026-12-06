#!/usr/bin/env python
"""Build the stage-2 method training file from the cleaned train (T1) and the Slovak NBS train.

Changes against T1, nothing else:
  1. option shuffling: every training question gets its options in a random order (answer letter remapped),
     so the answer letters are spread evenly and the model cannot learn a preferred position;
     questions whose options refer to each other ("all of the above", "A and B") keep their order;
  2. Chinese upsampling: Chinese training questions appear --zh-copies times, each copy with its own order;
  3. Slovak NBS train (1,060 questions, already shuffled by its own pipeline) is added, shuffled the same way.
Validation rows of T1 stay as they are (train_qwen_lora.py uses them for its eval loss only).

Output has the fields train_qwen_lora.py needs; the stage-1 training script is used unchanged.

  python stage2/method/build_train.py --clean public_task1_train_clean.jsonl --sk sk_nbs_train.jsonl \
      --out train_method.jsonl --stats-out train_method_stats.json
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from options import LETTERS, build_prompt, reorderable  # noqa: E402

FIELDS = ("id", "source", "language", "prompt", "answer", "num_choices", "split")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def shuffled(row, rng):
    """Copy of row with its options in a random order, or an unchanged copy if they cannot be reordered."""
    out = {k: row[k] for k in FIELDS}
    n = int(row["num_choices"])
    parsed = reorderable(row["prompt"], n)
    if parsed is None:
        return out, False
    head, options = parsed
    order = list(range(n))
    rng.shuffle(order)                      # new position j shows original option order[j]
    out["prompt"] = build_prompt(head, [options[i] for i in order])
    out["answer"] = LETTERS[order.index(LETTERS.index(row["answer"]))]
    return out, True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", required=True, help="T1: public_task1_train_clean.jsonl")
    ap.add_argument("--sk", required=True, help="Slovak NBS train: sk_nbs_train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-out", required=True)
    ap.add_argument("--zh-copies", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t1, sk = load(args.clean), load(args.sk)
    assert all(r["split"] == "train" for r in sk), "Slovak train must have split == train"
    out, kept_order = [], collections.Counter()
    for r in t1 + [dict(r, split="train") for r in sk]:
        if r["split"] != "train":
            out.append({k: r[k] for k in FIELDS})
            continue
        copies = args.zh_copies if r["language"] == "chinese" else 1
        for c in range(copies):
            rng = random.Random(f"{args.seed}:{r['id']}:{c}")
            row, changed = shuffled(r, rng)
            if c:
                row["id"] = f"{r['id']}#copy{c}"
            if not changed:
                kept_order[r["language"]] += 1
            out.append(row)

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def letters(rows):
        res = collections.defaultdict(collections.Counter)
        for r in rows:
            if r["split"] == "train":
                res[r["language"]][r["answer"]] += 1
        return {lang: dict(sorted(c.items())) for lang, c in sorted(res.items())}

    stats = {
        "rows": len(out),
        "train_rows": sum(r["split"] == "train" for r in out),
        "validation_rows": sum(r["split"] == "validation" for r in out),
        "train_rows_by_language": dict(sorted(collections.Counter(r["language"] for r in out if r["split"] == "train").items())),
        "order_kept_cross_reference_or_unparsed": dict(sorted(kept_order.items())),
        "answer_letters_before": letters(t1 + [dict(r, split="train") for r in sk]),
        "answer_letters_after": letters(out),
        "zh_copies": args.zh_copies, "seed": args.seed,
    }
    Path(args.stats_out).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("rows", "train_rows", "validation_rows", "train_rows_by_language",
                                            "order_kept_cross_reference_or_unparsed")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
