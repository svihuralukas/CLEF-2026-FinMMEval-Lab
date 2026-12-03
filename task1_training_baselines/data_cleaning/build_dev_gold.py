#!/usr/bin/env python3
"""Build the golden dev set (official dev questions + organizers' gold answers) in our format.

Run from task1_training_baselines/:
    python data_cleaning/build_dev_gold.py

Inputs (gold/ is git-ignored):
    gold/dev_gold/english_task1_final_public.jsonl   + english_dev_gold.jsonl   (70)
    gold/dev_gold/chinese_task1_final_public.jsonl   + chinese_dev_gold.jsonl   (71)
    gold/dev_gold/arabic_task1_final_public.jsonl    + arabic_dev_gold.jsonl    (97)
    gold/dev_gold/hindi_mcq_100_public.jsonl         + hindi_dev_gold.jsonl     (100)
    question rows: {id, question, options{A: .., B: ..}, num_choices};  gold rows: {id, correct_answer}

Output:
    gold/dev_gold.jsonl     {id, source, language, prompt, answer, num_choices, split="dev_gold"}
                            prompt = the same template as in training for that language
                            (prepare_public_task1_data.format_prompt)
    reports/dev_summary.json, reports/dev_checks.csv   statistics and check results (no answers per item)

Rules:
  DV0  join questions and gold by id - all 338 ids must match exactly (else nothing is written)
  DV1  option letters with a gap (e.g. A, B, C, E) are relabelled A, B, C, D; the gold letter is mapped too
  DV2  format check (same validate_row as for train/test)
  DV3  duplicates inside the dev set (exact after normalisation, near-duplicates >= threshold)
  DV4  overlap with the test set (exact / same question / near-duplicate) - reported, nothing removed
       (overlap with training data is removed FROM TRAINING by clean_train.py)
"""

from __future__ import annotations

import argparse
from collections import Counter

from common import (DEV_FILE, DEV_SRC_DIR, LETTERS, REPORT_DIR, TEST_FILE, counter_table, item_text,
                    near_duplicate_pairs, normalize_text, parse_prompt, read_jsonl, sha256_file, standard_prompt,
                    validate_row, write_csv, write_json, write_jsonl)

DEV_FILES = {  # language: (questions file, gold file, expected count)
    "english": ("english_task1_final_public.jsonl", "english_dev_gold.jsonl", 70),
    "chinese": ("chinese_task1_final_public.jsonl", "chinese_dev_gold.jsonl", 71),
    "arabic": ("arabic_task1_final_public.jsonl", "arabic_dev_gold.jsonl", 97),
    "hindi": ("hindi_mcq_100_public.jsonl", "hindi_dev_gold.jsonl", 100),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", default=str(DEV_SRC_DIR))
    ap.add_argument("--out-file", default=str(DEV_FILE))
    ap.add_argument("--near-threshold", type=float, default=0.85)
    args = ap.parse_args()
    from pathlib import Path
    src = Path(args.src_dir)

    rows, checks = [], []
    summary: dict = {"inputs": {}, "steps": []}
    problems = []
    for lang, (qf, gf, expected) in DEV_FILES.items():
        qrows, _ = read_jsonl(src / qf)
        grows, _ = read_jsonl(src / gf)
        summary["inputs"][lang] = {"questions": qf, "gold": gf, "questions_sha256": sha256_file(src / qf),
                                   "gold_sha256": sha256_file(src / gf), "n_questions": len(qrows), "n_gold": len(grows)}
        gold = {}
        for g in grows:
            if g["id"] in gold:
                problems.append(f"{lang}: duplicate gold id {g['id']}")
            gold[g["id"]] = str(g["correct_answer"]).strip().upper()
        qids = [q["id"] for q in qrows]
        if len(set(qids)) != len(qids):
            problems.append(f"{lang}: duplicate question ids")
        missing, extra = sorted(set(qids) - set(gold)), sorted(set(gold) - set(qids))
        if missing or extra or len(qrows) != expected:
            problems.append(f"{lang}: {len(qrows)} questions (expected {expected}), "
                            f"missing gold {missing[:5]}, gold without question {extra[:5]}")
        for q in qrows:
            keys = sorted(q["options"])
            ans = gold.get(q["id"], "")
            opts = [(k, str(q["options"][k]).strip()) for k in keys]
            if "".join(keys) != LETTERS[: len(keys)]:                       # DV1
                mapping = {old: LETTERS[i] for i, old in enumerate(keys)}
                checks.append({"id": q["id"], "check": "DV1_relabelled_options",
                               "details": f"{''.join(keys)} -> {''.join(mapping.values())}; gold letter remapped the same way"})
                opts = [(mapping[k], t) for k, t in opts]
                ans = mapping.get(ans, ans)
            if q.get("num_choices") != len(opts):
                checks.append({"id": q["id"], "check": "DV2_num_choices_mismatch",
                               "details": f"num_choices={q.get('num_choices')} options={len(opts)}"})
            rows.append({"id": q["id"], "source": qf.rsplit(".", 1)[0], "language": lang,
                         "prompt": standard_prompt(lang, str(q["question"]).strip(), opts),
                         "answer": ans, "num_choices": len(opts), "split": "dev_gold"})
    if problems:
        for p in problems:
            print("[dev] ERROR", p)
        raise SystemExit("Dev questions and gold answers do not match - nothing written.")
    print(f"[dev] DV0 joined {len(rows)} rows: {counter_table(rows, 'language')}")
    summary["steps"].append({"step": "DV0_join", "rows": len(rows), "by_language": counter_table(rows, "language")})
    summary["steps"].append({"step": "DV1_relabelled_options",
                             "rows": sum(1 for c in checks if c["check"] == "DV1_relabelled_options")})

    # DV2 format
    fmt = Counter()
    for r in rows:
        for i in validate_row(r):
            fmt[i.split(":")[0]] += 1
            checks.append({"id": r["id"], "check": "DV2_format", "details": i})
    summary["steps"].append({"step": "DV2_format", "rows_with_issues": sum(1 for c in checks if c["check"] == "DV2_format"),
                             "issues": dict(fmt)})

    # DV3 duplicates inside dev
    texts = {r["id"]: item_text(*parse_prompt(r["prompt"])) for r in rows}
    by_text = {}
    nd = 0
    for r in rows:
        t = texts[r["id"]]
        if t in by_text:
            checks.append({"id": r["id"], "check": "DV3_exact_duplicate", "details": "", "related_id": by_text[t]})
            nd += 1
        by_text.setdefault(t, r["id"])
    near = []
    for lang in DEV_FILES:
        items = [(r["id"], texts[r["id"]]) for r in rows if r["language"] == lang]
        near += [p for p in near_duplicate_pairs(items, threshold=args.near_threshold) if texts[p[0]] != texts[p[1]]]
    for a, b, j in near:
        checks.append({"id": a, "check": "DV3_near_duplicate", "details": f"jaccard={j}", "related_id": b})
    summary["steps"].append({"step": "DV3_duplicates", "exact": nd, "near": len(near)})

    # DV4 overlap with test
    test, _ = read_jsonl(TEST_FILE)
    t_items = [(t["id"], item_text(*parse_prompt(t["prompt"]))) for t in test]
    t_exact = {txt: i for i, txt in t_items}
    t_stem = {normalize_text(parse_prompt(t["prompt"])[0]): t["id"] for t in test}
    ov = []
    for r in rows:
        q = normalize_text(parse_prompt(r["prompt"])[0])
        if texts[r["id"]] in t_exact:
            ov.append((r["id"], t_exact[texts[r["id"]]], "exact_item", 1.0))
        elif len(q) >= 40 and q in t_stem:
            ov.append((r["id"], t_stem[q], "same_question_stem", 1.0))
    seen = {o[0] for o in ov}
    for a, b, j in near_duplicate_pairs([(r["id"], texts[r["id"]]) for r in rows if r["id"] not in seen], t_items,
                                        threshold=args.near_threshold):
        ov.append((a, b, "near_duplicate", j))
    for a, b, typ, j in ov:
        checks.append({"id": a, "check": f"DV4_overlap_with_test_{typ}", "details": f"sim={j}", "related_id": b})
    summary["steps"].append({"step": "DV4_overlap_with_test", "pairs": len(ov), "by_type": dict(Counter(o[2] for o in ov))})
    print(f"[dev] format issues: {dict(fmt)}; duplicates exact={nd} near={len(near)}; overlap with test: {len(ov)}")

    write_jsonl(Path(args.out_file), rows)
    summary["output"] = {"file": str(args.out_file), "rows": len(rows), "by_language": counter_table(rows, "language"),
                         "by_num_choices": counter_table(rows, "num_choices"),
                         "answer_distribution": counter_table(rows, "answer")}
    write_json(REPORT_DIR / "dev_summary.json", summary)
    write_csv(REPORT_DIR / "dev_checks.csv", checks, ["id", "check", "details", "related_id"])
    print(f"[dev] wrote {args.out_file} ({len(rows)} rows); checks in reports/dev_checks.csv")


if __name__ == "__main__":
    main()
