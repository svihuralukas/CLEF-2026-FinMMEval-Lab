#!/usr/bin/env python3
"""Technical checks of the public test set (no answer-correctness checks).

Run from task1_training_baselines/:
    python data_cleaning/check_test_set.py

Reads (never modifies):
    test_data_public/task1_final_test_public_data_label_by_LLMs.jsonl
    test_data_public/cache_LLM_labels/{claude,gpt,gemini}_task1_final_test_labeled.jsonl
    data_cleaning/en_zh_pairs_review.csv           (manual review of EN-ZH pairs)

Writes:
    data_cleaning/output/test_annotated.jsonl      original rows + flag fields (answers unchanged)
    data_cleaning/reports/test_format_issues.csv
    data_cleaning/reports/test_duplicates.csv
    data_cleaning/reports/test_en_zh_pairs.csv
    data_cleaning/reports/test_llm_cache_check.csv
    data_cleaning/reports/test_summary.json
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict

from common import (CLEAN_DIR, LLM_NAMES, REPORT_DIR, ROOT, TEST_FILE, counter_table, item_text, load_llm_caches,
                    near_duplicate_pairs, normalize_text, parse_prompt, read_jsonl, sha256_file, validate_row,
                    write_csv, write_json, write_jsonl)

OUT_DIR = CLEAN_DIR / "output"
REVIEW_FILE = CLEAN_DIR / "en_zh_pairs_review.csv"
EXPECTED_SOURCE = {lang: f"{lang}_task1_final_test_public" for lang in ("english", "chinese", "arabic", "hindi")}


def raw_text(prompt: str) -> str:
    """Question + option block exactly as in the prompt (used for EN-ZH pairing)."""
    m = prompt.split("Question:\n", 1)[-1].rsplit("\n\nAnswer:", 1)[0]
    return m.replace("\n\nOptions:\n", "\n")


def id_number(i: str) -> str:
    return i.rsplit("-", 1)[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--near-threshold", type=float, default=0.85,
                    help="char-5-gram Jaccard threshold for near-duplicates (default 0.85)")
    ap.add_argument("--min-pair-score", type=float, default=0.0,
                    help="assigned EN-ZH pairs scoring below this are treated as 'no partner' (default 0.0)")
    args = ap.parse_args()

    rows, _ = read_jsonl(TEST_FILE)
    by_id = {r["id"]: r for r in rows}
    summary: dict = {"input_file": str(TEST_FILE.relative_to(ROOT)), "input_sha256": sha256_file(TEST_FILE),
                     "rows": len(rows), "by_language": counter_table(rows, "language"),
                     "by_num_choices": counter_table(rows, "num_choices")}
    print(f"[test] rows: {len(rows)}")

    # ---------------------------------------------------------- 1. format
    fmt_rows = []
    id_counts = Counter(r["id"] for r in rows)
    for r in rows:
        issues = validate_row(r)
        if id_counts[r["id"]] > 1:
            issues.append("duplicate_id")
        if r.get("split") != "test":
            issues.append(f"split_not_test:{r.get('split')}")
        if EXPECTED_SOURCE.get(r.get("language")) != r.get("source"):
            issues.append(f"source_language_mismatch:{r.get('source')}/{r.get('language')}")
        r["_format_issues"] = issues
        for i in issues:
            fmt_rows.append({"id": r["id"], "language": r["language"], "issue": i})
    write_csv(REPORT_DIR / "test_format_issues.csv", fmt_rows, ["id", "language", "issue"])
    summary["format"] = {"rows_with_issues": sum(1 for r in rows if r["_format_issues"]),
                         "issues": dict(Counter(x["issue"].split(":")[0] for x in fmt_rows))}
    print(f"[test] format: {summary['format']}")

    # ---------------------------------------------------------- 2. duplicates
    texts = {}
    for r in rows:
        q, o = parse_prompt(r["prompt"])
        texts[r["id"]] = item_text(q, o)
    dup_rows = []
    exact = defaultdict(list)
    for r in rows:
        exact[texts[r["id"]]].append(r["id"])
    for ids in exact.values():
        if len(ids) > 1:
            for a in ids:
                for b in ids:
                    if a < b:
                        dup_rows.append({"id_a": a, "id_b": b, "type": "exact_after_normalization",
                                         "similarity": 1.0, "same_language": by_id[a]["language"] == by_id[b]["language"]})
    exact_pairs = {(d["id_a"], d["id_b"]) for d in dup_rows}
    for lang in sorted({r["language"] for r in rows}):
        items = [(r["id"], texts[r["id"]]) for r in rows if r["language"] == lang]
        for a, b, j in near_duplicate_pairs(items, threshold=args.near_threshold):
            if (a, b) not in exact_pairs:
                dup_rows.append({"id_a": a, "id_b": b, "type": "near_duplicate", "similarity": j, "same_language": True})
    for d in dup_rows:
        for k in ("id_a", "id_b"):
            q, _ = parse_prompt(by_id[d[k]]["prompt"])
            d[k.replace("id", "question")] = (q or "")[:200].replace("\n", " ")
    write_csv(REPORT_DIR / "test_duplicates.csv", dup_rows,
              ["id_a", "id_b", "type", "similarity", "same_language", "question_a", "question_b"])
    summary["duplicates"] = dict(Counter(d["type"] for d in dup_rows))
    summary["duplicates"]["near_threshold"] = args.near_threshold
    print(f"[test] duplicates: {summary['duplicates']}")

    # ---------------------------------------------------------- 3. EN-ZH pairs
    from en_zh_pairing import assign, pair_scores

    en = [r for r in rows if r["language"] == "english"]
    zh = [r for r in rows if r["language"] == "chinese"]
    mk = lambda r: {"id": r["id"], "text": raw_text(r["prompt"]), "num_choices": r["num_choices"]}
    S, L, N = pair_scores([mk(r) for r in en], [mk(r) for r in zh])
    auto = {}
    for i, j in assign(S):
        row = S[i]
        second = sorted(row.tolist(), reverse=True)[1]
        z, e = zh[i]["id"], en[j]["id"]
        if id_number(z) == id_number(e):
            method = "id_number"
        elif N[i, j] >= 0.5:
            method = "numbers+structure"
        else:
            method = "lexical(cc-cedict)"
        auto[z] = {"zh_id": z, "en_id": e if S[i, j] >= args.min_pair_score else "",
                   "score": round(float(S[i, j]), 4), "lexical": round(float(L[i, j]), 4),
                   "number_jaccard": round(float(N[i, j]), 4) if N[i, j] >= 0 else "",
                   "margin_to_2nd": round(float(S[i, j] - second), 4),
                   "same_num_choices": zh[i]["num_choices"] == en[j]["num_choices"],
                   "method": method if S[i, j] >= args.min_pair_score else "none(score<min)"}

    review = {}
    if REVIEW_FILE.exists():
        with REVIEW_FILE.open(encoding="utf-8-sig") as f:
            for rr in csv.DictReader(f):
                review[rr["zh_id"]] = rr
    pair_rows, conflicts = [], []
    for z in sorted(auto):
        a = auto[z]
        rv = review.get(z)
        final_en = a["en_id"]
        status = "auto_only(not reviewed)"
        if rv:
            rev_en = rv["en_id"].strip() if rv["decision"] == "confirmed" else ""
            status = f"review:{rv['decision']}"
            if rev_en != a["en_id"]:
                conflicts.append({"zh_id": z, "auto_en": a["en_id"], "review_en": rev_en})
                status += "(differs_from_auto)"
            final_en = rev_en
        a.update({"final_en_id": final_en, "review_status": status, "review_note": (rv or {}).get("note", "")})
        # informational: parts of the Chinese item that are identical to the English partner (untranslated)
        if final_en:
            qz, oz = parse_prompt(by_id[z]["prompt"])
            qe, oe = parse_prompt(by_id[final_en]["prompt"])
            same = []
            # only parts with real English words count (identical numbers like "105.698" are not "untranslated")
            # (two consecutive English words, no LaTeX/URL) -> formulas, numbers and URLs do not count
            has_words = lambda t: ("\\" not in t and "$" not in t and "www." not in t
                                   and re.search(r"[a-z]{3,} [a-z]{2,}", normalize_text(t)) is not None)
            if qz and qe and normalize_text(qz) == normalize_text(qe) and has_words(qz):
                same.append("question")
            for (lz, tz), (le, te) in zip(oz or [], oe or []):
                if normalize_text(tz) == normalize_text(te) and has_words(tz):
                    same.append(lz)
            a["zh_parts_identical_to_en"] = "|".join(same)
            a["zh_question"] = (qz or "")[:120].replace("\n", " ")
            a["en_question"] = (qe or "")[:120].replace("\n", " ")
        pair_rows.append(a)
    write_csv(REPORT_DIR / "test_en_zh_pairs.csv", pair_rows,
              ["zh_id", "final_en_id", "review_status", "method", "score", "lexical", "number_jaccard",
               "margin_to_2nd", "same_num_choices", "en_id", "zh_parts_identical_to_en", "review_note",
               "zh_question", "en_question"])
    paired_en = {p["final_en_id"] for p in pair_rows if p["final_en_id"]}
    final_pairs = {p["zh_id"]: p["final_en_id"] for p in pair_rows if p["final_en_id"]}
    summary["en_zh_pairs"] = {
        "pairs": len(final_pairs),
        "zh_without_partner": sorted(z for z in auto if z not in final_pairs),
        "en_without_partner": sorted(r["id"] for r in en if r["id"] not in paired_en),
        "pairs_with_same_id_number": sum(1 for z, e in final_pairs.items() if id_number(z) == id_number(e)),
        "by_method": dict(Counter(p["method"] for p in pair_rows if p["final_en_id"])),
        "reviewed": sum(1 for p in pair_rows if p["review_status"].startswith("review")),
        "review_conflicts": conflicts,
        "zh_items_with_untranslated_parts": sum(1 for p in pair_rows if p.get("zh_parts_identical_to_en")),
    }
    print(f"[test] EN-ZH: {len(final_pairs)} pairs, conflicts with review file: {len(conflicts)}")

    # ---------------------------------------------------------- 4. LLM caches
    answers, diag = load_llm_caches()
    cache_rows = []
    for name in LLM_NAMES:
        cache_ids = set(answers[name])
        d = diag[name]
        d["missing_test_ids"] = sorted(set(by_id) - cache_ids)
        d["extra_ids"] = sorted(cache_ids - set(by_id))
        bad = [i for i in cache_ids & set(by_id)
               if not answers[name][i] or answers[name][i] not in "ABCDEFGHIJ"[: by_id[i]["num_choices"]]]
        d["invalid_answers"] = sorted(bad)
        d["invalid_json_escape_ids"] = [p["id"] for p in d.pop("invalid_json_escape_lines")]
        cache_rows.append({"llm": name, **{k: (len(v) if isinstance(v, list) and k != "invalid_json_escape_ids" else
                                              ("|".join(v) if isinstance(v, list) else v)) for k, v in d.items()}})
    write_csv(REPORT_DIR / "test_llm_cache_check.csv", cache_rows,
              ["llm", "file", "records", "newline_count", "ends_with_newline", "unique_ids", "ids_renamed_hindi",
               "missing_test_ids", "extra_ids", "invalid_answers", "invalid_json_escape_ids"])
    summary["llm_caches"] = diag
    for name in LLM_NAMES:
        print(f"[test] {name}: records={diag[name]['records']} lines(\\n)={diag[name]['newline_count']} "
              f"missing={len(diag[name]['missing_test_ids'])} bad_json_lines={len(diag[name]['invalid_json_escape_ids'])}")

    # ---------------------------------------------------------- annotated output
    dup_partner = defaultdict(list)
    for d in dup_rows:
        dup_partner[d["id_a"]].append(f"{d['id_b']}({d['type']})")
        dup_partner[d["id_b"]].append(f"{d['id_a']}({d['type']})")
    en_to_zh = {e: z for z, e in final_pairs.items()}

    # agreement of the three LLMs that produced the silver labels
    #   unanimous = all three gave the same letter, majority = 2 vs 1, manual = three different letters (resolved by hand)
    def group(i: str) -> str:
        return {1: "unanimous", 2: "majority", 3: "manual"}[len({answers[n][i] for n in LLM_NAMES})]

    # items to leave out of evaluation: a non-English item that is an exact copy of another-language item
    # (untranslated, e.g. zh-...-067 = en-...-067) - otherwise the same question would be counted twice
    exclude = {}
    for d in dup_rows:
        if d["type"] == "exact_after_normalization" and not d["same_language"]:
            a, b = by_id[d["id_a"]], by_id[d["id_b"]]
            copy, orig = (b, a) if a["language"] == "english" else (a, b)
            exclude[copy["id"]] = f"untranslated copy of {orig['id']}"

    # overlap with the golden dev set (reported by build_dev_gold.py)
    dev_overlap = defaultdict(list)
    dev_checks = REPORT_DIR / "dev_checks.csv"
    if dev_checks.exists():
        with dev_checks.open(encoding="utf-8-sig") as f:
            for c in csv.DictReader(f):
                if c["check"].startswith("DV4_overlap_with_test"):
                    dev_overlap[c["related_id"]].append(c["id"])

    out = []
    for r in rows:
        o = {k: v for k, v in r.items() if not k.startswith("_")}
        votes = [answers[n][r["id"]] for n in LLM_NAMES]
        top, cnt = Counter(votes).most_common(1)[0]
        o["agreement_group"] = group(r["id"])
        o["llm_votes"] = dict(zip(LLM_NAMES, votes))
        o["silver_vs_llm_majority"] = ("" if cnt < 2 else "same" if r["answer"] == top else "overridden")
        o["exclude_from_eval"] = r["id"] in exclude
        o["exclude_reason"] = exclude.get(r["id"], "")
        o["dev_overlap_ids"] = dev_overlap.get(r["id"], [])
        o["flag_format_issues"] = r["_format_issues"]
        o["flag_duplicate_of"] = dup_partner.get(r["id"], [])
        o["en_zh_pair_id"] = final_pairs.get(r["id"]) or en_to_zh.get(r["id"])
        out.append(o)
    summary["agreement_groups"] = dict(Counter(o["agreement_group"] for o in out))
    summary["agreement_groups_by_language"] = counter_table(out, "language", "agreement_group")
    summary["silver_vs_llm_majority"] = counter_table(out, "agreement_group", "silver_vs_llm_majority")
    summary["exclude_from_eval"] = exclude
    summary["dev_overlap"] = {k: v for k, v in sorted(dev_overlap.items())}
    print(f"[test] agreement groups: {summary['agreement_groups']}; excluded: {list(exclude)}; "
          f"dev overlap: {len(dev_overlap)} test items")
    write_jsonl(OUT_DIR / "test_annotated.jsonl", out)
    assert [o["answer"] for o in out] == [r["answer"] for r in rows]  # answers are never touched
    write_json(REPORT_DIR / "test_summary.json", summary)
    print(f"[test] wrote {OUT_DIR / 'test_annotated.jsonl'} and reports in {REPORT_DIR}")


if __name__ == "__main__":
    main()
