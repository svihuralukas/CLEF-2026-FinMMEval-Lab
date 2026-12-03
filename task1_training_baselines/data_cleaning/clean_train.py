#!/usr/bin/env python3
"""Clean the public Task 1 training data and check it for leakage from the test and dev sets.

Run from task1_training_baselines/ (after prepare_public_task1_data.py and build_dev_gold.py):
    python data_cleaning/clean_train.py

Reads (never modifies):
    artifacts/public_task1_train.jsonl                      (generated from Hugging Face)
    test_data_public/task1_final_test_public_data_label_by_LLMs.jsonl   (questions only)
    gold/dev_gold.jsonl                                     (questions only; skipped with a warning if missing)
    data_cleaning/train_conflict_decisions.csv              (manual decisions for rule D4)

Writes (git-ignored, derived from HF data):
    artifacts/cleaned/public_task1_train_clean.jsonl        rows to train on
    artifacts/cleaned/public_task1_train_annotated.jsonl    ALL input rows + flags + action taken (+ original prompt if changed)
    artifacts/cleaned/train_changes.csv                     every fixed / dropped / flagged / renamed row
    artifacts/cleaned/train_answer_conflicts.csv            duplicate questions with different answers
    artifacts/cleaned/train_eval_leakage.csv                test / dev questions found in training data
Writes (safe to commit, statistics only):
    data_cleaning/reports/train_summary.json

Rules (in this order; each one is counted in train_summary.json):
  R1 R2 A1 G1 Q1 B1 N1  structural repairs, see train_repairs.py                  -> fixed
  Z1 Z2  [zh] answer key in text, options repeated in the question                -> fixed
  Z3 Z4 Z5  [zh] suspected glued options, garbled text, short question, labels    -> flagged
  F1  format check after repairs                                                  -> dropped
  S1  correct answer text identical to another option (broken in source)         -> dropped (--keep-ambiguous: flagged)
  S2  identical options that are not the answer                                   -> flagged
  D1  duplicate id, same content                                                  -> later copies dropped
  D2  duplicate id, different content                                             -> renamed '<id>#2' (orig_id kept)
  D3  same question + option set + answer text (keep the copy in the labelled language) -> others dropped
  D4  same question + options, different answer: decided in train_conflict_decisions.csv -> wrong one dropped,
      undecided -> all kept and flagged 'dup_conflict'
  D5  near-duplicates (char-5-gram Jaccard >= threshold)                         -> flagged
  C1  source flare_es / plutus                                                    -> is_classification = true
  X1  question text not in the script of its language label                       -> flagged
  L1  test / dev question in training (exact item, same stem, near-duplicate)     -> dropped (--keep-leaks: flagged)
Source / language imbalance is only reported, never changed.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from collections import Counter, defaultdict

from common import (CLASSIFICATION_SOURCES, CLEAN_DIR, DEV_FILE, LETTERS, REPORT_DIR, ROOT, TEST_FILE, TRAIN_FILE,
                    TRAIN_OUT_DIR, build_prompt, counter_table, item_text, near_duplicate_pairs, normalize_text,
                    parse_prompt, read_jsonl, script_matches, sha256_file, soft_norm, validate_row, write_csv, write_json, write_jsonl)
from train_repairs import repair_row

DECISIONS_FILE = CLEAN_DIR / "train_conflict_decisions.csv"

ANSWER_KEY_RE = re.compile(r"\s*[（(]?\s*(?:正确答案|参考答案|答案|答)\s*[:：]\s*[A-J]?\s*[)）]?\s*$")
GLUED_RE = re.compile(r"(?:(?<![A-Za-z0-9])[B-J]\s*[\.．、:：)）]|[Ｂ-Ｊ]\s*[\.．、:：)）]?|[（(][B-J][)）])")
GARBLED_RE = re.compile(r"[�-]|Ã.|â€|Â[\s\xa0]")
LABEL_RE = re.compile(r"(?:选项|问题|题目|解析)\s*[:：]")


def stats(rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "by_language": counter_table(rows, "language"),
        "by_source": counter_table(rows, "source"),
        "by_split": counter_table(rows, "split"),
        "by_language_split": counter_table(rows, "language", "split"),
        "by_source_split": counter_table(rows, "source", "split"),
        "by_num_choices": counter_table(rows, "num_choices"),
        "by_answer": counter_table(rows, "answer"),
        "source_share_pct": {k: round(100 * v / max(1, len(rows)), 2)
                             for k, v in counter_table(rows, "source").items()},
    }


def repair_chinese(r: dict, log) -> None:
    """Apply Z1-Z5 to one Chinese row (in place)."""
    prompt = r["prompt"]
    header = prompt.split("Question:\n", 1)[0] if "Question:\n" in prompt else ""
    q, opts = parse_prompt(prompt)
    if q is None or opts is None:
        return  # handled by F1
    orig_q, orig_opts = q, list(opts)
    # Z1 trailing answer key
    if ANSWER_KEY_RE.search(q):
        q = ANSWER_KEY_RE.sub("", q)
        log(r, "fixed", "Z1_answer_key_in_question", f"{orig_q[-40:]!r} -> {q[-40:]!r}")
    if opts and ANSWER_KEY_RE.search(opts[-1][1]):
        l, t = opts[-1]
        opts[-1] = (l, ANSWER_KEY_RE.sub("", t))
        log(r, "fixed", "Z1_answer_key_in_last_option", f"{t[-40:]!r} -> {opts[-1][1][-40:]!r}")
    # Z2 options repeated inside the question: cut from the first marker 'A' when all option texts follow it
    m = re.search(r"(?:^|\s)[AＡ]\s*[\.．、:：)）]", q)
    if m and len(opts) >= 2:
        tail = normalize_text(q[m.start():])
        if all(normalize_text(t) and normalize_text(t) in tail for _, t in opts):
            new_q = q[: m.start()].rstrip()
            if len(normalize_text(new_q)) >= 5:
                log(r, "fixed", "Z2_options_repeated_in_question", f"removed {len(q) - len(new_q)} chars")
                q = new_q
    if q != orig_q or opts != orig_opts:
        r["prompt"] = build_prompt(header, q, opts)
    # Z3-Z5 flags
    for l, t in opts:
        if GLUED_RE.search(t):
            add_flag(r, "zh_glued_options_suspected")
            log(r, "flagged", "Z3_glued_options_suspected", f"option {l}: {t[:80]!r}")
            break
    full = q + "\n" + "\n".join(t for _, t in opts)
    if GARBLED_RE.search(full):
        add_flag(r, "zh_garbled_text")
        log(r, "flagged", "Z4_garbled_text", repr(GARBLED_RE.search(full).group(0)))
    if len(normalize_text(q)) < 5:
        add_flag(r, "zh_short_question")
        log(r, "flagged", "Z5_empty_or_short_question", repr(q[:40]))
    if LABEL_RE.search(full):
        add_flag(r, "zh_leftover_label")
        log(r, "flagged", "Z5_leftover_label", repr(LABEL_RE.search(full).group(0)))


def add_flag(r: dict, flag: str) -> None:
    if flag not in r["_flags"]:
        r["_flags"].append(flag)


def dedup_key(r: dict) -> tuple[str, tuple[str, ...]] | None:
    q, opts = parse_prompt(r["prompt"])
    if q is None or opts is None:
        return None
    # question: aggressive normalisation; options: soft (keeps symbols, so "x+y" and "x-y" stay different)
    return normalize_text(q), tuple(sorted(soft_norm(t) for _, t in opts))


def answer_text(r: dict) -> str:
    _, opts = parse_prompt(r["prompt"])
    return soft_norm(dict(opts or []).get(r["answer"], ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-file", default=str(TRAIN_FILE))
    ap.add_argument("--test-file", default=str(TEST_FILE))
    ap.add_argument("--out-dir", default=str(TRAIN_OUT_DIR))
    ap.add_argument("--summary-file", default=str(REPORT_DIR / "train_summary.json"))
    ap.add_argument("--near-threshold", type=float, default=0.85)
    ap.add_argument("--min-stem-chars", type=int, default=40,
                    help="question-only leakage match needs a normalized question at least this long")
    ap.add_argument("--keep-leaks", action="store_true", help="keep leaked rows (flagged) instead of dropping them")
    ap.add_argument("--dev-file", default=str(DEV_FILE),
                    help="golden dev set built by build_dev_gold.py; its questions must not be in training")
    ap.add_argument("--decisions-file", default=str(DECISIONS_FILE),
                    help="manual decisions for duplicate questions with different answers (D4)")
    ap.add_argument("--keep-ambiguous", action="store_true",
                    help="S1: keep (flag) rows whose correct answer text also appears as another option")
    args = ap.parse_args()

    train_path, test_path, out_dir = Path(args.train_file), Path(args.test_file), Path(args.out_dir)
    if not train_path.exists():
        raise SystemExit(f"Training file not found: {train_path}\n"
                         "Generate it first:  python prepare_public_task1_data.py   (needs HF access/token)")

    rows, _ = read_jsonl(train_path)
    for k, r in enumerate(rows):
        r["_line"] = k + 1
        r["_flags"] = []
        r["_action"] = "kept"
        r["_orig_prompt"] = r.get("prompt")
    summary: dict = {"input_file": str(train_path), "input_sha256": sha256_file(train_path),
                     "settings": {"near_threshold": args.near_threshold, "min_stem_chars": args.min_stem_chars,
                                  "keep_leaks": args.keep_leaks, "keep_ambiguous": args.keep_ambiguous},
                     "before": stats(rows), "steps": []}
    changes: list[dict] = []

    def log(r, action, rule, details="", related=""):
        q, _ = parse_prompt(r.get("_orig_prompt") or "")
        changes.append({"line": r["_line"], "id": r.get("id"), "orig_id": r.get("orig_id", r.get("id")),
                        "language": r.get("language"), "source": r.get("source"), "split": r.get("split"),
                        "action": action, "rule": rule, "details": details, "related_id": related,
                        "question_start": (q or "")[:100].replace("\n", " ")})

    def step(name: str, alive_before: int, **extra) -> None:
        alive = sum(1 for r in rows if r["_action"] != "dropped")
        rec = {"step": name, "rows_before": alive_before, "rows_after": alive, **extra}
        summary["steps"].append(rec)
        print(f"[train] {name}: {alive_before} -> {alive}  {extra if extra else ''}")

    alive = lambda: [r for r in rows if r["_action"] != "dropped"]

    # ------------------------------------------------ F1 (raw) format report
    raw_issues = Counter()
    for r in rows:
        for i in validate_row({k: v for k, v in r.items() if not k.startswith("_")}):
            raw_issues[i.split(":")[0]] += 1
    summary["format_issues_raw"] = dict(raw_issues)

    # ------------------------------------------------ R/A/G/Q/B  structural repairs (all languages)
    n0 = len(alive())
    before = len(changes)
    fixed_rows = sum(1 for r in rows if repair_row(r, log))
    fix_rules = Counter(c["rule"] for c in changes[before:])
    step("FIX_structural_repairs", n0, rows_fixed=fixed_rows, rules=dict(fix_rules),
         rows_fixed_by_source=dict(Counter(r["source"] for r in rows if r["prompt"] != r["_orig_prompt"])))

    # ------------------------------------------------ Z  Chinese parsing artefacts
    n0 = len(alive())
    zh_info = Counter()
    for r in rows:
        if r.get("language") == "chinese":
            before = len(changes)
            repair_chinese(r, log)
            for c in changes[before:]:
                zh_info[c["rule"]] += 1
    # same detectors on non-Chinese rows: counted only, nothing changed
    other = Counter()
    for r in rows:
        if r.get("language") != "chinese":
            q, opts = parse_prompt(r.get("prompt", ""))
            if opts and any(GLUED_RE.search(t) for _, t in opts):
                other[f"{r.get('language')}:glued_options_suspected"] += 1
            if q and ANSWER_KEY_RE.search(q):
                other[f"{r.get('language')}:answer_key_in_question"] += 1
    step("Z_chinese_artifacts", n0, rules=dict(zh_info), chinese_rows=sum(1 for r in rows if r.get("language") == "chinese"),
         chinese_rows_flagged=sum(1 for r in rows if any(f.startswith("zh_") for f in r["_flags"])),
         info_same_detectors_other_languages_not_changed=dict(other))

    # ------------------------------------------------ F1 format (after repairs) -> drop invalid
    n0 = len(alive())
    f1 = Counter()
    for r in alive():
        issues = [i for i in validate_row({k: v for k, v in r.items() if not k.startswith("_")})
                  if not i.startswith("unexpected_fields")]
        if issues:
            r["_action"] = "dropped"
            r["_drop_reason"] = "F1_format_invalid"
            for i in issues:
                f1[i.split(":")[0]] += 1
            log(r, "dropped", "F1_format_invalid", "; ".join(issues))
    step("F1_format_validation", n0, issues=dict(f1))

    # ------------------------------------------------ S1 correct answer text duplicated in another option
    n0 = len(alive())
    s1 = s1f = 0
    for r in alive():
        _, opts = parse_prompt(r["prompt"])
        texts = [soft_norm(t) for _, t in opts]
        if len(set(texts)) == len(texts):
            continue
        ans = soft_norm(dict(opts).get(r["answer"], ""))
        dup = [l for l, t in opts if soft_norm(t) == ans and l != r["answer"]]
        if dup:
            detail = f"answer {r['answer']} has the same text as option(s) {','.join(dup)}: {ans[:60]!r}"
            add_flag(r, "answer_text_duplicated")
            if args.keep_ambiguous:
                log(r, "flagged", "S1_answer_text_duplicated", detail)
            else:
                r["_action"] = "dropped"
                r["_drop_reason"] = "S1_answer_text_duplicated"
                log(r, "dropped", "S1_answer_text_duplicated", detail + " (broken in source, label ambiguous)")
                s1 += 1
        else:
            add_flag(r, "identical_options")
            log(r, "flagged", "S2_identical_non_answer_options", "")
            s1f += 1
    step("S1_S2_identical_options", n0, dropped_answer_duplicated=s1, flagged_other_identical=s1f)

    # ------------------------------------------------ D1/D2 duplicate ids
    n0 = len(alive())
    by_id = defaultdict(list)
    for r in alive():
        by_id[r["id"]].append(r)
    d1 = d2 = 0
    for rid, group in by_id.items():
        if len(group) < 2:
            continue
        first = group[0]
        suffix = 1
        for r in group[1:]:
            if dedup_key(r) == dedup_key(first) and answer_text(r) == answer_text(first):
                r["_action"] = "dropped"
                r["_drop_reason"] = "D1_duplicate_id_same_content"
                log(r, "dropped", "D1_duplicate_id_same_content", f"line {r['_line']} = line {first['_line']}", rid)
                d1 += 1
            else:
                suffix += 1
                r["orig_id"] = rid
                r["id"] = f"{rid}#{suffix}"
                add_flag(r, "renamed_duplicate_id")
                log(r, "renamed", "D2_duplicate_id_different_content", f"{rid} -> {r['id']}", rid)
                d2 += 1
    step("D1_D2_duplicate_ids", n0, dropped_same_content=d1, renamed_different_content=d2)

    # ------------------------------------------------ D3/D4 duplicate questions
    n0 = len(alive())
    decisions = {}
    dpath = Path(args.decisions_file)
    if dpath.exists():
        import csv
        with dpath.open(encoding="utf-8-sig") as f:
            for d in csv.DictReader(f):
                decisions[d["id"].strip()] = {k: (v or "").strip() for k, v in d.items()}
    groups = defaultdict(list)
    for r in alive():
        groups[dedup_key(r)].append(r)
    conflicts = []
    d3 = 0
    cross_split = Counter()
    for key, group in groups.items():
        if len(group) < 2:
            continue
        answers = {answer_text(r) for r in group}
        if len(answers) > 1:  # D4: keep all and flag, unless a manual decision resolves the group
            gid = f"conflict{len(conflicts) + 1:04d}"
            resolved = all(r["id"] in decisions for r in group) and \
                any(decisions[r["id"]]["decision"] == "keep" for r in group)
            for r in group:
                others = "|".join(x["id"] for x in group if x is not r)
                if resolved and decisions[r["id"]]["decision"] == "drop":
                    r["_action"] = "dropped"
                    r["_drop_reason"] = "D4_resolved_wrong_answer"
                    log(r, "dropped", "D4_resolved_wrong_answer",
                        f"{gid}: {decisions[r['id']]['reason']} | evidence: {decisions[r['id']]['evidence']}", others)
                elif resolved:
                    add_flag(r, "dup_conflict_resolved")
                    log(r, "flagged", "D4_resolved_kept", f"{gid}: {decisions[r['id']]['reason']}", others)
                else:
                    add_flag(r, "dup_conflict")
                    log(r, "flagged", "D4_duplicate_question_different_answer", gid, others)
            conflicts.append({"group": gid, "status": "resolved" if resolved else "unresolved",
                              "ids": "|".join(r["id"] for r in group),
                              "answers": "|".join(r["answer"] for r in group),
                              "answer_texts": " || ".join(answer_text(r) for r in group),
                              "sources": "|".join(sorted({r["source"] for r in group})),
                              "splits": "|".join(r["split"] for r in group),
                              "question_start": key[0][:150]})
            continue
        # D3: keep one copy - prefer a row whose text is in the script of its `language` label
        # (cfa_cpa_chinese contains some untranslated English items that duplicate cfa_cpa_english)
        group.sort(key=lambda r: (not script_matches(r["language"], parse_prompt(r["prompt"])[0] or ""), r["_line"]))
        first = group[0]
        for r in group[1:]:
            r["_action"] = "dropped"
            r["_drop_reason"] = "D3_duplicate_question"
            cross_split[f"{first['split']}->{r['split']}"] += 1
            log(r, "dropped", "D3_duplicate_question_same_answer", f"kept line {first['_line']}", first["id"])
            d3 += 1
    step("D3_D4_duplicate_questions", n0, dropped=d3, kept_split_to_dropped_split=dict(cross_split),
         conflict_groups=len(conflicts), conflict_rows=sum(len(c["ids"].split("|")) for c in conflicts),
         conflict_groups_resolved=sum(1 for c in conflicts if c["status"] == "resolved"),
         dropped_by_decision=sum(1 for r in rows if r.get("_drop_reason") == "D4_resolved_wrong_answer"))

    # ------------------------------------------------ D5 near duplicates (flag only)
    n0 = len(alive())
    items = []
    by_key = {}
    for r in alive():
        q, o = parse_prompt(r["prompt"])
        items.append((r["id"], item_text(q, o)))
        by_key[r["id"]] = r
    near = [(a, b, j) for a, b, j in near_duplicate_pairs(items, threshold=args.near_threshold)
            if dedup_key(by_key[a]) != dedup_key(by_key[b])]  # identical keys were already handled by D3/D4
    for a, b, j in near:
        for x, y in ((a, b), (b, a)):
            add_flag(by_key[x], "near_duplicate")
            log(by_key[x], "flagged", "D5_near_duplicate", f"jaccard={j}", y)
    step("D5_near_duplicates", n0, pairs=len(near),
         pairs_cross_split=sum(1 for a, b, _ in near if by_key[a]["split"] != by_key[b]["split"]))

    # ------------------------------------------------ C1 classification sources
    n0 = len(alive())
    for r in rows:
        r["is_classification"] = r.get("source") in CLASSIFICATION_SOURCES
    step("C1_classification_flag", n0, flagged=sum(1 for r in alive() if r["is_classification"]),
         by_source=counter_table([r for r in alive() if r["is_classification"]], "source"))

    # ------------------------------------------------ X1 script does not match the language label (flag only)
    n0 = len(alive())
    x1 = Counter()
    for r in alive():
        q, _ = parse_prompt(r["prompt"])
        if not script_matches(r["language"], q):
            add_flag(r, "script_mismatch")
            log(r, "flagged", "X1_question_not_in_labelled_language", f"language={r['language']}")
            x1[r["source"]] += 1
    step("X1_script_mismatch", n0, flagged=dict(x1))

    # ------------------------------------------------ L1 leakage (test set and golden dev set)
    eval_sets = [("test", test_path)]
    dev_path = Path(args.dev_file)
    if dev_path.exists():
        eval_sets.append(("dev_gold", dev_path))
    else:
        print(f"[train] WARNING: {dev_path} not found -> dev leakage NOT checked (run build_dev_gold.py first)")
    summary["leakage_checked_against"] = [n for n, _ in eval_sets]
    leaks = []
    for set_name, path in eval_sets:
        n0 = len(alive())
        ev_rows, _ = read_jsonl(path)
        e_items, e_stem, e_key = [], {}, {}
        for t in ev_rows:
            q, o = parse_prompt(t["prompt"])
            e_items.append((t["id"], item_text(q, o)))
            e_key.setdefault(dedup_key(t), t["id"])
            if len(normalize_text(q)) >= args.min_stem_chars:
                e_stem.setdefault(normalize_text(q), t["id"])
        found = []
        for r in alive():
            k = dedup_key(r)
            if k in e_key:
                found.append({"train_id": r["id"], "eval_id": e_key[k], "type": "exact_item", "similarity": 1.0})
            elif k and k[0] in e_stem:
                found.append({"train_id": r["id"], "eval_id": e_stem[k[0]], "type": "same_question_stem", "similarity": 1.0})
        hit = {l["train_id"] for l in found}
        tr_items = [(r["id"], item_text(*parse_prompt(r["prompt"]))) for r in alive() if r["id"] not in hit]
        for a_, b_, j in near_duplicate_pairs(e_items, tr_items, threshold=args.near_threshold):
            found.append({"train_id": b_, "eval_id": a_, "type": "near_duplicate", "similarity": j})
        rid = {r["id"]: r for r in alive()}
        ev_by_id = {t["id"]: t for t in ev_rows}
        for l in found:
            r = rid[l["train_id"]]
            l.update({"eval_set": set_name, "train_source": r["source"], "train_language": r["language"],
                      "train_split": r["split"], "eval_language": ev_by_id[l["eval_id"]]["language"],
                      "train_question": (parse_prompt(r["prompt"])[0] or "")[:150],
                      "eval_question": (parse_prompt(ev_by_id[l["eval_id"]]["prompt"])[0] or "")[:150]})
            rule = f"L1_{set_name}_leak_{l['type']}"
            add_flag(r, f"{set_name}_leak")
            if args.keep_leaks:
                log(r, "flagged", rule, f"sim={l['similarity']}", l["eval_id"])
            else:
                r["_action"] = "dropped"
                r["_drop_reason"] = rule
                log(r, "dropped", rule, f"sim={l['similarity']}", l["eval_id"])
        leaks += found
        step(f"L1_{set_name}_leakage", n0, leaks=len(found), by_type=dict(Counter(l["type"] for l in found)),
             eval_ids_affected=len({l["eval_id"] for l in found}))
    leaks.sort(key=lambda x: (x["eval_set"], x["eval_id"], x["train_id"]))

    # ------------------------------------------------ outputs
    def public(r: dict) -> dict:
        o = {k: r[k] for k in ("id", "source", "language", "prompt", "answer", "num_choices", "split") if k in r}
        o["is_classification"] = r["is_classification"]
        o["flags"] = "|".join(r["_flags"])
        if "orig_id" in r:
            o["orig_id"] = r["orig_id"]
        return o

    clean = [public(r) for r in rows if r["_action"] != "dropped"]
    annotated = []
    for r in rows:
        o = public(r)
        o["action"] = r["_action"] if r["_action"] != "dropped" else f"dropped:{r['_drop_reason']}"
        o["prompt_changed"] = r.get("prompt") != r["_orig_prompt"]
        if o["prompt_changed"]:
            o["original_prompt"] = r["_orig_prompt"]
        annotated.append(o)
    write_jsonl(out_dir / "public_task1_train_clean.jsonl", clean)
    write_jsonl(out_dir / "public_task1_train_annotated.jsonl", annotated)
    fields = ["line", "id", "orig_id", "language", "source", "split", "action", "rule", "details", "related_id",
              "question_start"]
    write_csv(out_dir / "train_changes.csv", changes, fields)
    write_csv(out_dir / "train_answer_conflicts.csv", conflicts,
              ["group", "status", "ids", "answers", "answer_texts", "sources", "splits", "question_start"])
    write_csv(out_dir / "train_eval_leakage.csv", leaks,
              ["eval_set", "eval_id", "train_id", "type", "similarity", "eval_language", "train_language",
               "train_source", "train_split", "eval_question", "train_question"])

    summary["after"] = stats(clean)
    summary["changes_by_rule"] = dict(sorted(Counter(f"{c['action']}:{c['rule']}" for c in changes).items()))
    summary["rows_dropped"] = sum(1 for r in rows if r["_action"] == "dropped")
    summary["rows_with_flags_in_clean"] = dict(Counter(f for r in clean for f in r["flags"].split("|") if f))
    summary["outputs"] = {p: str((out_dir / p).relative_to(ROOT)) if (out_dir / p).is_relative_to(ROOT) else str(out_dir / p)
                          for p in ("public_task1_train_clean.jsonl", "public_task1_train_annotated.jsonl",
                                    "train_changes.csv", "train_answer_conflicts.csv", "train_eval_leakage.csv")}
    write_json(Path(args.summary_file), summary)
    print(f"[train] {len(rows)} rows in, {len(clean)} rows in clean file, {summary['rows_dropped']} dropped")
    print(f"[train] outputs in {out_dir}; summary {args.summary_file}")


if __name__ == "__main__":
    main()
