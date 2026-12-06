#!/usr/bin/env python3
"""Steps 2-6 - filter, deduplicate, shuffle options, convert to FinMMEval format, train/test split, annotation sheets.

Reads  data/interim/nbs_parsed.jsonl (from parse_xml.py)
Writes reports/duplicates.csv, reports/filtered_out.csv, reports/split_overlap.csv, reports/build_summary.json
       data/sk_nbs_full.jsonl            all kept questions, FinMMEval format, field split = train|test
       data/sk_nbs_train.jsonl           80 % (split "train")
       data/sk_nbs_test.jsonl            20 % (split "test"), stratified by sector
       data/interim/option_order.jsonl   original -> shuffled option order (traceability)
       annotation/annotator_A.csv, annotation/annotator_B.csv   whole test split, empty annotation columns
       annotation/pilot20.csv            20 train questions for the joint pilot

Rules
  F1  keep only questions with exactly 5 options and exactly one correct option
  D1  exact duplicate: same question text and same set of options (after normalisation, option order
      ignored), also across sectors -> keep the first occurrence (lowest NBS number), drop the others
  D1b wording variant: same set of options and the same question with at most 5 extra words inserted
      (all words of the shorter question appear in order in the longer one) -> handled like D1
  D2  same item but a different correct answer -> drop all copies (the key is contradictory)
  D3  same question text with different options, or near-duplicate (char-5-gram Jaccard >= 0.9) -> kept, reported
  SH  options are shuffled with a per-question generator seeded from (42, id), so the result does not depend
      on the order in which questions are processed (in the source the correct option is always first).
      Questions whose options refer to other options by letter ("možnosť a", "a aj b") are left unshuffled.
  SP  train/test 80/20 per sector, seed 42, over groups: questions with the same question text (D3),
      near-duplicates, or near-identical question texts (Jaccard >= 0.9) are grouped and always go to the same split; identical question texts in both
      splits stop the script.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from common import (ANNOT, DATA, ID_PREFIX, INTERIM, LETTERS, REPORTS, SEED, SOURCE_NAME, build_prompt, norm,
                    read_csv, read_jsonl, write_csv, write_json, write_jsonl)

MAX_EXTRA_WORDS = 5
TEST_SHARE = 0.2
PILOT_SIZE = 20
LETTER_REF = re.compile(r"(?<!\w)(?:možnos\w*|odpove\w*)\s+(?:pod\s+)?[a-e](?![\w.])|(?<![\w.])[a-e]\s+(?:aj|alebo)\s+[a-e](?![\w.])",
                        re.I)


def shingles(t: str, n: int = 5) -> set[str]:
    t = t.replace(" ", "")
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def wording_variant(q1: str, q2: str, max_extra: int = MAX_EXTRA_WORDS) -> bool:
    """True if one question equals the other with at most `max_extra` words inserted
    (all words of the shorter one appear in the same order in the longer one)."""
    a, b = norm(q1).split(), norm(q2).split()
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > max_extra:
        return False
    it = iter(b)
    return all(w in it for w in a)


def qtext_of(r: dict) -> str:
    return norm(r["prompt"].split("Question:\n", 1)[1].split("\n\nOptions:\n")[0])


def near_question_pairs(rows: list[dict], threshold: float = 0.9) -> list[tuple[int, int]]:
    """Pairs of nbs_question_no whose question texts have char-5-gram Jaccard >= threshold (not identical)."""
    sh = {r["nbs_question_no"]: shingles(qtext_of(r)) for r in rows}
    idx = defaultdict(set)
    for k, v in sh.items():
        for x in v:
            idx[x].add(k)
    out = []
    for k, v in sh.items():
        cand = Counter()
        for x in v:
            if len(idx[x]) <= 50:
                cand.update(idx[x])
        for o, c in cand.items():
            if o > k and c >= 0.45 * len(v) and jaccard(v, sh[o]) >= threshold:
                out.append((k, o))
    return sorted(out)


def letter_dist(rows, key) -> dict:
    c = Counter(key(r) for r in rows)
    return {l: c.get(l, 0) for l in LETTERS}


def stratified_sample(rows: list[dict], size: int, rng: random.Random) -> list[dict]:
    """Proportional allocation per sector (largest remainder), random questions inside each sector."""
    by = defaultdict(list)
    for r in rows:
        by[r["sector"]].append(r)
    total = len(rows)
    quota = {s: size * len(v) / total for s, v in by.items()}
    alloc = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: (-(quota[s] - alloc[s]), s))[: size - sum(alloc.values())]:
        alloc[s] += 1
    out = []
    for s in sorted(by):
        out += rng.sample(sorted(by[s], key=lambda r: r["id"]), alloc[s])
    return sorted(out, key=lambda r: r["id"]), alloc


ANNOT_FIELDS = ("typ_otazky", "narocnost", "zavislost_od_SR", "kvalita", "poznamka")


def safe_write_sheet(path, rows, fields) -> None:
    """Never overwrite a sheet that annotators have already started to fill in."""
    if path.exists():
        old = read_csv(path)
        if any((r.get(f) or "").strip() for r in old for f in ANNOT_FIELDS):
            same = [r["id"] for r in old] == [r["id"] for r in rows]
            print(f"[build] {path.name} already contains annotations -> NOT overwritten"
                  + ("" if same else " (WARNING: its ids differ from the current test split!)"))
            return
    write_csv(path, rows, fields)


def main() -> None:
    parsed = read_jsonl(INTERIM / "nbs_parsed.jsonl")
    summary = {"seed": SEED, "steps": []}

    # F1
    kept, filtered = [], []
    for r in parsed:
        reason = None
        if "".join(r["options"]) != "abcde":
            reason = f"options {''.join(r['options'])} (need a-e)"
        elif len(r["correct"]) != 1:
            reason = f"{len(r['correct'])} correct options"
        if reason:
            filtered.append({"nbs_question_no": r["nbs_question_no"], "sector": r["sector"], "reason": reason,
                             "question": r["question"][:150]})
        else:
            kept.append(r)
    write_csv(REPORTS / "filtered_out.csv", filtered, ["nbs_question_no", "sector", "reason", "question"])
    summary["steps"].append({"step": "F1_exactly_one_correct_and_5_options", "before": len(parsed), "after": len(kept),
                             "removed": len(filtered), "removed_by_reason": dict(Counter(f["reason"] for f in filtered))})

    # D1/D2: same option set (order ignored) and the same or almost the same question (wording variant,
    # e.g. "..., tak" / ", ak je to potrebné"): at most MAX_EXTRA_WORDS extra words (see wording_variant)
    by_opts = defaultdict(list)
    for r in kept:
        by_opts[tuple(sorted(norm(t) for t in r["options"].values()))].append(r)
    dups, drop = [], set()
    for g in by_opts.values():
        if len(g) < 2:
            continue
        g = sorted(g, key=lambda r: r["nbs_question_no"])
        clusters = []                                   # greedy clustering by question similarity
        for r in g:
            for c in clusters:
                sim = jaccard(shingles(norm(r["question"])), shingles(norm(c[0]["question"])))
                if wording_variant(r["question"], c[0]["question"]):
                    c.append(r)
                    r["_sim"] = round(sim, 3)
                    break
            else:
                clusters.append([r])
        for c in clusters:
            if len(c) < 2:
                continue
            answers = {norm(r["options"][r["correct"][0]]) for r in c}
            for r in c:
                if len(answers) > 1:
                    drop.add(r["nbs_question_no"])
                    dups.append({"type": "D2_same_item_different_answer_all_dropped", "nbs_question_no": r["nbs_question_no"],
                                 "sector": r["sector"], "same_as": "|".join(str(x["nbs_question_no"]) for x in c if x is not r),
                                 "question": r["question"][:150]})
                elif r is not c[0]:
                    drop.add(r["nbs_question_no"])
                    exact = norm(r["question"]) == norm(c[0]["question"])
                    dups.append({"type": "D1_exact_duplicate_dropped" if exact else "D1b_wording_variant_dropped",
                                 "nbs_question_no": r["nbs_question_no"], "sector": r["sector"],
                                 "kept_nbs_question_no": c[0]["nbs_question_no"], "kept_sector": c[0]["sector"],
                                 "same_as": c[0]["nbs_question_no"], "similarity": 1.0 if exact else r["_sim"],
                                 "question": r["question"][:150]})
    deduped = [r for r in kept if r["nbs_question_no"] not in drop]
    # D3 (report only)
    by_q = defaultdict(list)
    for r in deduped:
        by_q[norm(r["question"])].append(r)
    for q, g in by_q.items():
        if len(g) > 1:
            for r in g[1:]:
                dups.append({"type": "D3_same_question_text_other_options_kept", "nbs_question_no": r["nbs_question_no"],
                             "sector": r["sector"], "same_as": g[0]["nbs_question_no"], "kept_sector": g[0]["sector"],
                             "question": r["question"][:150]})
    sh = {r["nbs_question_no"]: shingles(norm(r["question"] + " " + " ".join(r["options"].values()))) for r in deduped}
    index = defaultdict(set)
    for no, s in sh.items():
        for x in s:
            index[x].add(no)
    seen_pairs, near_pairs = set(), []
    for no, s in sh.items():
        cand = Counter()
        for x in s:
            if len(index[x]) <= 50:
                cand.update(index[x])
        for other, c in cand.items():
            if other <= no or c < 0.45 * len(s):
                continue
            j = len(s & sh[other]) / len(s | sh[other])
            if j >= 0.9 and (no, other) not in seen_pairs:
                seen_pairs.add((no, other))
                a = next(r for r in deduped if r["nbs_question_no"] == other)
                near_pairs.append((no, other))
                dups.append({"type": "D3_near_duplicate_kept", "nbs_question_no": other, "sector": a["sector"],
                             "same_as": no, "similarity": round(j, 3), "question": a["question"][:150]})
    write_csv(REPORTS / "duplicates.csv", dups,
              ["type", "nbs_question_no", "sector", "same_as", "kept_nbs_question_no", "kept_sector", "similarity", "question"])
    summary["steps"].append({"step": "D1_D2_deduplication", "before": len(kept), "after": len(deduped),
                             "removed": len(drop), "by_type": dict(Counter(d["type"] for d in dups)),
                             "cross_sector_duplicates": sum(1 for d in dups if d["type"].startswith("D1")
                                                            and d.get("kept_sector") != d["sector"])})

    # ids, shuffling, conversion
    full, order_log, not_shuffled = [], [], []
    for k, r in enumerate(sorted(deduped, key=lambda r: r["nbs_question_no"]), 1):
        qid = f"{ID_PREFIX}{k:04d}"
        orig = list("abcde")
        refs = LETTER_REF.search(r["question"] + " " + " ".join(r["options"].values()))
        perm = orig[:]
        if refs:
            not_shuffled.append({"id": qid, "nbs_question_no": r["nbs_question_no"], "match": refs.group(0)})
        else:
            random.Random(f"{SEED}:{qid}").shuffle(perm)
        options = [r["options"][o] for o in perm]
        answer = LETTERS[perm.index(r["correct"][0])]
        full.append({"id": qid, "source": SOURCE_NAME, "language": "slovak", "prompt": build_prompt(r["question"], options),
                     "answer": answer, "num_choices": 5, "split": "test", "sector": r["sector"],
                     "nbs_question_no": r["nbs_question_no"], "level": r["level"]})
        order_log.append({"id": qid, "nbs_question_no": r["nbs_question_no"], "page": r["page"],
                          "original_correct": r["correct"][0].upper(), "new_order_from_original": "".join(perm).upper(),
                          "answer": answer})
    write_jsonl(INTERIM / "option_order.jsonl", order_log)
    summary["letters_before_shuffle"] = letter_dist(order_log, lambda r: r["original_correct"])
    summary["letters_after_shuffle"] = letter_dist(full, lambda r: r["answer"])
    obs = list(summary["letters_after_shuffle"].values())
    exp = len(full) / 5
    chi2 = sum((o - exp) ** 2 / exp for o in obs)
    from scipy.stats import chi2 as chi2_dist
    summary["letters_after_shuffle_chi2_uniform"] = {"chi2": round(chi2, 3), "df": 4,
                                                     "p_value": round(float(chi2_dist.sf(chi2, 4)), 4)}
    summary["not_shuffled_letter_references"] = not_shuffled
    summary["full"] = {"rows": len(full), "by_sector": dict(Counter(r["sector"] for r in full)),
                       "by_sector_level": dict(Counter(f"{r['sector']}/{r['level']}" for r in full))}

    # train/test split (80/20, stratified by sector, seed 42) over GROUPS of related questions:
    # same question text (other options) or near-duplicates must end up in the same split
    parent = {r["nbs_question_no"]: r["nbs_question_no"] for r in full}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    first_by_text = {}
    for r in sorted(full, key=lambda r: r["nbs_question_no"]):
        t = norm(r["prompt"].split("Question:\n", 1)[1].split("\n\nOptions:\n")[0])
        if t in first_by_text:
            union(first_by_text[t], r["nbs_question_no"])
        first_by_text.setdefault(t, r["nbs_question_no"])
    for a_, b_ in near_pairs:
        union(a_, b_)
    # near-identical question texts (char-5-gram Jaccard >= 0.9), e.g. "doživotného" / "dočasného" variants
    q_pairs = near_question_pairs(full)
    for a_, b_ in q_pairs:
        union(a_, b_)
    groups = defaultdict(list)
    for r in full:
        groups[find(r["nbs_question_no"])].append(r)
    rng = random.Random(SEED)
    test_ids, alloc = set(), {}
    by_sector = defaultdict(list)
    for root in sorted(groups):
        g = groups[root]
        by_sector[min(g, key=lambda r: r["nbs_question_no"])["sector"]].append(g)
    for sector in sorted(by_sector):
        gs = by_sector[sector]
        n = sum(len(g) for g in gs)
        target = round(TEST_SHARE * n)
        rng.shuffle(gs)
        got = 0
        for g in gs:
            if got + len(g) <= target:
                test_ids.update(r["id"] for r in g)
                got += len(g)
        alloc[sector] = {"questions": n, "test": got, "train": n - got, "groups": len(gs)}
    for r in full:
        r["split"] = "test" if r["id"] in test_ids else "train"
    # counts by the sector of each question (a group of related questions may span two sectors;
    # it is stratified under the sector of its first question)
    alloc = {sec: {"questions": sum(1 for r in full if r["sector"] == sec),
                   "train": sum(1 for r in full if r["sector"] == sec and r["split"] == "train"),
                   "test": sum(1 for r in full if r["sector"] == sec and r["split"] == "test"),
                   "test_share_pct": round(100 * sum(1 for r in full if r["sector"] == sec and r["split"] == "test")
                                           / sum(1 for r in full if r["sector"] == sec), 1)}
             for sec in sorted({r["sector"] for r in full})}
    train = [r for r in full if r["split"] == "train"]
    test = [r for r in full if r["split"] == "test"]
    write_jsonl(DATA / "sk_nbs_full.jsonl", full)
    write_jsonl(DATA / "sk_nbs_train.jsonl", train)
    write_jsonl(DATA / "sk_nbs_test.jsonl", test)

    # overlap check between train and test
    qtext = lambda r: norm(r["prompt"].split("Question:\n", 1)[1].split("\n\nOptions:\n")[0])
    exact = sorted({qtext(r) for r in train} & {qtext(r) for r in test})
    tr_sh = {r["id"]: shingles(qtext(r)) for r in train}
    near_q = []
    idx = defaultdict(set)
    for i, sh_ in tr_sh.items():
        for x in sh_:
            idx[x].add(i)
    for r in test:
        s_ = shingles(qtext(r))
        cand = Counter()
        for x in s_:
            if len(idx[x]) <= 50:
                cand.update(idx[x])
        for i, c in cand.items():
            if c >= 0.45 * len(s_):
                j = jaccard(s_, tr_sh[i])
                if j >= 0.9:
                    near_q.append({"test_id": r["id"], "train_id": i, "question_jaccard": round(j, 3)})
    write_csv(REPORTS / "split_overlap.csv", near_q, ["test_id", "train_id", "question_jaccard"])
    if exact:
        raise SystemExit(f"train/test share {len(exact)} identical question texts - split is wrong")
    summary["split"] = {"seed": SEED, "test_share": TEST_SHARE, "by_sector": alloc,
                        "train": len(train), "test": len(test), "groups_total": len(groups),
                        "near_identical_question_pairs_grouped": len(q_pairs),
                        "groups_with_more_than_one_question": sum(1 for g in groups.values() if len(g) > 1),
                        "questions_in_multi_question_groups": sum(len(g) for g in groups.values() if len(g) > 1),
                        "overlap_identical_question_text": len(exact),
                        "overlap_near_identical_question_text_jaccard_ge_0.9": len(near_q),
                        "train_by_level": dict(Counter(r["level"] for r in train)),
                        "test_by_level": dict(Counter(r["level"] for r in test)),
                        "letters_train": letter_dist(train, lambda r: r["answer"]),
                        "letters_test": letter_dist(test, lambda r: r["answer"])}
    pilot, _ = stratified_sample(train, PILOT_SIZE, random.Random(SEED + 1))
    summary["pilot20"] = {"rows": len(pilot), "from": "train", "by_sector": dict(Counter(r["sector"] for r in pilot))}

    def sheet_rows(rows):
        out = []
        for r in rows:
            q = r["prompt"].split("Question:\n", 1)[1].split("\n\nOptions:\n")[0]
            opts = r["prompt"].split("\n\nOptions:\n", 1)[1].rsplit("\n\nAnswer:", 1)[0]
            out.append({"id": r["id"], "sector": r["sector"], "question": q, "options": opts,
                        "correct_answer": r["answer"]})
        return out
    fields = ["id", "sector", "question", "options", "correct_answer", "typ_otazky", "narocnost", "zavislost_od_SR",
              "kvalita", "poznamka"]
    rows = sheet_rows(test)
    for name, rr in (("annotator_A.csv", rows), ("annotator_B.csv", rows), ("pilot20.csv", sheet_rows(pilot))):
        safe_write_sheet(ANNOT / name, rr, fields)
    write_json(REPORTS / "build_summary.json", summary)
    for s in summary["steps"]:
        print(f"[build] {s['step']}: {s['before']} -> {s['after']}")
    print(f"[build] letters before shuffle {summary['letters_before_shuffle']}, after {summary['letters_after_shuffle']}")
    print(f"[build] full {len(full)}, train {len(train)}, test {len(test)}, pilot {len(pilot)} (from train)")
    print(f"[build] split by sector: { {k: (v['train'], v['test']) for k, v in alloc.items()} }")
    print(f"[build] overlap train/test: identical question texts {len(exact)}, near-identical (>=0.9) {len(near_q)}")


if __name__ == "__main__":
    main()
