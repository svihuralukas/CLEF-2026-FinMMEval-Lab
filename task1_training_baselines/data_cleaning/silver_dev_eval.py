#!/usr/bin/env python3
"""Measure how accurate our silver-labelling procedure is, using the golden dev set.

The 338 dev questions are labelled with the same three LLMs and the same procedure as the
test set; the resulting silver labels are compared with the official dev gold answers.
Accuracy per agreement group (unanimous / majority / manual) is an estimate of how reliable
the test labels in the same groups are.

Procedure (same as for the test set):
  * all three LLMs agree                -> that letter is the silver label
  * otherwise                           -> a person picks the answer by hand (without seeing gold)
  * Chinese item that is a translation  -> gets the silver label of its English original
    of an English dev item                 (pairs: data_cleaning/dev_en_zh_pairs_review.csv)

Run from task1_training_baselines/ (all files live in gold/dev_labeling/, which is git-ignored):

  1) python data_cleaning/silver_dev_eval.py prepare
       -> gold/dev_labeling/batches/dev_batch_NN_<lang>.txt   prompt + ~35 questions, no answers
          gold/dev_labeling/batches/PROMPT.txt, batches_manifest.csv
  2) paste each batch file into a NEW chat of each model; save the model's reply as
       gold/dev_labeling/raw/<model>/dev_batch_NN_<lang>.txt          <model> = claude | gpt | gemini
  3) python data_cleaning/silver_dev_eval.py collect
       -> gold/dev_labeling/<model>_dev_labeled.jsonl  (checks: every id once, valid letter;
          lists batches that must be asked again)
  4) python data_cleaning/silver_dev_eval.py sheet
       -> gold/dev_labeling/dev_resolution_sheet.csv   disagreements WITHOUT gold; fill column "resolved"
          (Chinese items with an English pair are not in the sheet - they take the English label)
  5) python data_cleaning/silver_dev_eval.py evaluate
       -> gold/dev_labeling/dev_silver_accuracy.json / .md, dev_silver_vs_gold.csv
  Optional: python data_cleaning/silver_dev_eval.py pairs   (recomputes EN-ZH candidates, compares with review file)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import (CLEAN_DIR, DEV_FILE, GOLD_DIR, LETTERS, LLM_NAMES, REPORT_DIR, TEST_FILE, parse_prompt,
                    read_jsonl, write_csv, write_json, write_jsonl)

WORK = GOLD_DIR / "dev_labeling"
BATCH_DIR = WORK / "batches"
RAW_DIR = WORK / "raw"
PAIR_FILE = CLEAN_DIR / "dev_en_zh_pairs_review.csv"
BATCH_SIZE = 40
LANG_CODE = {"english": "en", "chinese": "zh", "arabic": "ar", "hindi": "hi"}

PROMPT = """You are answering multiple-choice questions from financial exams.
Each question below starts with a line "### id: <id>", followed by the question and its lettered options.

Rules:
- For every question choose exactly one option: the single best answer.
- Answer every question, even if you are unsure. Do not skip any.
- Do not explain your answers. Do not use web search or other tools.
- Reply with ONLY one code block that contains one JSON object per line, one line per question,
  in the same order as the questions, exactly in this format:
{"id": "<id>", "answer": "<letter>"}
- "answer" must be one of the option letters of that question (A, B, C, ...).

Questions:
"""


# ------------------------------------------------------------------ helpers
def load_dev() -> list[dict]:
    if not DEV_FILE.exists():
        raise SystemExit(f"{DEV_FILE} not found - run build_dev_gold.py first")
    return read_jsonl(DEV_FILE)[0]


def load_pairs() -> dict[str, str]:
    """{zh_id: en_id} for confirmed translation pairs."""
    pairs = {}
    with PAIR_FILE.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["decision"] == "confirmed" and r["en_id"].strip():
                pairs[r["zh_id"]] = r["en_id"].strip()
    return pairs


def group_of(v: list[str]) -> str:
    return {1: "unanimous", 2: "majority", 3: "manual"}[len(set(v))]


# ------------------------------------------------------------------ 1) prepare
def prepare() -> None:
    dev = load_dev()
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    (BATCH_DIR / "PROMPT.txt").write_text(PROMPT, encoding="utf-8")
    manifest, no = [], 0
    for lang in ("english", "chinese", "arabic", "hindi"):
        items = [r for r in dev if r["language"] == lang]
        n_batches = -(-len(items) // BATCH_SIZE)
        size = -(-len(items) // n_batches)                      # equal-sized batches
        for b in range(n_batches):
            chunk = items[b * size:(b + 1) * size]
            no += 1
            name = f"dev_batch_{no:02d}_{LANG_CODE[lang]}.txt"
            blocks = []
            for r in chunk:
                q, opts = parse_prompt(r["prompt"])
                blocks.append(f"### id: {r['id']}\nQuestion:\n{q}\nOptions:\n" +
                              "\n".join(f"{l}. {t}" for l, t in opts))
            (BATCH_DIR / name).write_text(PROMPT + "\n" + "\n\n".join(blocks) + "\n", encoding="utf-8")
            manifest.append({"batch": name, "language": lang, "questions": len(chunk),
                             "first_id": chunk[0]["id"], "last_id": chunk[-1]["id"]})
    write_csv(BATCH_DIR / "batches_manifest.csv", manifest, ["batch", "language", "questions", "first_id", "last_id"])
    for m in ("claude", "gpt", "gemini"):
        (RAW_DIR / m).mkdir(parents=True, exist_ok=True)
    print(f"[silver-dev] {len(manifest)} batches, {sum(m['questions'] for m in manifest)} questions -> {BATCH_DIR}")
    for m in manifest:
        print(f"  {m['batch']}: {m['questions']}")


# ------------------------------------------------------------------ 3) collect
OBJ_RE = re.compile(r"\{[^{}]*\}")


def collect() -> None:
    dev = load_dev()
    nc = {r["id"]: r["num_choices"] for r in dev}
    with (BATCH_DIR / "batches_manifest.csv").open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    batch_ids = {}
    for m in manifest:
        text = (BATCH_DIR / m["batch"]).read_text(encoding="utf-8")
        batch_ids[m["batch"]] = re.findall(r"^### id: (\S+)$", text, re.M)
    ok_all = True
    for model in LLM_NAMES:
        answers, problems = {}, []
        for m in manifest:
            raw = RAW_DIR / model / m["batch"]
            want = batch_ids[m["batch"]]
            if not raw.exists():
                problems.append(f"{m['batch']}: file missing ({raw})")
                continue
            got = {}
            for s in OBJ_RE.findall(raw.read_text(encoding="utf-8")):
                try:
                    o = json.loads(s)
                except json.JSONDecodeError:
                    continue
                i, a = str(o.get("id", "")).strip(), str(o.get("answer", "")).strip().upper().strip("().")
                if i in got and got[i] != a:
                    problems.append(f"{m['batch']}: {i} answered twice differently")
                got[i] = a
            missing = [i for i in want if i not in got]
            extra = [i for i in got if i not in want]
            bad = [i for i in want if i in got and got[i] not in LETTERS[: nc[i]]]
            if missing or extra or bad:
                problems.append(f"{m['batch']}: missing {len(missing)} {missing[:3]}, unknown ids {extra[:3]}, "
                                f"invalid letters {[(i, got[i]) for i in bad[:3]]}")
            for i in want:
                if i in got and i not in bad:
                    answers[i] = got[i]
        print(f"[collect] {model}: {len(answers)}/{len(dev)} valid answers")
        for p in problems:
            print(f"    - {p}")
        if len(answers) == len(dev):
            write_jsonl(WORK / f"{model}_dev_labeled.jsonl",
                        [{"id": r["id"], "answer": answers[r["id"]]} for r in dev])
            print(f"    -> {WORK / f'{model}_dev_labeled.jsonl'}")
        else:
            ok_all = False
    if not ok_all:
        raise SystemExit("Some answers are missing or invalid - ask the model again for the listed batches "
                         "(new chat, same batch file) and save the reply over the raw file.")


def load_votes(dev: list[dict]) -> dict[str, dict[str, str]]:
    ids = {r["id"] for r in dev}
    nc = {r["id"]: r["num_choices"] for r in dev}
    votes = {}
    for n in LLM_NAMES:
        path = WORK / f"{n}_dev_labeled.jsonl"
        if not path.exists():
            raise SystemExit(f"missing {path} - run 'collect' first")
        rows, _ = read_jsonl(path, tolerant=True)
        a = {r["id"]: str(r.get("answer", "")).strip().upper() for r in rows}
        bad = [i for i in ids if a.get(i, "") not in LETTERS[: nc[i]]]
        if bad or set(a) - ids:
            raise SystemExit(f"{n}: {len(bad)} missing/invalid answers, {len(set(a) - ids)} unknown ids")
        votes[n] = a
    return votes


# ------------------------------------------------------------------ 4) sheet
def sheet() -> None:
    dev = load_dev()
    votes = load_votes(dev)
    pairs = load_pairs()
    out, skipped = [], 0
    for r in dev:
        v = [votes[n][r["id"]] for n in LLM_NAMES]
        g = group_of(v)
        if g == "unanimous":
            continue
        if r["id"] in pairs:            # takes the label of its English original
            skipped += 1
            continue
        q, opts = parse_prompt(r["prompt"])
        top, cnt = Counter(v).most_common(1)[0]
        out.append({"id": r["id"], "language": r["language"], "group": g, **dict(zip(LLM_NAMES, v)),
                    "llm_majority": top if cnt >= 2 else "", "resolved": "",
                    "question": q, "options": "\n".join(f"{l}. {t}" for l, t in opts)})
    path = WORK / "dev_resolution_sheet.csv"
    if path.exists():
        raise SystemExit(f"{path} already exists - delete or rename it first (it may contain your decisions)")
    write_csv(path, out, ["id", "language", "group", *LLM_NAMES, "llm_majority", "resolved", "question", "options"])
    print(f"[sheet] {len(out)} questions to resolve by hand ({dict(Counter(o['group'] for o in out))}); "
          f"{skipped} paired Chinese items skipped (they take the English label) -> {path}")


# ------------------------------------------------------------------ 5) evaluate
def acc(rows: list[dict], key: str) -> dict:
    n = len(rows)
    c = sum(1 for r in rows if r[key] == r["gold"])
    return {"n": n, "correct": c, "accuracy": round(c / n, 4) if n else None}


def evaluate() -> None:
    dev = load_dev()
    by_id = {r["id"]: r for r in dev}
    votes = load_votes(dev)
    pairs = load_pairs()
    resolved = {}
    sp = WORK / "dev_resolution_sheet.csv"
    if sp.exists():
        with sp.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                val = row["resolved"].strip().upper()
                if val:
                    if val not in LETTERS[: by_id[row["id"]]["num_choices"]]:
                        raise SystemExit(f"invalid resolved letter {val!r} for {row['id']}")
                    resolved[row["id"]] = val

    def own_silver(i: str) -> str | None:
        v = [votes[n][i] for n in LLM_NAMES]
        return v[0] if group_of(v) == "unanimous" else resolved.get(i)

    rows, unresolved = [], []
    for r in dev:
        i = r["id"]
        v = [votes[n][i] for n in LLM_NAMES]
        g = group_of(v)
        top, cnt = Counter(v).most_common(1)[0]
        if i in pairs:
            silver, how = own_silver(pairs[i]), "copied_from_en_pair"
        else:
            silver, how = own_silver(i), ("llm_unanimous" if g == "unanimous" else "resolved_by_hand")
        if silver is None:
            unresolved.append(pairs.get(i, i))
            continue
        if g == "majority":
            sub = "majority:silver=llm_majority" if silver == top else "majority:silver_overrides_majority"
        else:
            sub = g
        rows.append({"id": i, "language": r["language"], "gold": r["answer"], "silver": silver, "silver_source": how,
                     **dict(zip(LLM_NAMES, v)), "llm_majority": top if cnt >= 2 else "", "group": g,
                     "subgroup": sub, "en_pair": pairs.get(i, "")})
    if unresolved:
        raise SystemExit(f"{len(set(unresolved))} disagreements have no 'resolved' value in {sp} "
                         f"(e.g. {sorted(set(unresolved))[:3]}); run 'sheet' and fill them in first.")
    langs = sorted({r["language"] for r in rows})
    groups = ("unanimous", "majority", "manual")
    rep = {
        "n": len(rows),
        "group_sizes": dict(Counter(r["group"] for r in rows)),
        "silver_overall": acc(rows, "silver"),
        "silver_by_language": {l: acc([r for r in rows if r["language"] == l], "silver") for l in langs},
        "silver_by_group": {g: acc([r for r in rows if r["group"] == g], "silver") for g in groups},
        "silver_by_subgroup": {s: acc([r for r in rows if r["subgroup"] == s], "silver")
                               for s in sorted({r["subgroup"] for r in rows})},
        "silver_by_source": {s: acc([r for r in rows if r["silver_source"] == s], "silver")
                             for s in sorted({r["silver_source"] for r in rows})},
        "silver_by_group_language": {g: {l: acc([r for r in rows if r["group"] == g and r["language"] == l], "silver")
                                         for l in langs} for g in groups},
        "llm_overall": {n: acc(rows, n) for n in LLM_NAMES},
        "llm_by_language": {n: {l: acc([r for r in rows if r["language"] == l], n) for l in langs} for n in LLM_NAMES},
        "llm_majority_vote_where_exists": acc([r for r in rows if r["llm_majority"]], "llm_majority"),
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
    md += [line(f"silver – {s}", a) for s, a in rep["silver_by_source"].items()]
    md += [line(f"{n} – celkovo", a) for n, a in rep["llm_overall"].items()]
    md += [line("väčšina 3 LLM (kde existuje)", rep["llm_majority_vote_where_exists"])]
    md += ["", "| LLM | " + " | ".join(langs) + " |", "|---|" + "---:|" * len(langs)]
    md += [f"| {n} | " + " | ".join(f"{rep['llm_by_language'][n][l]['accuracy']:.1%}" for l in langs) + " |"
           for n in LLM_NAMES]
    (WORK / "dev_silver_accuracy.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[evaluate] silver accuracy {rep['silver_overall']}")
    print(f"[evaluate] by group {rep['silver_by_group']}")
    print(f"[evaluate] wrote {WORK / 'dev_silver_accuracy.md'} (aggregates may go to the report, per-item files may not)")


# ------------------------------------------------------------------ pairs (optional check)
def pairs_cmd() -> None:
    from en_zh_pairing import assign, pair_scores
    dev = load_dev()
    en = [r for r in dev if r["language"] == "english"]
    zh = [r for r in dev if r["language"] == "chinese"]

    def item(r):
        q, o = parse_prompt(r["prompt"])
        return {"id": r["id"], "text": q + "\n" + "\n".join(f"{l}. {t}" for l, t in o), "num_choices": r["num_choices"]}
    S, _, _ = pair_scores([item(r) for r in en], [item(r) for r in zh])
    auto = {zh[i]["id"]: (en[j]["id"], round(float(S[i, j]), 4)) for i, j in assign(S)}
    review = {}
    with PAIR_FILE.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            review[r["zh_id"]] = r
    out = []
    for z in sorted(r["id"] for r in zh):
        a = auto.get(z, ("", ""))
        rv = review.get(z, {})
        final = rv.get("en_id", "") if rv.get("decision") == "confirmed" else ""
        out.append({"zh_id": z, "auto_en_id": a[0], "score": a[1], "review_decision": rv.get("decision", "not_reviewed"),
                    "final_en_id": final, "differs_from_auto": final != a[0], "note": rv.get("note", "")})
    write_csv(REPORT_DIR / "dev_en_zh_pairs.csv", out,
              ["zh_id", "final_en_id", "review_decision", "auto_en_id", "score", "differs_from_auto", "note"])
    paired_en = {o["final_en_id"] for o in out if o["final_en_id"]}
    print(f"[pairs] {len(paired_en)} confirmed pairs; zh without pair: "
          f"{[o['zh_id'] for o in out if not o['final_en_id']]}; en without pair: "
          f"{sorted(r['id'] for r in en if r['id'] not in paired_en)}; "
          f"review differs from auto: {sum(o['differs_from_auto'] for o in out)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "collect", "sheet", "evaluate", "pairs"))
    cmd = ap.parse_args().command
    {"prepare": prepare, "collect": collect, "sheet": sheet, "evaluate": evaluate, "pairs": pairs_cmd}[cmd]()
