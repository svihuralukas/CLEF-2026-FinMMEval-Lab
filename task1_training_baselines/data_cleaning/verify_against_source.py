#!/usr/bin/env python3
"""Check every repaired training row against the original Hugging Face parquet files.

Run from task1_training_baselines/ after clean_train.py:
    python data_cleaning/verify_against_source.py

Needs the parquet cache written by prepare_public_task1_data.py (cache/public_sources/).
Checked sources: arabic_accounting, cfa_cpa, bhashabench (English). Rows from other
sources were not repaired by rule; if a repaired row's source parquet is missing,
it is reported as "source_not_available".

For each repaired row:
  arabic_accounting  option texts (in order) and answer letter must equal the source
                     ('text' block "الخيارات:" a)/a. lines without the Arabic letter prefix, 'answer')
  cfa_cpa            answer letter must equal the source 'answer'; every option text must occur in the
                     source 'query' (nothing invented); number of options >= number of source choices
  bhashabench_en     option texts must equal option_a..option_d, answer must equal correct_answer

Writes artifacts/cleaned/source_verification.csv and reports/source_verification_summary.json.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from common import (LETTERS, REPORT_DIR, SOURCE_CACHE_DIR, TRAIN_OUT_DIR, normalize_text, parse_prompt, read_jsonl,
                    soft_norm, write_csv, write_json)
from train_repairs import AR_BLOCK_LINE_RE, _ar_prefix_re


def load_parquets(d: Path):
    import pandas as pd
    files = sorted(d.rglob("*.parquet")) if d.exists() else []
    if not files:
        return None
    return pd.concat([pd.read_parquet(f).assign(_file=f.name) for f in files], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=str(SOURCE_CACHE_DIR))
    ap.add_argument("--annotated", default=str(TRAIN_OUT_DIR / "public_task1_train_annotated.jsonl"))
    args = ap.parse_args()
    cache = Path(args.cache_dir)

    rows, _ = read_jsonl(Path(args.annotated))
    repaired = [r for r in rows if r.get("prompt_changed")]
    src = {"arabic_accounting_train": load_parquets(cache / "arabic_accounting"),
           "cfa_cpa": load_parquets(cache / "cfa_cpa"),
           "bhashabench_en": load_parquets(cache / "bhashabench")}
    out = []
    for r in repaired:
        q, opts = parse_prompt(r["prompt"])
        mine = [t for _, t in (opts or [])]
        rec = {"id": r["id"], "source": r["source"], "action": r["action"], "answer": r["answer"],
               "num_options": len(mine), "status": "", "details": ""}
        raw_id = (r.get("orig_id") or r["id"]).split(":", 1)[1].split("#")[0]
        if r["source"] == "arabic_accounting_train":
            df = src["arabic_accounting_train"]
            if df is None:
                rec["status"] = "source_not_available"
            else:
                s = df[df["id"] == raw_id].iloc[0]
                block = s["text"].split("الخيارات:", 1)[1].strip().split("\n")
                src_opts = [AR_BLOCK_LINE_RE.match(x).group(1).strip() for x in block if AR_BLOCK_LINE_RE.match(x)]
                src_opts = [_ar_prefix_re(LETTERS[i]).sub("", t, count=1) for i, t in enumerate(src_opts)]
                ok_opts = [soft_norm(a) for a in src_opts] == [soft_norm(b) for b in mine]
                ok_ans = str(s["answer"]).strip().upper() == r["answer"]
                rec["status"] = "ok" if ok_opts and ok_ans else "MISMATCH"
                rec["details"] = f"options_equal={ok_opts}, answer_equal={ok_ans} (source {s['answer']})"
        elif r["source"].startswith("cfa_cpa"):
            df = src["cfa_cpa"]
            sheet = "English" if r["language"] == "english" else "Chinese"
            if df is None:
                rec["status"] = "source_not_available"
            else:
                cand = df[(df["id"] == raw_id) & (df["source_sheet"] == sheet)]
                qn = normalize_text(q)[:60]
                # the question may come from 'query' or (parser fallback) from 'text'
                cand = [s for _, s in cand.iterrows()
                        if qn in normalize_text(s["query"]) or qn in normalize_text(str(s["text"]))]
                if len(cand) != 1:
                    rec["status"] = "MISMATCH"
                    rec["details"] = f"{len(cand)} matching source rows"
                else:
                    s = cand[0]
                    query = soft_norm(s["query"] + "\n" + str(s["text"]))
                    missing = [LETTERS[i] for i, t in enumerate(mine) if soft_norm(t) not in query]
                    ok_ans = str(s["answer"]).strip().upper() == r["answer"]
                    ok_n = len(mine) >= len(s["choices"])
                    rec["status"] = "ok" if ok_ans and not missing and ok_n else "MISMATCH"
                    rec["details"] = (f"answer_equal={ok_ans} (source {s['answer']}), option_texts_found_in_source="
                                      f"{not missing}{'' if not missing else ' missing ' + ','.join(missing)}, "
                                      f"source_choices={list(s['choices'])}, file={s['_file']}")
        elif r["source"] == "bhashabench_en":
            df = src["bhashabench_en"]
            if df is None:
                rec["status"] = "source_not_available"
            else:
                s = df[df["id"] == raw_id].iloc[0]
                so = [s[f"option_{c}"] for c in "abcd"]
                ok_opts = [soft_norm(a) for a in so] == [soft_norm(b) for b in mine]
                ok_ans = str(s["correct_answer"]).strip().upper() == r["answer"]
                rec["status"] = "ok" if ok_opts and ok_ans else "MISMATCH"
                rec["details"] = f"options_equal={ok_opts}, answer_equal={ok_ans}; source options={so}"
        else:
            rec["status"] = "source_not_checked"
        out.append(rec)

    write_csv(TRAIN_OUT_DIR / "source_verification.csv", out,
              ["id", "source", "action", "answer", "num_options", "status", "details"])
    summary = {"repaired_rows": len(repaired),
               "by_source_status": {f"{k[0]} | {k[1]}": v for k, v in
                                    sorted(Counter((o["source"], o["status"]) for o in out).items())}}
    write_json(REPORT_DIR / "source_verification_summary.json", summary)
    print(f"[verify] {summary}")
    bad = [o for o in out if o["status"] == "MISMATCH"]
    for o in bad[:20]:
        print(f"  MISMATCH {o['id']}: {o['details']}")


if __name__ == "__main__":
    main()
