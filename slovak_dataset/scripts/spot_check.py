#!/usr/bin/env python3
"""Random check of N questions from the XML-based dataset against the official PDF (same version), seed 42.

Independent of the XML reader: the PDF is read as raw characters (pdfplumber), grouped into lines.
For each sampled question (default N = 10) the script finds the block that starts with "<nbs_question_no>."
and checks (spaces and hyphenation ignored):
  * the question number in the PDF equals nbs_question_no (= position in the XML)
  * the question text occurs in that block
  * the 5 option texts are exactly the 5 options a-e of the block (order ignored)
  * the option marked correct in the dataset is the one (and only one) set in bold in the PDF
  * the running header of the page names the same sector and level (stredný / vyšší stupeň)
Writes reports/spot_check.csv and prints a summary.
"""

from __future__ import annotations

import argparse
import random
import re

import pdfplumber

from common import DATA, RAW_PDF, REPORTS, SECTOR_NAMES, SEED, read_jsonl, write_csv

LEVEL_WORD = {"stredny": "stredný", "vyssi": "vyšší"}


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s.replace("-", ""))


def page_lines(page):
    rows = {}
    for c in page.chars:
        if c["text"].strip():
            rows.setdefault(round(c["top"]), []).append(c)
    return [sorted(rows[t], key=lambda c: c["x0"]) for t in sorted(rows)]


def text(cs) -> str:
    return "".join(c["text"] for c in cs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=10)
    n = ap.parse_args().n
    full = read_jsonl(DATA / "sk_nbs_full.jsonl")
    sample = sorted(random.Random(SEED).sample(full, n), key=lambda r: r["nbs_question_no"])
    wanted = {r["nbs_question_no"] for r in sample}
    out = []
    with pdfplumber.open(RAW_PDF) as pdf:
        where = {}
        for pno, page in enumerate(pdf.pages, 1):                 # locate the pages of the sampled questions
            for l in page_lines(page):
                m = re.match(r"(\d+)\.", text(l))
                if m and l[0]["x0"] < 64 and int(m.group(1)) in wanted:
                    where[int(m.group(1))] = pno
            if len(where) == len(wanted):
                break
        for r in sample:
            no = r["nbs_question_no"]
            rec = {"id": r["id"], "nbs_question_no": no, "pdf_page": where.get(no), "sector": r["sector"],
                   "level": r["level"], "answer": r["answer"]}
            if no not in where:
                out.append({**rec, "number_found": False, "ok": False})
                continue
            lines = page_lines(pdf.pages[where[no] - 1])
            header = squash(" ".join(text(l) for l in lines if l[0]["top"] < 60))
            body = [l for l in lines if 60 < l[0]["top"] < 770]
            start = next(i for i, l in enumerate(body) if re.match(rf"{no}\.", text(l)) and l[0]["x0"] < 64)
            end = next((i for i in range(start + 1, len(body)) if re.match(r"\d+\.", text(body[i]))
                        and body[i][0]["x0"] < 64), len(body))
            block, opts_pdf, cur = body[start:end], {}, None
            for l in block:
                m = re.match(r"([a-e])\.", text(l))
                if m and 80 <= l[0]["x0"] < 95:
                    cur = m.group(1)
                    opts_pdf[cur] = l[2:]
                elif cur:
                    opts_pdf[cur] += l
            pdf_opts = {k: squash(text(v)) for k, v in opts_pdf.items()}
            bold = {pdf_opts[k] for k, v in opts_pdf.items() if sum("bx" in c["fontname"] for c in v) / len(v) > 0.5}
            q = r["prompt"].split("Question:\n", 1)[1].split("\n\nOptions:\n")[0]
            opts = dict(l.split(". ", 1) for l in r["prompt"].split("\n\nOptions:\n", 1)[1].rsplit("\n\nAnswer:", 1)[0].split("\n"))
            level_ok = r["level"] == "vseobecna" or squash(LEVEL_WORD[r["level"]]) in header
            checks = {"number_found": True,
                      "question_in_block": squash(q) in squash("".join(text(l) for l in block)),
                      "options_equal_pdf_options": sorted(squash(t) for t in opts.values()) == sorted(pdf_opts.values()),
                      "correct_option_is_the_bold_one": bold == {squash(opts[r["answer"]])},
                      "header_sector_and_level_match": squash(SECTOR_NAMES[r["sector"]]) in header and level_ok}
            out.append({**rec, **checks, "ok": all(checks.values()), "question": q[:120],
                        "correct_text": opts[r["answer"]][:120]})
    fields = ["id", "nbs_question_no", "pdf_page", "sector", "level", "answer", "number_found", "question_in_block",
              "options_equal_pdf_options", "correct_option_is_the_bold_one", "header_sector_and_level_match", "ok",
              "question", "correct_text"]
    write_csv(REPORTS / "spot_check.csv", out, fields)
    ok = sum(bool(o["ok"]) for o in out)
    print(f"[spot-check] {ok}/{len(out)} XML questions match the PDF {RAW_PDF.name} "
          f"(pages {sorted(o['pdf_page'] for o in out if o['pdf_page'])})")
    for o in out:
        if not o["ok"]:
            print("  FAIL", o["id"], {k: v for k, v in o.items() if v is False})


if __name__ == "__main__":
    main()
