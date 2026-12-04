#!/usr/bin/env python3
"""LEGACY parser for the 2023-08-05 PDF (the current pipeline reads the 2025 XML, see parse_xml.py).

    python slovak_dataset/scripts/parse_pdf.py [--pdf raw/otazky-2023-08-05.pdf]

Reads  raw/otazky-2023-08-05.pdf (never modified)
Writes data/interim/nbs_parsed_pdf2023.jsonl   one record per question:
         page, sector, level, nbs_question_no, question, options[a-e], bold[a-e], bold_ratio[a-e], correct
       reports/legacy_pdf2023/parse_issues.csv   every question that fails a check
       reports/legacy_pdf2023/parse_summary.json counts (total / per sector / by number of correct options)

How the PDF is read (pdfplumber, line by line):
  * running header (top of page) and page number (bottom) are ignored
  * large section titles ("Všeobecná časť", "Sektor ...", "otázky pre stredný/vyšší stupeň") set sector and level
  * a line starting at the left margin with "N." starts question N; indented lines continue it
  * a line starting with "a." ... "e." at the option indent starts an option; deeper-indented lines continue it
    (so line breaks and page breaks inside a question or option are joined)
  * an option is correct when its text is set in bold (font name contains "bx"); the share of bold
    characters is kept, and partly-bold options are reported
"""

from __future__ import annotations

import re
from collections import Counter

import pdfplumber

import argparse
from pathlib import Path

from common import INTERIM, LEVELS, RAW_PDF_2023, REPORTS, SECTORS, write_csv, write_json, write_jsonl

OUT_JSONL = INTERIM / "nbs_parsed_pdf2023.jsonl"
OUT_REPORTS = REPORTS / "legacy_pdf2023"

HYPHEN_JOINS = []
HEADER_MAX_TOP = 60        # running header
FOOTER_MIN_TOP = 770       # page number
Q_START = re.compile(r"^(\d+)\.\s*(.*)$")
OPT_START = re.compile(r"^([a-e])\.\s*(.*)$")


def join(prev: str, nxt: str, where: str) -> str:
    """Join a continuation line. A word split by TeX hyphenation ("spotrebiteľ-" + "skom") is rejoined."""
    if prev.endswith("-") and nxt[:1].islower():
        HYPHEN_JOINS.append(f"{where}: {prev.split()[-1]}{nxt.split()[0]}")
        return prev[:-1] + nxt
    return prev + " " + nxt


def is_bold(ch: dict) -> bool:
    return "bx" in ch["fontname"].split("+")[-1]


def page_lines(page):
    for ln in page.extract_text_lines(return_chars=True, x_tolerance=1.5):
        if ln["top"] < HEADER_MAX_TOP or ln["top"] > FOOTER_MIN_TOP:
            continue
        chars = [c for c in ln["chars"] if c["text"].strip()]
        if not chars:
            continue
        yield {"text": ln["text"].strip(), "x0": ln["x0"], "top": ln["top"],
               "size": max(c["size"] for c in chars), "chars": chars}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", default=str(RAW_PDF_2023))
    pdf_path = Path(ap.parse_args().pdf)
    questions, cur, opt = [], None, None
    sector = level = None
    unknown_lines = []
    with pdfplumber.open(pdf_path) as pdf:
        n_pages = len(pdf.pages)
        for pno, page in enumerate(pdf.pages, 1):
            for ln in page_lines(page):
                t = ln["text"]
                if ln["size"] > 13:                                   # section titles
                    if t in SECTORS:
                        sector, level = SECTORS[t], ("vseobecna" if t == "Všeobecná časť" else None)
                    elif t in LEVELS:
                        level = LEVELS[t]
                    continue
                if sector is None:                                    # title pages
                    continue
                x = ln["x0"]
                m = Q_START.match(t)
                if x < 64 and m:
                    cur = {"page": pno, "sector": sector, "level": level, "nbs_question_no": int(m.group(1)),
                           "question": m.group(2), "q_bold_chars": 0, "q_chars": 0, "options": {}, "bold_counts": {},
                           "pages": [pno]}
                    questions.append(cur)
                    opt = None
                    cur["q_bold_chars"] += sum(is_bold(c) for c in ln["chars"])
                    cur["q_chars"] += len(ln["chars"])
                    continue
                if cur is None:
                    unknown_lines.append({"page": pno, "x0": round(x, 1), "text": t})
                    continue
                if pno not in cur["pages"]:
                    cur["pages"].append(pno)
                m = OPT_START.match(t)
                if 80 <= x < 95 and m:
                    opt = m.group(1)
                    if opt in cur["options"]:
                        cur.setdefault("issues", []).append(f"option {opt} appears twice")
                    cur["options"][opt] = m.group(2)
                    body = ln["chars"][2:]                            # without the "a." marker
                    cur["bold_counts"][opt] = [sum(is_bold(c) for c in body), len(body)]
                    continue
                if opt is None and 64 <= x < 80:                      # question continues
                    cur["question"] = join(cur["question"], t, f"q{cur['nbs_question_no']}")
                    cur["q_bold_chars"] += sum(is_bold(c) for c in ln["chars"])
                    cur["q_chars"] += len(ln["chars"])
                elif opt is not None and x >= 95:                     # option continues
                    cur["options"][opt] = join(cur["options"][opt], t, f"q{cur['nbs_question_no']}{opt}")
                    bc = cur["bold_counts"][opt]
                    bc[0] += sum(is_bold(c) for c in ln["chars"])
                    bc[1] += len(ln["chars"])
                else:
                    unknown_lines.append({"page": pno, "x0": round(x, 1), "text": t,
                                          "after": f"{cur['sector']}/{cur['nbs_question_no']}"})
                    cur.setdefault("issues", []).append(f"unexpected line (x0={x:.0f}): {t[:60]}")

    out, issues = [], []
    for q in questions:
        letters = "".join(sorted(q["options"]))
        ratio = {k: round(b / n, 3) if n else 0.0 for k, (b, n) in q["bold_counts"].items()}
        correct = [k for k in "abcde" if ratio.get(k, 0) >= 0.5]
        near = [k for k, r in ratio.items() if 0.9 <= r < 1.0]
        if near:
            probs.append(f"info: option(s) {','.join(near)} bold except a few symbol characters {[ratio[k] for k in near]}")
        probs = list(q.get("issues", []))
        if letters != "abcde":
            probs.append(f"options found: {letters or 'none'} (expected abcde)")
        if not correct:
            probs.append("no bold (correct) option")
        # >= 0.9 bold counts as bold: single quote marks / symbols come from non-bold fonts
        partial = [k for k, r in ratio.items() if 0.05 < r < 0.9]
        if partial:
            probs.append(f"partly bold option(s): {','.join(partial)} {[ratio[k] for k in partial]}")
        if q["q_chars"] and q["q_bold_chars"] / q["q_chars"] < 0.95:
            probs.append(f"question text not fully bold ({q['q_bold_chars']}/{q['q_chars']})")
        rec = {"page": q["page"], "pages": q["pages"], "sector": q["sector"], "level": q["level"],
               "nbs_question_no": q["nbs_question_no"], "question": q["question"].strip(),
               "options": {k: q["options"][k].strip() for k in sorted(q["options"])},
               "bold_ratio": ratio, "correct": correct, "issues": probs}
        out.append(rec)
    # numbering: questions are numbered 1..N continuously through the whole PDF
    all_nums = [r["nbs_question_no"] for r in out]
    numbering_global = {"first": min(all_nums), "last": max(all_nums),
                        "missing_numbers": sorted(set(range(1, max(all_nums) + 1)) - set(all_nums)),
                        "duplicate_numbers": sorted(n for n, c in Counter(all_nums).items() if c > 1),
                        "in_order": all_nums == sorted(all_nums)}
    by_sec = {}
    for r in out:
        by_sec.setdefault((r["sector"], r["level"]), []).append(r["nbs_question_no"])
    numbering = {}
    for k, nums in by_sec.items():
        numbering[f"{k[0]}/{k[1]}"] = {"count": len(nums), "first": min(nums), "last": max(nums)}
    for r in out:
        if r["nbs_question_no"] in numbering_global["duplicate_numbers"]:
            r["issues"].append("question number repeated")
        for p in r["issues"]:
            issues.append({"sector": r["sector"], "level": r["level"], "nbs_question_no": r["nbs_question_no"],
                           "page": r["page"], "issue": p, "question": r["question"][:150]})

    write_jsonl(OUT_JSONL, out)
    write_csv(OUT_REPORTS / "parse_issues.csv", issues, ["sector", "level", "nbs_question_no", "page", "issue", "question"])
    n_corr = Counter(min(len(r["correct"]), 2) for r in out)
    summary = {
        "pdf_pages": n_pages,
        "questions_total": len(out),
        "by_sector": dict(Counter(r["sector"] for r in out)),
        "by_sector_level": {f"{k[0]}/{k[1]}": v for k, v in Counter((r["sector"], r["level"]) for r in out).items()},
        "by_number_of_correct": {"0": n_corr[0], "1": n_corr[1], "2+": n_corr[2]},
        "by_number_of_correct_exact": dict(sorted(Counter(len(r["correct"]) for r in out).items())),
        "questions_with_issues": sum(1 for r in out if any(not i.startswith("info:") for i in r["issues"])),
        "questions_with_info_notes": sum(1 for r in out if any(i.startswith("info:") for i in r["issues"])),
        "issue_types": dict(Counter(re.sub(r"[:(].*", "", i["issue"]).strip() for i in issues)),
        "lines_not_assigned": unknown_lines[:50],
        "numbering_global": numbering_global,
        "numbering_by_section": numbering,
        "hyphenation_joins": HYPHEN_JOINS,
    }
    write_json(OUT_REPORTS / "parse_summary.json", summary)
    print(f"[parse] {n_pages} pages, {len(out)} questions; correct options 0/1/2+: "
          f"{n_corr[0]}/{n_corr[1]}/{n_corr[2]}; questions with issues: {summary['questions_with_issues']}")
    print(f"[parse] by sector: {summary['by_sector']}")
    if unknown_lines:
        print(f"[parse] {len(unknown_lines)} lines could not be assigned (see parse_summary.json)")


if __name__ == "__main__":
    main()
