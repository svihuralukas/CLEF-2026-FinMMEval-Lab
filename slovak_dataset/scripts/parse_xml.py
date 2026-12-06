#!/usr/bin/env python3
"""Step 1 - read the NBS questions from the official XML (primary source, version 2025-12-18).

Reads  raw/otazky-2025-12-18.xml (never modified)
Writes data/interim/nbs_parsed.jsonl   one record per question (same schema as the legacy PDF parser):
         nbs_question_no, sector, level, question, options{a..e}, correct, nbs_oblast, nbs_okruh, issues
       reports/parse_issues.csv        questions that fail a check or carry an info note
       reports/parse_summary.json      counts

XML structure (checked on the file):
  <OtazkyNaSkuskuOS Verzia="2025-12-18">
    <Otazka Narocnost="1|2" Oblast=".." Okruh=".." Sektor="Vse|PaZ|KT|Vkl|Uv|DDS|SDS">
      <Text>question</Text>
      <SpravnaOdpoved>correct answer</SpravnaOdpoved>          (exactly one per question)
      <NespravnaOdpoved>wrong answer</NespravnaOdpoved> x 4
  * correct answer = element SpravnaOdpoved; it is always written first, so in source order the
    correct option is always "a" (as in the PDF, where it is the bold option a.)
  * sector = attribute Sektor; level = attribute Narocnost (1 = stredný stupeň, 2 = vyšší stupeň;
    the general part has only 1 and is labelled "vseobecna"). The mapping of Narocnost to the
    PDF section titles is verified question by question in spot_check.py.
  * nbs_question_no = position in the XML (1..N) = the question number printed in the PDF (verified in spot_check.py)
  * Oblast / Okruh are copied unchanged (nbs_oblast, nbs_okruh); their meaning is not documented in the file.
Whitespace inside texts is collapsed to single spaces (counted in the summary).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter

from common import INTERIM, RAW_XML, REPORTS, XML_SECTORS, write_csv, write_json, write_jsonl


def clean(t: str | None, counter: Counter) -> str:
    t = t or ""
    c = re.sub(r"\s+", " ", t).strip()
    if c != t:
        counter["whitespace_collapsed"] += 1
    return c


def main() -> None:
    root = ET.parse(RAW_XML).getroot()
    version = root.get("Verzia")
    ws = Counter()
    out, issues = [], []
    for no, q in enumerate(root.findall("Otazka"), 1):
        correct = [clean(e.text, ws) for e in q.findall("SpravnaOdpoved")]
        wrong = [clean(e.text, ws) for e in q.findall("NespravnaOdpoved")]
        question = clean(q.findtext("Text"), ws)
        sector = XML_SECTORS.get(q.get("Sektor"), f"UNKNOWN:{q.get('Sektor')}")
        nar = q.get("Narocnost")
        level = "vseobecna" if sector == "vseobecna_cast" else {"1": "stredny", "2": "vyssi"}.get(nar, f"UNKNOWN:{nar}")
        texts = correct + wrong
        options = {"abcde"[i]: t for i, t in enumerate(texts[:5])}
        probs = []
        if len(correct) != 1:
            probs.append(f"{len(correct)} SpravnaOdpoved elements")
        if len(texts) != 5:
            probs.append(f"{len(texts)} options (expected 5)")
        if not question:
            probs.append("empty question")
        if any(not t for t in texts):
            probs.append("empty option")
        if len({t.lower() for t in texts}) < len(texts):
            probs.append("identical option texts")
        if sector.startswith("UNKNOWN") or level.startswith("UNKNOWN"):
            probs.append(f"unknown sector/level {q.get('Sektor')}/{nar}")
        if correct and correct[0].endswith("?") and not question.endswith("?"):
            probs.append("info: question mark at the end of the correct answer instead of the question")
        out.append({"nbs_question_no": no, "sector": sector, "level": level, "question": question,
                    "options": options, "correct": ["a"] if len(correct) == 1 else [],
                    "nbs_narocnost": nar, "nbs_oblast": q.get("Oblast"), "nbs_okruh": q.get("Okruh"),
                    "page": None, "issues": probs})
        for p in probs:
            issues.append({"nbs_question_no": no, "sector": sector, "level": level, "issue": p, "question": question[:150]})

    write_jsonl(INTERIM / "nbs_parsed.jsonl", out)
    write_csv(REPORTS / "parse_issues.csv", issues, ["nbs_question_no", "sector", "level", "issue", "question"])
    n_corr = Counter(min(len(r["correct"]), 2) for r in out)
    summary = {
        "source": RAW_XML.name, "xml_version_attribute": version, "questions_total": len(out),
        "by_sector": dict(Counter(r["sector"] for r in out)),
        "by_sector_level": dict(Counter(f"{r['sector']}/{r['level']}" for r in out)),
        "by_number_of_correct": {"0": n_corr[0], "1": n_corr[1], "2+": n_corr[2]},
        "correct_position_in_source": "always first (SpravnaOdpoved precedes NespravnaOdpoved) -> letter A",
        "questions_with_issues": sum(1 for r in out if any(not i.startswith("info:") for i in r["issues"])),
        "questions_with_info_notes": sum(1 for r in out if any(i.startswith("info:") for i in r["issues"])),
        "issue_types": dict(Counter(re.sub(r"^\d+ ", "", i["issue"]) for i in issues)),
        "texts_with_whitespace_collapsed": ws["whitespace_collapsed"],
        "oblast_values": sorted({r["nbs_oblast"] for r in out}, key=int),
        "okruh_values": sorted({r["nbs_okruh"] for r in out}, key=int),
    }
    write_json(REPORTS / "parse_summary.json", summary)
    print(f"[parse-xml] version {version}: {len(out)} questions; correct 0/1/2+: {n_corr[0]}/{n_corr[1]}/{n_corr[2]}; "
          f"issues: {summary['questions_with_issues']}, info notes: {summary['questions_with_info_notes']}")
    print(f"[parse-xml] by sector: {summary['by_sector']}")


if __name__ == "__main__":
    main()
