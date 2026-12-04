#!/usr/bin/env python3
"""Run the whole Slovak NBS dataset pipeline:  python slovak_dataset/scripts/run_all.py

1. parse_xml.py        XML 2025-12-18 -> data/interim/nbs_parsed.jsonl, reports/parse_issues.csv, parse_summary.json
2. build_dataset.py    filter, dedup, shuffle (seed 42), FinMMEval format, train/test 80/20, annotation sheets
3. spot_check.py       10 random XML questions checked against the PDF of the same version
(the legacy parser for the 2023 PDF, parse_pdf.py, is not part of this run)
4. agreement.py        only when both annotator sheets are completely filled in
5. make_report.py      reports/pipeline_report.md (all counts in one place)
Finalisation after resolving disagreements is a separate, manual step:
   python slovak_dataset/scripts/agreement.py --finalize
"""

import subprocess
import sys
from pathlib import Path

from common import ANNOT, read_csv

HERE = Path(__file__).resolve().parent


def run(script: str, *args: str) -> None:
    print(f"\n=== {script} {' '.join(args)}")
    subprocess.run([sys.executable, str(HERE / script), *args], check=True)


def sheets_complete() -> bool:
    fields = ("typ_otazky", "narocnost", "zavislost_od_SR", "kvalita")
    for name in ("annotator_A.csv", "annotator_B.csv"):
        p = ANNOT / name
        if not p.exists() or not all((r.get(f) or "").strip() for r in read_csv(p) for f in fields):
            return False
    return True


if __name__ == "__main__":
    run("parse_xml.py")
    run("build_dataset.py")
    run("spot_check.py")
    if sheets_complete():
        run("agreement.py")
    else:
        print("\n=== agreement.py SKIPPED: annotation sheets are not completely filled in yet")
    run("make_report.py")
