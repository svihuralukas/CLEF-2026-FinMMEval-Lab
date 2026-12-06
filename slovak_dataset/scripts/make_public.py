#!/usr/bin/env python3
"""Write the public release files (no NBS question texts) into slovak_dataset/public/.

    python slovak_dataset/scripts/make_public.py

- public/annotations.csv  id, NBS question number, sector, level, split + both annotators' labels and final labels
                          (test split); train rows only carry id/number/sector/level/split
- public/split.csv        id -> train/test (reproducibility of the split)
- public/reports/*.csv    copies of reports/*.csv without columns that contain question or answer text
"""
import csv
import json
from pathlib import Path

from common import ANNOT, BASE, DATA, REPORTS, read_csv, read_jsonl, write_csv

PUB = BASE / "public"
FIELDS = ["typ_otazky", "narocnost", "zavislost_od_SR", "kvalita"]
TEXT_COLS = {"question", "correct_text", "options", "poznamka", "poznamka_A", "poznamka_B"}


def main() -> None:
    (PUB / "reports").mkdir(parents=True, exist_ok=True)
    train, test = read_jsonl(DATA / "sk_nbs_train.jsonl"), read_jsonl(DATA / "sk_nbs_test.jsonl")
    A = {r["id"]: r for r in read_csv(ANNOT / "annotator_A.csv")}
    B = {r["id"]: r for r in read_csv(ANNOT / "annotator_B.csv")}
    final = {r["id"]: r for r in read_jsonl(DATA / "sk_nbs_test_final.jsonl")}
    cols = ["id", "nbs_question_no", "sector", "level", "split"] + \
        [f"{p}_{f}" for p in ("A", "B", "final") for f in FIELDS] + ["in_fin_only", "annotation_note"]
    rows = []
    for r in train + test:
        row = {c: "" for c in cols}
        row.update({k: r.get(k, "") for k in ("id", "nbs_question_no", "sector", "level")})
        row["split"] = r.get("split", "")
        if r["id"] in A:
            for f in FIELDS:
                row[f"A_{f}"], row[f"B_{f}"] = A[r["id"]][f], B[r["id"]][f]
                row[f"final_{f}"] = final[r["id"]][f] if r["id"] in final else ""
            row["annotation_note"] = final[r["id"]].get("annotation_note", "") if r["id"] in final else ""
            row["in_fin_only"] = int(r["id"] in final and final[r["id"]]["typ_otazky"] != "vseobecne_pravo")
        rows.append(row)
    write_csv(PUB / "annotations.csv", rows, cols)
    write_csv(PUB / "split.csv", [{"id": r["id"], "split": r["split"]} for r in rows], ["id", "split"])
    for p in sorted(REPORTS.glob("*.csv")):
        rep = read_csv(p)
        if not rep:
            continue
        keep = [c for c in rep[0] if c not in TEXT_COLS]
        write_csv(PUB / "reports" / p.name, [{c: r[c] for c in keep} for r in rep], keep)
    print(f"[public] {len(rows)} rows -> {PUB / 'annotations.csv'}; reports without text -> {PUB / 'reports'}")


if __name__ == "__main__":
    main()
