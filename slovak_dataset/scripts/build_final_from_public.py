#!/usr/bin/env python3
"""Rebuild the final annotated Slovak test sets from the public annotations (no annotation sheets needed).

    python slovak_dataset/scripts/download_source.py
    python slovak_dataset/scripts/run_all.py
    python slovak_dataset/scripts/build_final_from_public.py

Joins data/sk_nbs_test.jsonl (from run_all.py) with the final labels in public/annotations.csv by id and writes
data/sk_nbs_test_final.jsonl and data/sk_nbs_test_final_fin_only.jsonl, byte-identical to the files produced by
agreement.py --finalize.
"""
from common import BASE, DATA, read_csv, read_jsonl, write_jsonl

EXCLUDE_KVALITA = {"chybna", "zastarana"}


def main() -> None:
    lab = {r["id"]: r for r in read_csv(BASE / "public" / "annotations.csv") if r["split"] == "test"}
    test = read_jsonl(DATA / "sk_nbs_test.jsonl")
    if [r["id"] for r in test] != list(lab):
        raise SystemExit("public/annotations.csv does not match data/sk_nbs_test.jsonl (ids/order differ)")
    out = []
    for r in test:
        a = lab[r["id"]]
        if a["final_kvalita"] in EXCLUDE_KVALITA:
            continue
        out.append({**r, "typ_otazky": a["final_typ_otazky"], "narocnost": int(a["final_narocnost"]),
                    "zavislost_od_SR": a["final_zavislost_od_SR"], "kvalita": a["final_kvalita"],
                    "annotation_note": a["annotation_note"]})
    fin_only = [r for r in out if r["typ_otazky"] != "vseobecne_pravo"]
    write_jsonl(DATA / "sk_nbs_test_final.jsonl", out)
    write_jsonl(DATA / "sk_nbs_test_final_fin_only.jsonl", fin_only)
    print(f"[final] {len(out)} -> data/sk_nbs_test_final.jsonl, {len(fin_only)} -> data/sk_nbs_test_final_fin_only.jsonl")


if __name__ == "__main__":
    main()
