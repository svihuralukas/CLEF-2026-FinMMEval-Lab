#!/usr/bin/env python3
"""Step 8 - inter-annotator agreement and the final annotated dataset.

1) After both annotators have filled annotation/annotator_A.csv and annotator_B.csv independently:
       python slovak_dataset/scripts/agreement.py
   -> reports/agreement.json, reports/agreement.md
      (Cohen's kappa per field, quadratic-weighted kappa for narocnost, % agreement, label counts)
   -> annotation/disagreements.csv   one row per (id, field) where A != B; column "final" is empty
2) Resolve the disagreements together and write the agreed value into column "final", then:
       python slovak_dataset/scripts/agreement.py --finalize
   -> data/sk_nbs_test_final.jsonl            test split + agreed annotation fields,
                                               without questions whose kvalita is "chybna" or "zastarana"
      data/sk_nbs_test_final_fin_only.jsonl   the same, additionally without typ_otazky "vseobecne_pravo"
                                               (only financial-market questions)
      reports/final_summary.json
The training split is neither annotated nor filtered.

Values are normalised before comparison (lower case, no diacritics: "áno" -> "ano").
"""

from __future__ import annotations

import argparse
import unicodedata
from collections import Counter

from common import ANNOT, DATA, REPORTS, read_csv, read_jsonl, write_csv, write_json, write_jsonl

FIELDS = {
    "typ_otazky": ["pravna_regulacna", "vseobecne_pravo", "konceptualna", "faktograficka", "vypoctova"],
    "narocnost": ["1", "2", "3"],
    "zavislost_od_SR": ["ano", "nie"],
    "kvalita": ["ok", "nejednoznacna", "zastarana", "chybna"],
}
EXCLUDE_KVALITA = {"chybna", "zastarana"}


def clean(v: str) -> str:
    v = unicodedata.normalize("NFKD", (v or "").strip().lower())
    return "".join(c for c in v if not unicodedata.combining(c)).replace(" ", "_")


def cohen_kappa(a: list[str], b: list[str], labels: list[str], weights: str | None = None) -> float | None:
    """Cohen's kappa; weights='quadratic' gives the weighted version for ordinal labels (in `labels` order)."""
    n, k = len(a), len(labels)
    if n == 0:
        return None
    idx = {l: i for i, l in enumerate(labels)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(obs[i]) for i in range(k)]
    cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    if weights == "quadratic":
        w = [[((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)] for i in range(k)]
    else:
        w = [[0.0 if i == j else 1.0 for j in range(k)] for i in range(k)]
    po = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k)) / n
    pe = sum(w[i][j] * ra[i] * cb[j] for i in range(k) for j in range(k)) / (n * n)
    if pe == 0:
        return 1.0 if po == 0 else None
    return round(1 - po / pe, 4)


def interpret(k: float | None) -> str:
    if k is None:
        return "–"
    for lim, txt in ((0.2, "slabá"), (0.4, "mierna"), (0.6, "stredná"), (0.8, "značná")):
        if k <= lim:
            return txt
    return "takmer úplná"          # Landis & Koch (1977)


def load_pair():
    A, B = read_csv(ANNOT / "annotator_A.csv"), read_csv(ANNOT / "annotator_B.csv")
    if [r["id"] for r in A] != [r["id"] for r in B]:
        raise SystemExit("annotator_A.csv and annotator_B.csv do not contain the same ids in the same order")
    errors = []
    for name, rows in (("A", A), ("B", B)):
        for r in rows:
            for f, allowed in FIELDS.items():
                v = clean(r.get(f, ""))
                r[f] = v
                if v not in allowed:
                    errors.append(f"{name} {r['id']} {f}={r.get(f)!r} (allowed: {'|'.join(allowed)})")
    if errors:
        print("\n".join(errors[:30]))
        raise SystemExit(f"{len(errors)} missing or invalid values - fix the sheets first")
    return A, B


def agreement() -> None:
    A, B = load_pair()
    res, dis = {"n": len(A)}, []
    for f, labels in FIELDS.items():
        a, b = [r[f] for r in A], [r[f] for r in B]
        rec = {"percent_agreement": round(100 * sum(x == y for x, y in zip(a, b)) / len(a), 1),
               "cohen_kappa": cohen_kappa(a, b, labels),
               "counts_A": dict(Counter(a)), "counts_B": dict(Counter(b))}
        if f == "narocnost":
            rec["weighted_kappa_quadratic"] = cohen_kappa(a, b, labels, "quadratic")
        res[f] = rec
        for ra, rb in zip(A, B):
            if ra[f] != rb[f]:
                dis.append({"id": ra["id"], "sector": ra["sector"], "field": f, "annotator_A": ra[f],
                            "annotator_B": rb[f], "final": "", "poznamka_A": ra.get("poznamka", ""),
                            "poznamka_B": rb.get("poznamka", ""), "question": ra["question"][:200]})
    write_json(REPORTS / "agreement.json", res)
    md = ["# Zhoda anotátorov", "", f"Otázok: {len(A)}", "",
          "| pole | % zhoda | Cohenova κ | interpretácia | vážená κ (kvadratická) |", "|---|---:|---:|---|---:|"]
    for f in FIELDS:
        r = res[f]
        md.append(f"| {f} | {r['percent_agreement']} | {r['cohen_kappa']} | {interpret(r['cohen_kappa'])} | "
                  f"{r.get('weighted_kappa_quadratic', '')} |")
    (REPORTS / "agreement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    path = ANNOT / "disagreements.csv"
    if path.exists() and any(r.get("final", "").strip() for r in read_csv(path)):
        print(f"[agreement] {path} already contains resolved values - not overwritten "
              "(rename it to recompute; run with --finalize to build the final file)")
        return
    write_csv(path, dis, ["id", "sector", "field", "annotator_A", "annotator_B", "final", "poznamka_A", "poznamka_B",
                          "question"])
    for f in FIELDS:
        r = res[f]
        print(f"[agreement] {f}: {r['percent_agreement']} % agreement, kappa {r['cohen_kappa']}"
              + (f", weighted {r['weighted_kappa_quadratic']}" if "weighted_kappa_quadratic" in r else ""))
    print(f"[agreement] {len(dis)} disagreements -> {path}")


def finalize() -> None:
    A, B = load_pair()
    final = {r["id"]: {f: r[f] for f in FIELDS} for r in A}
    notes = {r["id"]: " | ".join(x for x in (r.get("poznamka", ""), rb.get("poznamka", "")) if x.strip())
             for r, rb in zip(A, B)}
    missing = []
    for d in read_csv(ANNOT / "disagreements.csv"):
        v = clean(d["final"])
        if v not in FIELDS[d["field"]]:
            missing.append(f"{d['id']} {d['field']}: final={d['final']!r}")
            continue
        final[d["id"]][d["field"]] = v
    if missing:
        print("\n".join(missing[:30]))
        raise SystemExit(f"{len(missing)} disagreements without a valid 'final' value")
    sample = read_jsonl(DATA / "sk_nbs_test.jsonl")
    if [r["id"] for r in sample] != [r["id"] for r in A]:
        raise SystemExit("annotation sheets do not match data/sk_nbs_test.jsonl (ids/order differ)")
    out, excluded = [], Counter()
    for r in sample:
        lab = final[r["id"]]
        if lab["kvalita"] in EXCLUDE_KVALITA:
            excluded[lab["kvalita"]] += 1
            continue
        out.append({**r, "typ_otazky": lab["typ_otazky"], "narocnost": int(lab["narocnost"]),
                    "zavislost_od_SR": lab["zavislost_od_SR"], "kvalita": lab["kvalita"],
                    "annotation_note": notes.get(r["id"], "")})
    fin_only = [r for r in out if r["typ_otazky"] != "vseobecne_pravo"]
    write_jsonl(DATA / "sk_nbs_test_final.jsonl", out)
    write_jsonl(DATA / "sk_nbs_test_final_fin_only.jsonl", fin_only)
    summ = {"test": len(sample), "test_final": len(out), "test_final_fin_only": len(fin_only),
            "excluded_by_kvalita": dict(excluded),
            **{f"final_{f}": dict(Counter(str(r[f]) for r in out)) for f in FIELDS},
            "final_by_sector": dict(Counter(r["sector"] for r in out))}
    write_json(REPORTS / "final_summary.json", summ)
    print(f"[finalize] {len(out)} questions in data/sk_nbs_test_final.jsonl (excluded {dict(excluded)}), "
          f"{len(fin_only)} in data/sk_nbs_test_final_fin_only.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finalize", action="store_true")
    (finalize if ap.parse_args().finalize else agreement)()
