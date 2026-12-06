#!/usr/bin/env python3
"""Collect all counts of the pipeline into reports/pipeline_report.md (numbers read from the reports, none typed by hand)."""

from __future__ import annotations

from common import REPORTS, SECTOR_NAMES, SOURCE_URL, SOURCE_VERSION, load_json, read_csv

ORDER = ["vseobecna_cast", "poistenie_zaistenie", "kapitalovy_trh", "vklady", "uvery", "dds", "sds"]


def main() -> None:
    p = load_json(REPORTS / "parse_summary.json")
    b = load_json(REPORTS / "build_summary.json")
    sp = b["split"]
    md = ["# Slovak NBS dataset – pipeline report", "",
          f"Source: NBS question list version {SOURCE_VERSION} ({SOURCE_URL}), file `{p['source']}` "
          f"(XML attribute Verzia = {p['xml_version_attribute']}). Seed {b['seed']}.", "",
          "## Counts per step", "", "| step | questions |", "|---|---:|",
          f"| read from XML | {p['questions_total']} |",
          f"| with parse issues (excluding info notes) | {p['questions_with_issues']} |"]
    for s in b["steps"]:
        md.append(f"| {s['step']} | {s['before']} → {s['after']} (removed {s['removed']}) |")
    md += [f"| full cleaned set `data/sk_nbs_full.jsonl` | {b['full']['rows']} |",
           f"| train `data/sk_nbs_train.jsonl` | {sp['train']} |",
           f"| test `data/sk_nbs_test.jsonl` (= annotation sheets) | {sp['test']} |",
           f"| pilot `annotation/pilot20.csv` (from train) | {b['pilot20']['rows']} |", "",
           "Correct options per question in the source: " +
           ", ".join(f"{k}: {v}" for k, v in p["by_number_of_correct"].items()) + ".", "",
           "## Per sector", "", "| sector | in XML | cleaned | train | test | test share |", "|---|---:|---:|---:|---:|---:|"]
    for k in ORDER:
        a = sp["by_sector"].get(k, {})
        md.append(f"| {SECTOR_NAMES[k]} | {p['by_sector'].get(k, 0)} | {a.get('questions', 0)} | {a.get('train', 0)} | "
                  f"{a.get('test', 0)} | {a.get('test_share_pct', '')} % |")
    md.append(f"| **total** | {p['questions_total']} | {b['full']['rows']} | {sp['train']} | {sp['test']} | "
              f"{round(100 * sp['test'] / b['full']['rows'], 1)} % |")
    md += ["", "Levels: train " + ", ".join(f"{k} {v}" for k, v in sp["train_by_level"].items())
           + "; test " + ", ".join(f"{k} {v}" for k, v in sp["test_by_level"].items()) + ".", "",
           "## Train/test separation", "",
           f"- related questions grouped before splitting: {sp['groups_with_more_than_one_question']} groups with "
           f"{sp['questions_in_multi_question_groups']} questions (same question text with other options, "
           f"near-duplicates, {sp['near_identical_question_pairs_grouped']} pairs of near-identical question texts)",
           f"- identical question texts in both train and test: **{sp['overlap_identical_question_text']}**",
           f"- near-identical question texts (char-5-gram Jaccard ≥ 0.9) across train/test: "
           f"**{sp['overlap_near_identical_question_text_jaccard_ge_0.9']}** (`reports/split_overlap.csv`)", "",
           "## Correct-answer letters", "",
           "With 5 options a random guess is right 20 % of the time. In the source the correct option is always the "
           "first one, so options are shuffled (seed 42).", "",
           "| | A | B | C | D | E |", "|---|---:|---:|---:|---:|---:|",
           "| before shuffling (source order) | " + " | ".join(str(b["letters_before_shuffle"][l]) for l in "ABCDE") + " |",
           "| after shuffling, full set | " + " | ".join(str(b["letters_after_shuffle"][l]) for l in "ABCDE") + " |",
           "| train | " + " | ".join(str(sp["letters_train"][l]) for l in "ABCDE") + " |",
           "| test | " + " | ".join(str(sp["letters_test"][l]) for l in "ABCDE") + " |", "",
           f"Chi-square test of uniformity (full set): χ² = {b['letters_after_shuffle_chi2_uniform']['chi2']}, "
           f"df = 4, p = {b['letters_after_shuffle_chi2_uniform']['p_value']}. Questions left unshuffled "
           f"(options refer to other options by letter): {len(b['not_shuffled_letter_references'])}.", "",
           "## Duplicates", ""]
    md += [f"- {k}: {v}" for k, v in b["steps"][1]["by_type"].items()]
    md += [f"- removed duplicates whose kept copy is in another sector: {b['steps'][1]['cross_sector_duplicates']}",
           "", "Details: `reports/duplicates.csv`.", "", "## Source checks", "",
           f"- texts with whitespace collapsed (double spaces): {p['texts_with_whitespace_collapsed']}",
           f"- issue types: {p['issue_types'] or 'none'} (`reports/parse_issues.csv`)"]
    sc = read_csv(REPORTS / "spot_check.csv") if (REPORTS / "spot_check.csv").exists() else []
    if sc:
        md += [f"- spot check XML vs PDF: {sum(r['ok'] == 'True' for r in sc)}/{len(sc)} random questions (seed 42) "
               "match (number, question, all five options, bold = correct answer, sector and level in the page "
               "header); `reports/spot_check.csv`"]
    md.append("")
    if (REPORTS / "agreement.json").exists():
        a = load_json(REPORTS / "agreement.json")
        md += ["## Inter-annotator agreement (test split)", "", "| field | % agreement | Cohen's κ | weighted κ |",
               "|---|---:|---:|---:|"]
        md += [f"| {f} | {a[f]['percent_agreement']} | {a[f]['cohen_kappa']} | {a[f].get('weighted_kappa_quadratic', '')} |"
               for f in ("typ_otazky", "narocnost", "zavislost_od_SR", "kvalita")]
        md.append("")
    if (REPORTS / "final_summary.json").exists():
        f = load_json(REPORTS / "final_summary.json")
        md += ["## Final annotated test set", "",
               f"- `data/sk_nbs_test_final.jsonl`: {f['test_final']} of {f['test']} (excluded: {f['excluded_by_kvalita']})",
               f"- `data/sk_nbs_test_final_fin_only.jsonl`: {f['test_final_fin_only']} (without vseobecne_pravo)", ""]
    (REPORTS / "pipeline_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[report] wrote {REPORTS / 'pipeline_report.md'}")


if __name__ == "__main__":
    main()
