# Datasheet: Slovak NBS Financial Intermediation Exam Questions (sk-nbs-2025)

Following *Datasheets for Datasets* (Gebru et al., 2021). Numbers refer to source version 2025-12-18 and are
regenerated in `reports/pipeline_report.md` on every run.

## Motivation

- **Purpose.** A Slovak multiple-choice benchmark in the CLEF 2026 FinMMEval Task 1 format (financial exam
  Q&A), created by a student team (TUKE FEI, course *Spracovanie prirodzeného jazyka*) as an additional
  language. It covers the knowledge required for the Slovak professional exam in financial intermediation
  and advisory.
- **Creators.** Lukáš Švihura, Ján Hrbál, Dominik Keil. No external funding.

## Composition

- **Instances.** 1,325 questions after cleaning (`data/sk_nbs_full.jsonl`), split into train 1,060
  (`sk_nbs_train.jsonl`) and test 265 (`sk_nbs_test.jsonl`). After annotation:
  - `sk_nbs_test_final.jsonl`: test without questions marked erroneous or outdated,
  - `sk_nbs_test_final_fin_only.jsonl`: additionally without general-law questions.
- **Fields.**
  - `id` (`sk-nbs-2025-NNNN`), `source` (`nbs_odborna_skuska_2025-12-18`), `language` (`slovak`)
  - `prompt`: English instruction header identical to the Task 1 test set, followed by the Slovak question
    and options A–E
  - `answer` (A–E), `num_choices` (5), `split` (`train` / `test`)
  - `sector`, `nbs_question_no` (position in the XML, equal to the PDF question number)
  - `level`: `vseobecna` for the general part; `stredny` / `vyssi` for intermediate / higher level, from the
    XML attribute `Narocnost`
  - test set after annotation: `typ_otazky`, `narocnost`, `zavislost_od_SR`, `kvalita`, `annotation_note`.
- **Sectors (cleaned / train / test).**

  | sector | cleaned | train | test |
  |---|---:|---:|---:|
  | general part | 235 | 187 | 48 |
  | insurance/reinsurance | 202 | 161 | 41 |
  | capital market | 214 | 173 | 41 |
  | deposits | 204 | 164 | 40 |
  | loans | 171 | 136 | 35 |
  | supplementary pension saving (DDS) | 192 | 154 | 38 |
  | old-age pension saving (SDS) | 107 | 85 | 22 |
- **Labels.**
  - Exactly one correct option per question, taken from the source (`SpravnaOdpoved` in the XML; bold in
    the PDF).
  - Random-guess accuracy is 20 %.
  - The source always lists the correct option first (1,325 × A). Options were therefore shuffled with
    seed 42: A 264 / B 245 / C 291 / D 250 / E 275 (χ² = 5.29, p = 0.26); test set A 52 / B 53 / C 53 /
    D 51 / E 56.
- **Duplicates.** 9 questions removed: 6 exact, 3 wording variants with the same option set. All removed
  copies had their kept copy in another sector. 31 questions share their text with another question but
  have different options; they are kept and grouped into the same split.
- **Personal data.** None.

## Collection process

- **Source.** National Bank of Slovakia, *Otázky na odbornú skúšku podľa § 22 zákona č. 186/2009 Z. z.*,
  valid from 2025-12-18, https://regfap.nbs.sk/skusky/otazky.
  - The XML is the primary source.
  - The PDF of the same version is used only for verification.
- **Extraction.** `scripts/parse_xml.py`:
  - reads the elements `Text`, `SpravnaOdpoved` and 4× `NespravnaOdpoved`, and the attributes `Sektor`
    and `Narocnost`;
  - collapses whitespace (47 texts with double spaces);
  - found no empty or duplicated options.
- **Legacy.** The 2023-08-05 PDF can still be parsed with `scripts/parse_pdf.py` (not used in the current
  pipeline).
- **Verification.** `scripts/spot_check.py` compares 10 random questions (seed 42) with the PDF. It reads
  raw characters and checks:
  - question number,
  - question text,
  - all five options,
  - that the bold option equals the dataset answer,
  - sector and level in the page header.

  Result: 10/10.

## Preprocessing / splitting / labelling

- **Cleaning.** Filter (exactly one correct answer and five options; 0 removed), deduplication (9 removed),
  option shuffling, conversion to the Task 1 format.
- **Train/test split.** 80/20, stratified by sector, seed 42.
  - Related questions are grouped before splitting and always land in the same split: 28 groups with 62
    questions (identical stems with other options, near-duplicates, near-identical stems).
  - Overlap between train and test: 0 identical question texts and 0 pairs with character-5-gram
    Jaccard ≥ 0.9.
  - Rationale: only part of the data needs independent human annotation; the annotated test split serves
    for evaluation, the train split for few-shot examples or fine-tuning.
- **Annotation (test split only).** Two annotators work independently, following
  `annotation/NAVOD_ANOTACIE.md`, after a joint 20-question pilot on train questions. They label:
  - question type: regulation of the financial market, general law, conceptual, factual, computational;
  - difficulty 1–3;
  - dependence on Slovak law or institutions;
  - quality.

  Agreement is measured with Cohen's κ per field (quadratic-weighted κ for difficulty) in
  `scripts/agreement.py`. Disagreements are resolved jointly. The correct answer itself is never
  re-labelled.

## Uses

- **Intended.**
  - Evaluation of LLMs on Slovak financial-regulation questions (accuracy on letters A–E) on the
    annotated test split, overall and per sector, level, type and the `fin_only` subset.
  - Train split for few-shot prompting or fine-tuning experiments.
- **Not intended.**
  - Legal or financial advice.
  - Certifying current legal knowledge.

## Limitations and risks

- **Possible LLM contamination.** NBS question lists (including older versions) are public and may be in
  pre-training data.
- **Regulatory focus.** Many questions test exact Slovak legal provisions and general (civil/commercial)
  law rather than financial reasoning; the `fin_only` variant removes general-law questions.
- **Legal changes after 2025-12-18** may make answers outdated. This is only checked in the test split.
- **Source correctness** is assumed; it is not independently verified beyond annotation.
- **Mixed-language prompt.** English instruction header, Slovak content.

## Distribution and terms of use

- **Terms.** The NBS page states that the questions may be downloaded for study purposes ("Na študijné účely si
  môžete stiahnuť") and that all rights are reserved ("Všetky práva vyhradené").
- **Current use.** The dataset is used for study purposes within the course only. Always cite the source
  (NBS, version 2025-12-18).
- **Public release** happens only after NBS consents. Until then only code, the annotation guide and
  aggregate statistics are public; `raw/`, `data/` and the annotation sheets are git-ignored.

## Maintenance

- NBS publishes updated question lists. To update:
  1. place the new XML and PDF in `raw/`;
  2. set `SOURCE_VERSION` and `ID_PREFIX` in `scripts/common.py`;
  3. re-run `scripts/run_all.py`.
- IDs are assigned per version.
