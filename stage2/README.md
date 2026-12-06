# Stage 2

**Stage 1 is closed.** Its code (`task1_training_baselines/train_qwen_lora.py`, `evaluate_models.py`) is not changed in stage 2, and its numbers (silver test, 800 questions: Qwen2.5-3B LoRA 57.3 %, Ministral-3-3B LoRA 62.4 %) are taken from `task1_training_baselines/README.md`. The stage-1 models are not re-tested in any other way; on the new sets they are only run through `evaluate_models.py` with the stage-1 settings.

Stage 2 has two phases:

| phase | what changes | what stays |
|---|---|---|
| **1 – cleaned data** | only the training set | models, training, hyperparameters, prompt and evaluation from stage 1 |
| **2 – new method** | method; training on cleaned + Slovak data | evaluation sets and metrics from phase 1, plus the Slovak sets |

The full write-up in English, with tables, figures and a reproducibility section, is the stage-2 report in [`report/`](report/).

## Data

### Training

| set | content | rows | used in |
|---|---|---:|---|
| T0 | original stage-1 training file (`artifacts/public_task1_train.jsonl`) | 9,624 | stage 1 |
| T1 | structurally cleaned training file (Ján, PR #7, `data_cleaning/clean_train.py`) | 9,506 | phases 1 and 2 |
| SK train | `sk_nbs_train.jsonl` | 1,060 | phase 2 only |

### Evaluation

| set | questions | answers | role | phase |
|---|---:|---|---|---|
| dev gold (`gold/dev_gold.jsonl`) | 338 | official, from the organizers | **main** | 1, 2 |
| silver test | 800 | 3 LLMs + manual resolution of disagreements (estimated accuracy ≈ 93 %) | comparison with stage 1 | 1, 2 |
| SK fin_only (`sk_nbs_test_fin_only.jsonl`) | 209 | NBS answer key | **main Slovak set** | 2 |
| SK test (`sk_nbs_test.jsonl`) | 265 | NBS answer key | supplementary (includes general law) | 2 |

The silver test is reported on all 800 questions, as in stage 1. The original test file and Ján's `data_cleaning/output/test_annotated.jsonl` have the same questions and answers (verified: 0 differences); the annotated version only adds fields such as `agreement_group`. None of these sets is used for training or for choosing a checkpoint.

The dev gold answers were provided by the organizers on request for academic use. They are not in the repository; `data_cleaning/build_dev_gold.py` builds `gold/dev_gold.jsonl` from them.

## Data checks (2026-12-04)

### Cleaning by Ján (PR #7)

What it does: format repairs in 285 rows (leftover "Answer:" text, Arabic options repeated in the question, options in the wrong order, merged options), removal of 48 questions with an ambiguous answer (the text of the correct option is identical to another option) and of 70 duplicates, and a check for leakage of test and dev gold questions into training (0 cases). Every change is listed in `artifacts/cleaned/train_changes.csv`, and the repairs were verified against the source parquet files.

Verified locally:

- the self-test (`selftest_clean_train.py`) passes, and running `clean_train.py` again gives a byte-identical file (sha256 `381730c6…`, 9,506 rows);
- the stage-1 `train_qwen_lora.py` loads the cleaned file without changes (train 9,031, validation 475);
- the stage-1 `evaluate_models.py` loads dev gold and both Slovak sets (`--dry-run`).

Conclusion: the cleaning is done correctly and is reproducible. The accuracy of the silver labels on the dev questions (93.5 %, `data_cleaning/reports/silver_dev_accuracy.md`, commit `a910b99`) is in `main` since PR #9; it does not affect the training data.

### Questions outside narrowly financial topics

The BhashaBench source has a `subject_domain` field. In T1, 1,451 of 3,972 English and 1,496 of 3,973 Hindi questions belong to *Problem Solving*, *Language & Communication* and *General Knowledge*. Dev gold and the silver test contain almost no such questions. **Team decision: keep them.** These are general knowledge and skills that bank and finance exams test. The report mentions this as a property of the training data.

### Slovak data set (`sk_dataset/`)

- train 1,060, test 265, test_fin_only 209 = the test set without the 56 questions of type `vseobecne_pravo` (general law). It still contains 136 questions of type `pravna_regulacna` (financial market regulation), which belong to a finance exam.
- Always 5 options, answers balanced (A–E about 20 % each), no format errors.
- Train → test leakage: 0 identical questions, 0 near-duplicates (Jaccard ≥ 0.85 on question with options). The same question with different options: 18 groups in train, 4 in test; these are different questions, which is fine.
- NBS licence: `sk_dataset/` is in `.gitignore` and does not go into the repository.
- The main Slovak number is fin_only (the competition evaluates finance questions); the full SK test is supplementary. With n = 209 the 95 % interval is about ±6.5 points, so only large differences will be significant.

## How runs are compared

- **Phase 1:** model **clean-2** (trained on the cleaned file T1) vs **original-retrained** (the same training on the original file T0). Both were trained in the same run and environment: same GPU, library versions, code, hyperparameters and seed. Only the training set differs. Run names and additional comparisons are in the Phase 1 section below.
- **Phase 2:** the conclusion about the method is drawn on the four competition languages (dev gold first, silver test second): baseline vs new method, per language and overall, with McNemar's test on the same questions. Run names and comparisons are in the Phase 2 section below.
- **Slovak is extra.** The baseline models are not trained on Slovak. In phase 2 the stage-1 model and the letter model (B1) were also evaluated on the Slovak sets, so the Slovak results of the method have a comparison; they are reported separately, and the conclusion about the method is drawn on the four competition languages.
- The Slovak training split is about 10 % of the method's training data, in another language. We consider its effect on the four competition languages small and list it among the limitations.

## Phase 1 – cleaned data

Question of phase 1: does the stage-1 baseline (Qwen2.5-3B and Ministral-3-3B with LoRA) improve if we train it on the cleaned file T1 instead of the original T0? Model, code, hyperparameters, prompt and evaluation are taken from stage 1 unchanged.

### Runs and their names

Phase 1 had two runs on Colab. Together with the stage-1 adapters there are four versions of each model (Qwen and Ministral):

| name | training data | where and when trained | internal name in files |
|---|---|---|---|
| **stage-1** | T0 original (9,624 rows) | in stage 1 (November); libraries without pinned versions, the versions were not recorded | `E0` |
| **clean-1** | T1 cleaned (9,506 rows) | **1st run of phase 1**, A100 40 GB, pinned library versions | `E1` version 1 |
| **original-retrained** | T0 original | **2nd run of phase 1**, A100 80 GB, the same pinned versions | `E0'` / `E0p` |
| **clean-2** | T1 cleaned | **2nd run of phase 1**, A100 80 GB, the same pinned versions | `E1` (version 2) |

All four have the same code, hyperparameters and seed (2026). The internal names remain in the files (`results/phase1/stats/*.json`, `phase1_summary.md`, the notebook); the text uses the new names.

### Why two runs

1. The **1st run** trained only **clean-1** and compared it with **stage-1**. That comparison mixes two changes: different data and a different environment, because stage 1 installed libraries without pinned versions and these had changed since. The difference could not be attributed to cleaning, so a control run was requested in review (Dominik). The comparison from the 1st run is **not used** as a result.
2. The **2nd run** trained the original file again (**original-retrained**) and the cleaned file once more (**clean-2**), both in the same environment. The library versions are the same as in the 1st run (`pip freeze` identical byte for byte). Now only the training set differs.

From the 1st run we keep the model **clean-1**: it has the same data, code, seed and library versions as clean-2, so it shows how much two trainings of the same configuration differ.

### What is compared with what

| comparison | what it measures | from |
|---|---|---|
| **clean-2 vs original-retrained** | **effect of cleaning (main result)** | 2nd run |
| clean-1 vs clean-2 | training variance: same data, code, seed and library versions, two trainings | 1st and 2nd run |
| clean-1 vs original-retrained | effect of cleaning with another T1 training (checks whether the conclusion depends on which T1 training is used) | 1st and 2nd run |
| stage-1 vs original-retrained | effect of the environment: the same T0 in stage 1 and now | stage 1 and 2nd run |

### Settings (same as stage 1)

- Training: `train_qwen_lora.py` with its defaults (LoRA r = 16, α = 32, lr 2e-4, 2 epochs, batch 2 × 8, max. 1,024 tokens, seed 2026), final adapter without checkpoint selection. Qwen with `--no-bf16`, Ministral with `--bf16`, as in the stage-1 notebook.
- Evaluation: `evaluate_models.py` with unchanged code, through its options `--data`, `--split all`, `--qwen-adapter`, `--ministral-adapter`, `--out-dir`. The prompt is taken from the file as it is.
- Statistics: `stage2/compare_runs.py` (taken over from PR #10): accuracy with Wilson interval, McNemar and paired bootstrap on the same questions.
- Environment of both runs: Colab A100, pinned library versions (torch 2.14.1, transformers 5.24.0, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.50.2, mistral_common 1.13.1; full list in `results/phase1/env/inputs.json`).
- Evaluation sets: dev gold (338, main) and silver test (800, comparison with stage 1).

### Steps (2nd run)

Nothing is pushed before the runs: the notebook clones branch `main` (commit `77636c4`), which has the stage-1 code unchanged, and gets the new files from `stage2/` through Drive.

1. **Google Drive**: upload to `MyDrive/CLEF_2026_stage2/inputs/`:
   - `public_task1_train.jsonl` (from `task1_training_baselines/artifacts/`; the notebook can also build it, but the source data set BhashaBench-Finance on Hugging Face requires a login),
   - `public_task1_train_clean.jsonl` (from `task1_training_baselines/artifacts/cleaned/`),
   - `dev_gold.jsonl` (from `task1_training_baselines/gold/`),
   - `compare_runs.py` (from `stage2/`).

   The notebook looks for the stage-1 adapters at the paths of the stage-1 notebook (`output_model_qwen_LoRA/final_adapter`, `CLEF_2026_ministral3_lora/final_adapter`).
2. **Colab, A100 runtime**: open `stage2/notebooks/phase1_baselines.ipynb` and run all:
   1. installation of pinned library versions, input check (sha256), saving `pip freeze` and the GPU info,
   2. **environment check:** stage-1 on the silver test must give the same as in the 1st run (458/800 Qwen, 497/800 Ministral), otherwise the notebook stops,
   3. stage-1 on dev gold,
   4. training original-retrained and clean-2 for both models (a finished adapter is skipped when the notebook is run again),
   5. evaluation, `compare_runs.py`, comparison clean-1 vs clean-2, summary table.

   The four trainings ran in two parallel lanes on one A100 with the script [`notebooks/phase1_v2_train_lanes.sh`](notebooks/phase1_v2_train_lanes.sh) (original-retrained Qwen → original-retrained Ministral, and clean-2 Qwen → clean-2 Ministral). One training used only about 48 % of the GPU, so running two in parallel roughly halved the time. The command of each training is the same as in the notebook. The notebook then found the adapters finished and continued with the evaluation.
3. **Results into the repository**: from `MyDrive/CLEF_2026_stage2/phase1_v2/` to `stage2/results/phase1/`: `phase1_summary.md`, `stats/*.json`, `env/`. Not the `eval/` folder: the per-question files contain the dev gold answers.

### Results (2026-12-05)

Full tables with intervals are in [`results/phase1/phase1_summary.md`](results/phase1/phase1_summary.md) (in Slovak, generated by the notebook; internal names: `E0'` = original-retrained, `E1` = clean-2, `E0` = stage-1), numbers in `results/phase1/stats/`.

The environment check passed: stage-1 gave exactly the same on the silver test in the 2nd run as in the 1st run (Qwen 458/800, Ministral 497/800; stage 1 had 458 and 499).

**1. Effect of cleaning, clean-2 vs original-retrained** (main result; accuracy in %, Δ in points, McNemar p):

| set | model | original-retrained | clean-2 | Δ | p |
|---|---|---:|---:|---:|---:|
| dev gold (338) | Qwen | 61.2 | 49.4 | −11.8 | < 0.001 |
| dev gold (338) | Ministral | 61.5 | 57.4 | −4.1 | 0.146 |
| silver test (800) | Qwen | 53.6 | 51.0 | −2.6 | 0.130 |
| silver test (800) | Ministral | 59.8 | 60.9 | +1.1 | 0.534 |

Per language (full tables in `phase1_summary.md`): the only large difference is Hindi for Qwen (−29.5 silver, −37.0 dev), see below. English is better on the silver test for both models (+7.5 and +7.0, p < 0.05), but this was not confirmed on dev gold (0.0 and +2.9). The other differences are within about ±7 points, not significant, and change sign between sets and models.

**2. Training variance, clean-1 vs clean-2** (same data, code, seed and library versions; number of correct answers):

| set | model | same answer | clean-1 | clean-2 | difference (points) |
|---|---|---:|---:|---:|---:|
| silver test (800) | Qwen | 69.0 % | 476 | 408 | −8.5 |
| silver test (800) | Ministral | 69.0 % | 460 | 487 | +3.4 |
| dev gold (338) | Qwen | 68.9 % | 197 | 167 | −8.9 |
| dev gold (338) | Ministral | 69.2 % | 198 | 194 | −1.2 |

**3. Effect of cleaning depending on which T1 training is used** (Δ against original-retrained in points, from the number of correct answers):

| set | model | clean-1 − original-retrained | clean-2 − original-retrained |
|---|---|---:|---:|
| silver test | Qwen | **+5.9** | −2.6 |
| silver test | Ministral | −2.3 | **+1.1** |
| dev gold | Qwen | −3.0 | −11.8 |
| dev gold | Ministral | −3.0 | −4.1 |

On the silver test the sign flips for both models depending on which of the two identical T1 trainings is used.

**4. Effect of the environment, stage-1 vs original-retrained** (the same T0, stage 1 vs 2nd run): Qwen +1.2 (dev, p = 0.67) and +3.6 (silver, p = 0.005), Ministral +0.6 (dev, p = 0.90) and +2.4 (silver, p = 0.15). For Qwen on the silver test the difference is significant, so the comparison from the 1st run (clean-1 vs stage-1) was unreliable.

What follows:

- **Qwen clean-2 collapsed in Hindi.** It answers "A" to 195 of 200 Hindi silver-test questions and to 98 of 100 on dev gold (accuracy 17.5 % and 15 %, below chance). The whole drop of Qwen on dev gold (−11.8) comes from Hindi. It is not an error in training or data: the loss is normal (about 0.32 at the end, no NaN), and the distribution of correct letters in the Hindi part of T1 is balanced (A 959, B 1,041, C 1,003, D 970), as in T0. Qwen clean-1, trained on the same data, had 53.5 % in Hindi (silver). The collapse was therefore caused by an unstable training run, not by the cleaned data.
- **Two trainings on the same data differ as much as or more than clean vs original training data.** Clean-1 and clean-2 agree on only about 69 % of the answers, and their accuracy differs by up to 8.9 points. Training on a GPU is not deterministic: the seed fixes the randomness (LoRA initialisation, data order, dropout), not the order of summation in parallel computations, and small numerical differences grow during training. The GPU also differed (A100 40 GB vs 80 GB). The evaluation itself is repeatable: the same stage-1 adapter gave the same number of correct answers in both runs (Qwen 458, Ministral 497 on the silver test).
- **Conclusion:** one training per training set is not enough to measure the effect of cleaning. Phase 1 showed neither that cleaning helps nor that it hurts. A reliable conclusion would need several trainings with different seeds for T0 and T1 and a comparison of the averages. Phase 2 uses the cleaned file T1 because of the structural repairs (format, ambiguous answers, duplicates), not because of a proven gain in accuracy. For phase 2 this means that a difference of a few points between one baseline run and one method run is not evidence.

### Limitations of phase 1

- The 1st run used an A100-SXM4-40GB, the 2nd run an A100-SXM4-80GB. This changes nothing in evaluation (stage-1 gave the same on both), but in training it may contribute to the difference between clean-1 and clean-2.
- The trainings of the 2nd run ran two at a time on one GPU (see Steps). The times are in `results/phase1/env/train_times_lanes.txt` (Qwen 103 and 105 min, Ministral 126 and 127 min); `phase1_summary.md` therefore does not have them in its training-time row.
- The first attempt at original-retrained Qwen was interrupted (the notebook was stopped to switch to parallel lanes). It remained on Drive as `adapters/E0p_qwen_interrupted` and is not used; original-retrained Qwen was trained again from the start.
- Stage-1 Qwen on the silver test is 458/800 = 57.25 %; `phase1_summary.md` rounds it to 57.2, the stage-1 README to 57.3. The report gives 57.3 % (458/800).
- The silver test is reported on all 800 questions for comparability with stage 1, including `zh-task1-final-hidden-067`, which Ján's check marked `exclude_from_eval` (an untranslated copy of `en-task1-final-hidden-067`).
- The silver test has LLM-labelled answers (estimated accuracy about 93 %), so dev gold takes precedence when the two disagree.
- Questions longer than 1,024 tokens are truncated and their answer does not reach training: 95 rows in T0, 83 in T1 (Qwen tokenizer). This is the same behaviour as in stage 1.
- Google Drive was full (15 GB), so the adapters of the 2nd run may not have been kept on Drive permanently.

## Phase 2 – new method

Question of phase 2: does a smaller model improve if, instead of only the letter of the correct answer, it learns the step-by-step solution of a large teacher (rationale distillation), and if it votes over different option orders when answering?

### Method

1. **Training data** (`method/build_train.py`): the cleaned file T1 + the Slovak training split (1,060). The option order is shuffled at random (seed 2026; questions whose options refer to other options are kept as they are), and Chinese questions appear twice, each copy with a different order. In total 10,701 rows (10,226 train, 475 validation).
2. **Teacher** Qwen3.6-27B (4-bit AWQ version `QuantTrio/Qwen3.6-27B-AWQ`, vLLM) solves each question step by step (`method/teacher.py`): 2 samples (temperature 0.7, max. 1,024 tokens), and the first solution with the correct letter is kept. If neither is correct, the teacher gets one more try with the correct answer as a hint (STaR). Otherwise the question is left out. The teacher only sees the training data.
3. **Student** Qwen3-4B-Instruct-2507 is trained with the stage-1 `train_qwen_lora.py` (code unchanged). Model **M** learns the teacher's solution ending with "Answer: X", and for each solution also a "twin" with a direct answer (the original prompt, answer = letter).
4. **Answering:** for each cyclic rotation of the option order the model writes a solution, and the final letter is chosen by majority vote (`method/vllm_eval.py`). This removes position bias (the model's preference for certain letters).

### Runs and their names

| name | model | training | answer |
|---|---|---|---|
| **E0** | Qwen2.5-3B, stage-1 adapter (= stage-1 in phase 1) | original T0, letters | letter logits |
| **B1** | Qwen3-4B | method data, letters | letter logits |
| **Mp** | the adapter of M | – | letter logits |
| **M** | Qwen3-4B | method data: teacher solutions + twins | solution in the original order |
| **T** (teacher) | Qwen3.6-27B AWQ, no training | – | solution in the original order |

Each run also has a **rotations** variant: for letter logits (E0, B1, Mp) the probabilities are averaged over the rotations (**+rot.**, internally `_deb`), for solutions (M, T) the answers are combined by voting (**+vote**, internally `_vote`). The final system is **M+vote**. The teacher was evaluated on dev gold only, as an upper reference.

### What is compared with what

| comparison | what it measures |
|---|---|
| B1+rot. vs E0 | newer model, data changes and rotations together (not a clean comparison of one change) |
| **M+vote vs B1+rot.** | **effect of distillation (main result)**: the same model, the same questions, a different training target |
| Mp+rot. vs B1+rot. | whether distillation also improves the direct answer without a solution |
| M+vote vs Mp+rot. | the same adapter, solution vs direct answer |

### Settings

- Training of B1 and M: LoRA r = 16, α = 32, lr 2e-4, 2 epochs, effective batch 16, seed 2026, final adapter (as in stage 1). Differences from the stage-1 defaults: batch 4 × 4 instead of 2 × 8 (faster on an A100 40 GB), validation during training every 500 steps instead of 100 (informative only), and for M max. 2,048 tokens instead of 1,024 (solutions are longer). Both phase-2 models have these settings.
- Evaluation: vLLM 0.34.0 in its own environment (`results/phase2/env/pip_freeze_vllm.txt`). E0 through `method/eval_debias.py`, which calls the functions of the stage-1 `evaluate_models.py`.
- Statistics: `compare_runs.py` as in phase 1 (Wilson interval, McNemar, paired bootstrap).
- Notebook `notebooks/phase2_method.ipynb`, libraries pinned as in phase 1 (torch 2.14.1, transformers 5.24.0, peft 0.22.0).

### Course of the run (2026-12-05)

1. **Colab, A100 40 GB:** the teacher solved all 10,701 questions in 272 min (solutions for the T1 questions were saved to Drive in blocks of 1,000 rows). The runtime then crashed at the start of the B1 training, and the Colab compute units would not have been enough for the rest.
2. **Modal, A100 40 GB** (`modal/phase2_modal.py`): the same notebook cell by cell, a Modal volume instead of Drive, Python 3.13 and the same library versions as on Colab. The teacher loaded 9,641 T1 solutions from the cache and solved only the Slovak questions again (20 min; Slovak texts are not stored outside the VM). Then M (159 min), B1 (58 min) and all evaluations.
3. **The environment check passed:** E0 gave 458/800 on the silver test, the same as in phase 1. The training file has the same sha256 as in the Colab run (`results/phase2/env/inputs.json`).

The first attempts on Modal failed on the environment (Python 3.12, missing `scipy`) and on running out of memory during validation with batch 16; fixed in commits `fdbbca8`, `1d9fd01`, `c47278b`. The adapters come from one complete run.

4. **Fix of the fallback letter reading (commit `19af5b5`, after the review of PR #12):** when a solution does not end with "Answer: X", "Answer:" is appended and the most probable letter is read. The letter after "Answer:" is, however, a token with a space (" A"); the code looked only for "A", so all letters got the same score and the first one won, i.e. A of the given rotation. The fix accepts both forms. The evaluation of M and the teacher was repeated with the same adapters; E0, B1 and Mp read the letter directly after the prompt (without a space), and their numbers are unchanged. The original (wrong) numbers of M were 1–4 points lower on dev gold and the silver test and differed by less than 1.5 points on Slovak (Slovak solutions almost always end with "Answer: X"); the teacher had 8–12 points less.

### Results

Full tables per language are in [`results/phase2/phase2_summary.md`](results/phase2/phase2_summary.md) (in Slovak, generated by the notebook, internal names), numbers in `results/phase2/stats/`.

**Teacher on the training data:** 8,569 of 10,701 rows have a solution (7,140 from the teacher's own attempt, 1,429 with a hint); 2,132 (20 %) are left out, mostly in English (1,118) and Hindi (963). Of the 21,402 attempts, 4,377 did not fit into 1,024 tokens.

**Accuracy in %** (all questions of the set):

| run | dev gold (338) | silver test (800) | SK fin_only (209) | SK test (265) |
|---|---:|---:|---:|---:|
| E0 | 62.4 | 57.2 | 56.9 | 57.0 |
| E0+rot. | 60.9 | 58.6 | 57.4 | 58.1 |
| B1 | 68.3 | 66.9 | 68.4 | 67.9 |
| B1+rot. | 71.6 | 67.1 | 68.4 | 69.8 |
| Mp | 65.1 | 65.9 | 68.9 | 69.4 |
| Mp+rot. | 69.5 | 67.9 | 72.2 | 73.2 |
| M | 77.2 | 76.9 | 71.8 | 71.3 |
| **M+vote** | **79.0** | **79.4** | **76.1** | **76.6** |
| T | 88.5 | – | – | – |
| T+vote | 89.6 | – | – | – |

**Comparisons** (Δ in points, in brackets the paired bootstrap 95 % interval, McNemar p):

| comparison | dev gold | silver test | SK fin_only |
|---|---|---|---|
| M+vote − B1+rot. | **+7.4** [+2.4, +12.1], p = 0.005 | **+12.2** [+8.8, +15.8], p < 0.001 | +7.7 [+2.4, +12.9], p = 0.011 |
| Mp+rot. − B1+rot. | −2.1 [−5.9, +1.8], p = 0.36 | +0.8 [−1.8, +3.2], p = 0.63 | +3.8 [−0.5, +8.1], p = 0.15 |
| M+vote − Mp+rot. | +9.5 [+4.4, +14.5], p < 0.001 | +11.5 [+8.2, +14.8], p < 0.001 | +3.8 [−1.4, +9.1], p = 0.20 |
| M+vote − E0 | +16.6 [+10.7, +22.5], p < 0.001 | +22.1 [+18.2, +25.9], p < 0.001 | +19.1 [+12.0, +26.3], p < 0.001 |

**Per language, dev gold** (E0 / B1+rot. / M+vote / T+vote): Arabic 66.0 / 70.1 / 86.6 / 86.6, Chinese 62.0 / 64.8 / 67.6 / 88.7, English 67.1 / 77.1 / 71.4 / 90.0, Hindi 56.0 / 74.0 / 85.0 / 93.0. On the silver test M+vote is the best in all four languages (Arabic 80.0, Chinese 74.0, English 77.0, Hindi 86.5).

What follows:

- **Distillation of solutions helps.** M+vote is better than B1+rot. on all sets (dev gold +7.4, silver +12.2, Slovak +7 to +8 points, all p < 0.05). It is about 10 points behind the 27B teacher on dev gold.
- **Solving helps, not training on solutions alone.** The same adapter answering directly with a letter (Mp) is not demonstrably better than B1. The gain appears when the model actually solves the question when answering.
- **Rotations help all phase-2 models** (M +1.8 and +2.5, Mp +4.4 and +2.0, B1 +3.3 and +0.2 points on dev gold and the silver test), but not E0.
- **Languages:** the largest gain is in Hindi (dev gold 56.0 → 85.0, silver 54.5 → 86.5) and Arabic. In Chinese the gain on dev gold is small and not significant (+5.6 over E0, n = 71), on the silver test +22 points. In English M+vote is below B1+rot. on dev gold (71.4 vs 77.1, n = 70); on the silver test it is higher (77.0 vs 66.5). Chinese questions are only 270 of the 10,226 training rows.

### Second seed (2026-12-06)

After the review of PR #12, B1 and M were trained once more with seed 2027 (otherwise the same data, settings and evaluation; `notebooks/phase2_method.ipynb`, part 10). Full numbers are in [`results/phase2/phase2_seed2.md`](results/phase2/phase2_seed2.md).

| set | seed | B1+rot. | M+vote | Δ | p |
|---|---|---:|---:|---|---:|
| dev gold | 2026 | 71.6 | 79.0 | +7.4 [+2.4, +12.1] | 0.005 |
| dev gold | 2027 | 73.4 | 79.3 | +5.9 [+0.9, +10.9] | 0.027 |
| silver test | 2026 | 67.1 | 79.4 | +12.2 [+8.8, +15.8] | < 0.001 |
| silver test | 2027 | 66.4 | 78.2 | +11.9 [+8.6, +15.1] | < 0.001 |

- The gain of distillation is positive and significant with both seeds; the average over the seeds is +6.7 points on dev gold and +12.1 on the silver test.
- Between the seeds the accuracy changed by at most 1.8 points. The two seeds gave the same answer on 82–88 % of the questions (B1+rot. 88.2 % and 87.4 %, M+vote 82.5 % and 83.6 % on dev gold and the silver test). In phase 1 the two E1 trainings (Qwen2.5-3B, the same seed, a different environment) agreed on only about 69 % of the questions.
- Training took 68 min (B1) and 164 min (M) on an A100 40 GB.

### Limitations of phase 2

- **Two trainings per model** (seeds 2026 and 2027), and the second seed was evaluated only on dev gold and the silver test. Two seeds show that the result is not an accident of one training, but they are too few to estimate the variance.
- The teacher ran in two places (T1 questions on Colab, Slovak ones on Modal), with the same model, code and seed. The Slovak solutions were generated again, so the counts differ slightly from the Colab run (8,569 vs 8,568 kept). For the second seed the Slovak solutions were generated once more (8,570 kept, `results/phase2/env/teacher_stats_seed2.json`); vLLM sampling is not fully deterministic.
- The teacher is the 4-bit AWQ version (FP8 does not fit into 40 GB together with the cache) and had a limit of 1,024 tokens; M therefore does not see 20 % of the training questions with a solution (B1 has them).
- For 89 of 1,320 prompts on dev gold (silver: 279 of 3,111) M did not write "Answer: X", and the letter was read by the fallback after an appended "Answer:". The teacher ended this way for 320 of 1,320 prompts.
- E0 differs from B1 and M in several things at once (model, data, answer format); the main conclusion about distillation therefore rests on the comparison with B1, not with E0.
- The stage-1 `train_qwen_lora.py` passes `--warmup-ratio` (0.03) to the `warmup_steps` parameter. Transformers 5.24 treats a fractional `warmup_steps` smaller than 1 as a fraction of the steps, so the warmup really is 3 %: in the training logs the learning rate rises and reaches 2e-4 after about 62 of 2,050 steps (M) and about 40 of 1,280 (B1). This also holds for phase 1 (same version). Older transformers versions would take the value as 0 steps; the version used in stage 1 was not recorded.
- The Slovak training split is about 10 % of the method's training data; we did not measure its effect on the four competition languages separately.

### How to repeat

1. On Colab: `notebooks/phase2_method.ipynb` (A100), inputs on Drive as in phase 1 (`inputs/public_task1_train_clean.jsonl`, `inputs/dev_gold.jsonl`, the stage-1 adapter).
2. Or on Modal: upload the same inputs to the volume `clef-stage2` and run `modal run --detach stage2/modal/phase2_modal.py --commit <commit>`.
3. Only `phase2_summary.md`, `phase2_seed2.md`, `stats/` and `env/` go into the repository. The folders `eval/` and `texts/` (per-question answers with the dev gold answers) and the teacher cache stay outside the repository; the adapters are in `task1_training_baselines/artifacts/phase2_modal/` (ignored by git).

## Stage-2 report (LaTeX)

The report in English is in `report/`: `stage2_report.tex`, `references.bib` and the figures in `report/figures/` (pdfLaTeX + BibTeX, e.g. Overleaf). The figures and summary analyses (`report/analysis.json`: confusion matrices, vote agreement over rotations, solutions without "Answer: X") are created from the per-question outputs of phase 2:

```bash
python stage2/report/make_figures.py --phase2 <phase2 folder with eval/ and texts/> \
    --dev-gold task1_training_baselines/gold/dev_gold.jsonl \
    --silver task1_training_baselines/test_data_public/task1_final_test_public_data_label_by_LLMs.jsonl \
    --fig-dir stage2/report/figures --out stage2/report/analysis.json
```

The phase-2 notebook now installs `vllm==0.34.0`, the version that was installed from `vllm>=0.19` in the run of 2026-12-05; the full vLLM environment is in `results/phase2/env/pip_freeze_vllm.txt`.

## Git

- Phase 1: branch `stage2-baselines` (PR #11), phase 2: branch `stage2-method` (PR #12); both are merged into `main`. PR #10 (`method-cascade`) was closed; only `compare_runs.py` was taken from it into phase 1. Its numbers (e.g. stage-1 Qwen on dev gold 42.3 % on CPU in int8, compared with 62.4 % on GPU here) are not used.
