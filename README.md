# FinMMEval 2026, Task 1: Financial Exam Question Answering

University team project on the CLEF 2026 FinMMEval Lab, Task 1. In stage 1 we reproduced the organizers' LoRA baselines for two small language models and evaluated them. In stage 2 we cleaned the training data, built a Slovak data set and trained a new system: a 4B student model distilled from the step-by-step solutions of a 27B teacher.

[![CLEF 2026](https://img.shields.io/badge/CLEF-2026-1f6feb)](https://github.com/mbzuai-nlp/CLEF-2026-FinMMEval-Lab)
[![Task](https://img.shields.io/badge/Task%201-Financial%20Exam%20QA-2da44e)](https://github.com/mbzuai-nlp/CLEF-2026-FinMMEval-Lab)
[![Models](https://img.shields.io/badge/Models-Qwen2.5--3B%20%7C%20Ministral--3--3B%20%7C%20Qwen3--4B-8957e5)](#results)
[![Method](https://img.shields.io/badge/Method-LoRA%20%2B%20distillation-orange)](#stage-2-new-method)
[![License](https://img.shields.io/badge/Use-Academic-lightgrey)](#attribution-and-citations)

Authors: Lukáš Švihura, Ján Hrbál, Dominik Keil

Organizers' repository: https://github.com/mbzuai-nlp/CLEF-2026-FinMMEval-Lab

## Task

The system receives one multiple-choice question from a finance or accounting exam, together with its options, and returns the label of the correct option. Explanations and confidence are not evaluated. The official task languages are English, Chinese, Arabic and Hindi, and the metric is accuracy.

## Repository

| Path | Content |
|---|---|
| `task1_training_baselines/` | Stage 1: the organizers' training code (copied), our evaluation script `evaluate_models.py`, Colab notebook and results. See its `README.md`. |
| `task1_training_baselines/test_data_public/` | The 800 public test questions with labels from three LLMs (silver test), with its own `README.md` |
| `task1_training_baselines/data_cleaning/` | Cleaning of the training data and the dev gold builder |
| `slovak_dataset/` | Scripts and documentation of our Slovak data set (NBS exam questions); the question texts are not published |
| `stage2/` | Stage 2: phase 1 (cleaned data) and phase 2 (new method), notebooks, statistics and results. See `stage2/README.md` (in Slovak). |
| `stage2/report/` | Stage-2 report in LaTeX (English), with figures and the script that makes them |

The stage-1 report is not in the repository.

## Results

Accuracy in %. Dev gold: 338 development questions with the official answers. Silver test: 800 public test questions with LLM labels. The stage-1 adapters were evaluated again in the stage-2 environment, so the silver numbers can differ from the stage-1 report by up to 0.3 points.

| System | Dev gold | Silver test |
|---|---:|---:|
| Stage 1: Qwen2.5-3B LoRA (official baseline) | 62.4 | 57.2 |
| Stage 1: Ministral-3-3B LoRA (official baseline) | 62.1 | 62.1 |
| Stage 2: Qwen3-4B LoRA on answer letters, option rotations | 71.6 | 67.1 |
| **Stage 2: Qwen3-4B distilled from teacher solutions, vote over option rotations (final)** | **79.0** | **79.4** |
| Teacher Qwen3.6-27B (no training, upper reference) | 89.6 | not evaluated |

The gain of distillation over the same student trained on letters only is +7.4 points on dev gold and +12.2 on the silver test (both p < 0.01, exact McNemar test), and it holds with a second training seed (+5.9 and +11.9). Per-language results, confusion matrices and all comparisons are in `stage2/README.md` and the stage-2 report.

## Data

### Training data (official)

`prepare_public_task1_data.py` (organizers' script, in `task1_training_baselines/`) builds `artifacts/public_task1_train.jsonl` from the public FinMMEval collection. The file is generated, not committed. It has 9,624 examples in six languages, with a `split` field (`train` or `validation`).

| Language | Total | Train | Validation | Sources |
|---|---:|---:|---:|---|
| English | 4,456 | 4,221 | 235 | BhashaBench-EN, CFA/CPA-EN |
| Hindi | 4,000 | 3,795 | 205 | BhashaBench-HI |
| Arabic | 523 | 501 | 22 | Arabic accounting, Arabic business |
| Greek | 268 | 262 | 6 | Plutus |
| Spanish | 230 | 220 | 10 | FLARE-ES |
| Chinese | 147 | 142 | 5 | CFA/CPA-ZH |
| Total | 9,624 | 9,141 | 483 | |

Greek and Spanish are not official task languages but are part of the public collection. We keep them as extra training data. The organizers' leaderboard dev sets and hidden test sets are never used for training.

In stage 2 the file is cleaned by `data_cleaning/clean_train.py` (format repairs, ambiguous questions and duplicates removed, 9,506 rows). The new method trains on the cleaned file plus the Slovak training split.

### Evaluation data

- **Silver test** (`task1_training_baselines/test_data_public/`): the 800 public test questions (200 per language). The organizers released them without answers, so the labels were produced by three LLMs (Claude, GPT, Gemini), compared, and the disagreements re-solved. On the development questions, where official answers exist, this procedure agreed with them on about 93 % of the questions. Treat silver scores as approximate. The Chinese questions are mostly translations of the English ones.
- **Dev gold**: the official answers of the development set (338 questions), provided by the organizers on request for academic use. They are not in the repository; `data_cleaning/build_dev_gold.py` builds the evaluation file from them, and the stage-2 report gives its SHA-256 so the file can be checked.
- **Slovak sets**: built from the NBS question bank by the scripts in `slovak_dataset/` (main set: 209 finance questions). The NBS licence allows study use only, so the texts are not published, but the scripts rebuild identical files.

None of the evaluation sets is used for training or for choosing a checkpoint.

## Method

### Stage 1: baselines

The organizers' LoRA training code, used unchanged (2 epochs, final-step adapter), for Qwen2.5-3B-Instruct and Ministral-3-3B-Instruct. Scoring uses the logits of the option letters at the first answer position, so there is no text parsing and no invalid output. Accuracy is reported overall, per language and per source. Usage is in `task1_training_baselines/README.md`.

### Stage 2: new method

1. **Phase 1, cleaned data**: the stage-1 baselines retrained on the cleaned training file in the same pinned environment. Cleaning brought no significant gain; two trainings of the same configuration differed more than the two data sets, so the effect of cleaning could not be measured reliably.
2. **Phase 2, distillation**: the teacher Qwen3.6-27B (AWQ, vLLM) writes step-by-step solutions for the training questions; only solutions that reach the correct answer are kept, and for questions the teacher fails it gets a hint with the correct answer (STaR). The student Qwen3-4B-Instruct-2507 is trained with LoRA on these solutions. At test time the student solves each question in several option orders and the answers are combined by majority vote, which also reduces position bias.

Notebooks, pinned library versions, seeds and input hashes are in `stage2/`. The stage-2 report has a reproducibility section.

## Attribution and Citations

The training code and the baseline setup are copied from the organizers' repository (`task1_training`): https://github.com/mbzuai-nlp/CLEF-2026-FinMMEval-Lab/tree/main/task1_training. The original authors retain all rights to that code and documentation. Questions belong to their original owners. Citations:

- Xie et al., Overview of FinMMEval 2026: Multilingual and Multimodal Financial Evaluation, Springer LNCS, 2026. https://doi.org/10.1007/978-3-032-39150-6_27
- Xie et al., Overview of FinMMEval 2026 Task 1: Multilingual Financial Multiple-Choice Question Answering, CLEF 2026 Working Notes, CEUR-WS Vol. 4283. https://ceur-ws.org/Vol-4283/paper184.pdf
- Dai et al., RealFin: How Well Do LLMs Reason About Finance When Users Leave Things Unsaid?, 2026 (English and Chinese). https://arxiv.org/abs/2602.07096
- Elbadry et al., SAHM: A Benchmark for Arabic Financial and Shari'ah-Compliant Reasoning, 2026 (Arabic). https://arxiv.org/abs/2604.19098
- Devane et al., BhashaBench V1, 2025 (Hindi). https://arxiv.org/abs/2510.25409

The Slovak questions come from the question bank of the National Bank of Slovakia and are used for study purposes only.
