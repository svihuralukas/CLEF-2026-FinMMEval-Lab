# Silver-label accuracy estimate on the official dev set

Date: 2026-12-03

## Why
The test set (800 items) only has silver labels (3 LLMs: Claude Opus 5.5, GPT Luna 6, Gemini 3,
majority vote + manual resolution, Oct 2026). The organisers released gold answers only for the
dev set (338 items), so we use dev to estimate how reliable the silver labels are.

## Procedure
The original GPT/Gemini model versions are no longer selectable in the chat apps, so the full
3-model procedure could not be replicated. Instead (team decision, proposed by L. Švihura) we
labelled the dev set with **Claude Opus 5.5 alone**, one of the three original labellers:

- `python data_cleaning/silver_dev_eval.py prepare` -> 10 batches (~35 questions, no answers)
- each batch pasted into a **new** claude.ai chat (Opus 5.5, effort Medium, no web search,
  memory off, no project), reply saved to `gold/dev_labeling/raw/claude/` (git-ignored)
- `python data_cleaning/silver_dev_eval.py collect` -> 338/338 valid answers
- compared with dev gold (`gold/dev_gold.jsonl`, private, git-ignored)

## Result

| Language | Correct | Total | Accuracy |
|---|---|---|---|
| EN | 66 | 70 | 94.3 % |
| ZH | 63 | 71 | 88.7 % |
| AR | 92 | 97 | 94.8 % |
| HI | 95 | 100 | 95.0 % |
| **All** | **316** | **338** | **93.5 %** |

## Interpretation
- A single labeller already reaches 93.5 %; majority voting of three models is usually equal or
  better, so the test silver labels are estimated at roughly >= 93 % accuracy. Test labels are
  kept unchanged; stage-1 baseline numbers stay valid.
- Chinese is the weakest language (88.7 %) - test results on ZH should be read with more caution.
- Model scores on the silver test carry label noise of several percentage points; differences of
  a few points between systems are not conclusive. The gold dev set is the primary evaluation set.
- Caveat: this is an estimate from a single model on a different split (dev, not test).
